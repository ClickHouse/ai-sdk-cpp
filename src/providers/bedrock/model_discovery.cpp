#include "model_discovery.h"

#include "ai/bedrock.h"
#include "ai/errors.h"
#include "aws_sdk_manager.h"
#include "bedrock_credentials.h"
#include "secure_logger.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>

#include <aws/bedrock/BedrockAwsBearerTokenIdentityResolver.h>
#include <aws/bedrock/BedrockClientConfiguration.h>
#include <aws/bedrock/BedrockEndpointProvider.h>
#include <aws/bedrock/BedrockErrorMarshaller.h>
#include <aws/bedrock/model/ListFoundationModelsRequest.h>
#include <aws/bedrock/model/ListFoundationModelsResult.h>
#include <aws/bedrock/model/ListInferenceProfilesRequest.h>
#include <aws/bedrock/model/ListInferenceProfilesResult.h>
#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/http/HttpClientFactory.h>
#include <smithy/client/AwsSmithyClient.h>
#include <smithy/client/serializer/JsonOutcomeSerializer.h>
#include <smithy/identity/auth/built-in/BearerTokenAuthScheme.h>
#include <smithy/identity/auth/built-in/GenericAuthSchemeResolver.h>
#include <smithy/identity/auth/built-in/SigV4AuthScheme.h>
#include <smithy/identity/resolver/built-in/AwsCredentialsProviderIdentityResolver.h>

namespace ai {
namespace bedrock {

namespace {

// The name that the AWS SDK gives to the service. The endpoint settings of
// the environment and of the profile are looked up by it
// (`AWS_ENDPOINT_URL_BEDROCK`). An array of its own:
// `Aws::Bedrock::SERVICE_NAME` is defined together with
// `Aws::Bedrock::BedrockClient`.
const char kControlPlaneServiceName[] = "bedrock";
const char kControlPlaneAllocationTag[] = "BedrockModelDiscovery";

}  // namespace

/// The two operations of the control plane of Bedrock that the provider calls.
///
/// `Aws::Bedrock::BedrockClient` is generated with every operation of the
/// service, more than a hundred, as a virtual function, so a program that
/// links the AWS SDK statically carries all of them, with their requests and
/// responses, to list the models. This is the same client without the other
/// operations: the same base class with the same parameters, so the requests
/// are signed, sent to the same endpoint and read in the same way.
class ControlPlaneClient
    : public smithy::client::AwsSmithyClientT<
          kControlPlaneServiceName,
          Aws::Bedrock::BedrockClientConfiguration,
          smithy::AuthSchemeResolverBase<>,
          Aws::Crt::Variant<smithy::SigV4AuthScheme,
                            smithy::BearerTokenAuthScheme>,
          Aws::Bedrock::Endpoint::BedrockEndpointProviderBase,
          smithy::client::JsonOutcomeSerializer,
          smithy::client::JsonOutcome,
          Aws::Client::BedrockErrorMarshaller> {
 public:
  template <typename Result>
  using Outcome =
      Aws::Utils::Outcome<Result,
                          Aws::Client::AWSError<Aws::Client::CoreErrors>>;

  ControlPlaneClient(const BedrockAuthSchemes& auth_schemes,
                     const Aws::Bedrock::BedrockClientConfiguration& config)
      : AwsSmithyClientT(
            config,
            kControlPlaneServiceName,
            "Bedrock",
            Aws::Http::CreateHttpClient(config),
            Aws::MakeShared<Aws::Client::BedrockErrorMarshaller>(
                kControlPlaneAllocationTag),
            Aws::MakeShared<Aws::Bedrock::Endpoint::BedrockEndpointProvider>(
                kControlPlaneAllocationTag),
            Aws::MakeShared<smithy::GenericAuthSchemeResolver<>>(
                kControlPlaneAllocationTag,
                Aws::Vector<smithy::AuthSchemeOption>(
                    {smithy::SigV4AuthSchemeOption::sigV4AuthSchemeOption,
                     smithy::BearerTokenAuthSchemeOption::
                         bearerTokenAuthSchemeOption})),
            auth_schemes) {}

  Outcome<Aws::Bedrock::Model::ListFoundationModelsResult> ListFoundationModels(
      const Aws::Bedrock::Model::ListFoundationModelsRequest& request) const {
    return get<Aws::Bedrock::Model::ListFoundationModelsResult>(
        request, "/foundation-models");
  }

  Outcome<Aws::Bedrock::Model::ListInferenceProfilesResult>
  ListInferenceProfiles(
      const Aws::Bedrock::Model::ListInferenceProfilesRequest& request) const {
    return get<Aws::Bedrock::Model::ListInferenceProfilesResult>(
        request, "/inference-profiles");
  }

 private:
  template <typename Result>
  Outcome<Result> get(const Aws::AmazonWebServiceRequest& request,
                      const char* path) const {
    auto outcome =
        MakeRequestDeserialize(&request, request.GetServiceRequestName(),
                               Aws::Http::HttpMethod::HTTP_GET,
                               [path](Aws::Endpoint::AWSEndpoint& endpoint) {
                                 endpoint.AddPathSegments(path);
                               });
    if (!outcome.IsSuccess()) {
      return Outcome<Result>(std::move(outcome.GetError()));
    }
    return Outcome<Result>(Result(outcome.GetResult()));
  }
};

namespace {

// What `Aws::Bedrock::BedrockClient` registers when it is constructed with a
// credentials provider: the signature with the credentials of the provider,
// and the bearer token that the AWS SDK finds itself.
BedrockAuthSchemes make_credentials_auth_schemes(
    const std::shared_ptr<Aws::Auth::AWSCredentialsProvider>& provider,
    const Aws::Bedrock::BedrockClientConfiguration& config) {
  BedrockAuthSchemes schemes;
  schemes.emplace(
      smithy::SigV4AuthSchemeOption::sigV4AuthSchemeOption.schemeId,
      smithy::SigV4AuthScheme(
          Aws::MakeShared<smithy::AwsCredentialsProviderIdentityResolver>(
              kControlPlaneAllocationTag, provider),
          kControlPlaneServiceName, config.region));
  schemes.emplace(
      smithy::BearerTokenAuthSchemeOption::bearerTokenAuthSchemeOption.schemeId,
      smithy::BearerTokenAuthScheme(
          Aws::MakeShared<Aws::Bedrock::BedrockAwsBearerTokenIdentityResolver>(
              kControlPlaneAllocationTag,
              config.ResolveCredentialProviderConfig()),
          kControlPlaneServiceName, config.region));
  return schemes;
}

// Extract provider from model ID (e.g., "anthropic" from
// "anthropic.claude-3-5-sonnet-v1:0")
std::string extract_provider(const std::string& model_id) {
  auto dot_pos = model_id.find('.');
  if (dot_pos != std::string::npos) {
    return model_id.substr(0, dot_pos);
  }
  return "unknown";
}

}  // namespace

ModelDiscovery::ModelDiscovery(const BedrockConfig& config) {
  // Ensure AWS SDK is initialized before creating any AWS clients
  ensure_aws_sdk_initialized(config);
  initialize_client(config);
}

ModelDiscovery::~ModelDiscovery() = default;

void ModelDiscovery::initialize_client(const BedrockConfig& config) {
  // Resolve region
  region_ = config.region;
  if (region_.empty()) {
    region_ = get_region_from_env();
  }

  if (region_.empty()) {
    throw ConfigurationError(
        "AWS region not configured for model discovery. Set AWS_REGION "
        "environment variable or provide region in BedrockConfig.");
  }

  // Configure AWS client. `endpoint_override` is not applied: it is the
  // endpoint of the Bedrock runtime service, not of the Bedrock control plane
  // that lists the models.
  Aws::Client::ClientConfiguration client_config(
      client_configuration_with_known_region());
  client_config.region = region_;
  client_config.connectTimeoutMs =
      static_cast<long>(config.security.connection_timeout.count() * 1000);
  client_config.requestTimeoutMs =
      static_cast<long>(config.security.request_timeout.count() * 1000);

  // The same identity as `BedrockClient` (the API key of Bedrock, a role, a
  // web identity, a profile, or the default chain). This is the client of
  // Bedrock, not of BedrockRuntime: it is for the management APIs.
  const Aws::Bedrock::BedrockClientConfiguration control_plane_config(
      client_config);
  if (uses_bedrock_api_key(config)) {
    client_ = std::make_shared<ControlPlaneClient>(
        make_api_key_auth_schemes(kControlPlaneServiceName, region_),
        control_plane_config);
  } else {
    client_ = std::make_shared<ControlPlaneClient>(
        make_credentials_auth_schemes(
            make_credentials_provider(config, region_), control_plane_config),
        control_plane_config);
  }

  SecureLogger::log_debug("ModelDiscovery initialized for region: " + region_);
}

std::vector<ModelInfo> ModelDiscovery::list_models() {
  auto models = fetch_models_from_api();
  SecureLogger::log_info("Fetched " + std::to_string(models.size()) +
                         " models from Bedrock API");
  return models;
}

std::vector<std::string> ModelDiscovery::list_converse_model_ids() {
  // The models that output text. Without `byInferenceType`: a model that is
  // not invoked on demand by its own ID is the one an inference profile is
  // for.
  Aws::Bedrock::Model::ListFoundationModelsRequest models_request;
  models_request.SetByOutputModality(Aws::Bedrock::Model::ModelModality::TEXT);
  auto models_outcome = client_->ListFoundationModels(models_request);
  if (!models_outcome.IsSuccess()) {
    const auto& error = models_outcome.GetError();
    // The name of the operation tells which permission is missing.
    throw std::runtime_error(
        "ListFoundationModels: " + std::string(error.GetExceptionName()) +
        ": " + std::string(error.GetMessage()));
  }

  std::set<std::string> text_models;
  std::vector<std::string> on_demand_models;
  for (const auto& summary : models_outcome.GetResult().GetModelSummaries()) {
    const std::string model_id(summary.GetModelId());
    text_models.insert(model_id);
    const auto& inference_types = summary.GetInferenceTypesSupported();
    if (std::find(inference_types.begin(), inference_types.end(),
                  Aws::Bedrock::Model::InferenceType::ON_DEMAND) !=
        inference_types.end()) {
      on_demand_models.push_back(model_id);
    }
  }

  // A profile names its models by ARN:
  // "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-...".
  const auto is_text_model = [&text_models](const Aws::String& model_arn) {
    const auto slash = model_arn.rfind('/');
    return slash != Aws::String::npos &&
           text_models.count(std::string(model_arn.substr(slash + 1))) != 0;
  };

  std::vector<std::string> ids;
  Aws::String next_token;
  do {
    Aws::Bedrock::Model::ListInferenceProfilesRequest profiles_request;
    profiles_request.SetTypeEquals(
        Aws::Bedrock::Model::InferenceProfileType::SYSTEM_DEFINED);
    if (!next_token.empty()) {
      profiles_request.SetNextToken(next_token);
    }
    auto profiles_outcome = client_->ListInferenceProfiles(profiles_request);
    if (!profiles_outcome.IsSuccess()) {
      const auto& error = profiles_outcome.GetError();
      throw std::runtime_error(
          "ListInferenceProfiles: " + std::string(error.GetExceptionName()) +
          ": " + std::string(error.GetMessage()));
    }

    const auto& result = profiles_outcome.GetResult();
    for (const auto& profile : result.GetInferenceProfileSummaries()) {
      if (profile.GetStatus() !=
          Aws::Bedrock::Model::InferenceProfileStatus::ACTIVE) {
        continue;
      }
      const auto& profile_models = profile.GetModels();
      if (std::any_of(profile_models.begin(), profile_models.end(),
                      [&](const auto& model) {
                        return is_text_model(model.GetModelArn());
                      })) {
        ids.emplace_back(profile.GetInferenceProfileId());
      }
    }
    next_token = result.GetNextToken();
  } while (!next_token.empty());

  SecureLogger::log_info("Fetched " + std::to_string(ids.size()) +
                         " inference profiles and " +
                         std::to_string(on_demand_models.size()) +
                         " on-demand models from Bedrock API");

  ids.insert(ids.end(), on_demand_models.begin(), on_demand_models.end());
  return ids;
}

bool ModelDiscovery::is_model_accessible(const std::string& model_id) {
  auto models = list_models();

  // A cross-region inference profile ID (`us.anthropic.claude-...`,
  // `global.anthropic.claude-...`) refers to the foundation model ID after
  // the geography prefix
  std::string foundation_model_id = model_id;
  const auto first_dot = model_id.find('.');
  if (model_id.rfind("arn:", 0) != 0 && first_dot != std::string::npos &&
      model_id.find('.', first_dot + 1) != std::string::npos) {
    foundation_model_id = model_id.substr(first_dot + 1);
  }

  return std::any_of(models.begin(), models.end(), [&](const ModelInfo& info) {
    return info.model_id == model_id || info.model_id == foundation_model_id;
  });
}

std::vector<ModelInfo> ModelDiscovery::fetch_models_from_api() {
  std::vector<ModelInfo> models;

  Aws::Bedrock::Model::ListFoundationModelsRequest request;

  auto outcome = client_->ListFoundationModels(request);

  if (!outcome.IsSuccess()) {
    const auto& error = outcome.GetError();
    SecureLogger::log_error("Failed to list foundation models: " +
                            std::string(error.GetExceptionName()) + " - " +
                            std::string(error.GetMessage()));
    throw std::runtime_error("Failed to list foundation models: " +
                             std::string(error.GetMessage()));
  }

  const auto& result = outcome.GetResult();

  for (const auto& model_summary : result.GetModelSummaries()) {
    ModelInfo info;
    info.model_id = model_summary.GetModelId();
    info.provider = extract_provider(info.model_id);
    info.name = model_summary.GetModelName();

    // Check streaming support
    info.supports_streaming = model_summary.GetResponseStreamingSupported();

    // Check for system prompt support (inferred from input modalities)
    const auto& input_modalities = model_summary.GetInputModalities();
    info.supports_system_prompt =
        std::find(input_modalities.begin(), input_modalities.end(),
                  Aws::Bedrock::Model::ModelModality::TEXT) !=
        input_modalities.end();

    // Build capabilities list
    for (const auto& modality : input_modalities) {
      switch (modality) {
        case Aws::Bedrock::Model::ModelModality::TEXT:
          info.capabilities.push_back("text");
          break;
        case Aws::Bedrock::Model::ModelModality::IMAGE:
          info.capabilities.push_back("image");
          break;
        case Aws::Bedrock::Model::ModelModality::EMBEDDING:
          info.capabilities.push_back("embedding");
          break;
        default:
          break;
      }
    }

    models.push_back(std::move(info));
  }

  return models;
}

}  // namespace bedrock
}  // namespace ai
