#include "bedrock_credentials.h"

#include "ai/errors.h"
#include "aws_api_client.h"
#include "aws_sdk_manager.h"
#include "secure_logger.h"
#include "sts_endpoint.h"

#include <chrono>
#include <cstdlib>
#include <mutex>

#include <aws/core/Region.h>
#include <aws/core/auth/AWSBearerToken.h>
#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/auth/STSCredentialsProvider.h>
#include <aws/core/auth/bearer-token-provider/StaticBearerTokenProvider.h>
#include <aws/core/auth/signer/AWSAuthV4Signer.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/config/EndpointResolver.h>
#include <aws/core/endpoint/AWSPartitions.h>
#include <aws/core/utils/DateTime.h>
#include <aws/core/utils/StringUtils.h>
#include <aws/core/utils/xml/XmlSerializer.h>

namespace ai {
namespace bedrock {

namespace {

const char kAllocationTag[] = "BedrockCredentials";

// Refresh assumed-role credentials this long before they expire
constexpr auto kCredentialsRefreshMargin = std::chrono::minutes(5);

// The environment variable with an API key of Amazon Bedrock
constexpr char kBedrockApiKeyVariable[] = "AWS_BEARER_TOKEN_BEDROCK";

// The name of AWS STS: the requests are signed for it, and the endpoint
// settings of the environment and of the profile are looked up by it
// (`AWS_ENDPOINT_URL_STS`)
const char kStsServiceName[] = "sts";
const char kFormContentType[] = "application/x-www-form-urlencoded";

/// Credentials of the source identity: the configured profile, or the
/// default credential chain (env vars, profile, IMDS, ...)
std::shared_ptr<Aws::Auth::AWSCredentialsProvider> make_source_provider(
    const BedrockConfig& config) {
  if (!config.profile.empty()) {
    return std::make_shared<Aws::Auth::ProfileConfigFileAWSCredentialsProvider>(
        config.profile.c_str());
  }
  return std::make_shared<Aws::Auth::DefaultAWSCredentialsProviderChain>();
}

/// The text of a child of an XML node; empty if there is no such child
std::string child_text(const Aws::Utils::Xml::XmlNode& node, const char* name) {
  auto child = node.FirstChild(name);
  if (child.IsNull()) {
    return {};
  }
  return std::string(Aws::Utils::Xml::DecodeEscapedXmlText(child.GetText()));
}

/// An error of AWS STS:
/// `<ErrorResponse><Error><Code>AccessDenied</Code><Message>...`
ServiceError parse_sts_error(const std::string& body,
                             const Aws::Http::HttpResponse& /*response*/) {
  ServiceError error;
  const auto document =
      Aws::Utils::Xml::XmlDocument::CreateFromXmlString(Aws::String(body));
  if (document.WasParseSuccessful() && !document.GetRootElement().IsNull()) {
    auto error_node = document.GetRootElement().FirstChild("Error");
    if (!error_node.IsNull()) {
      error.name = child_text(error_node, "Code");
      error.message = child_text(error_node, "Message");
    }
  }
  if (error.message.empty()) {
    error.message = describe_unexpected_body(body);
  }
  return error;
}

/// The endpoint of AWS STS in a Region
Aws::Http::URI resolve_sts_endpoint(
    const std::string& region,
    const Aws::Client::ClientConfiguration& configuration) {
  // An endpoint that the environment or the profile sets for the service
  // (`AWS_ENDPOINT_URL_STS`, `AWS_ENDPOINT_URL`, `endpoint_url`)
  const Aws::String configured = Aws::Config::EndpointResolver::EndpointSource(
      kStsServiceName, configuration.profileName);
  if (!configured.empty()) {
    return Aws::Http::URI(configured);
  }

  // The Regional endpoint, or its FIPS or dual-stack variant when the
  // configuration asks for one (`AWS_USE_FIPS_ENDPOINT`,
  // `AWS_USE_DUALSTACK_ENDPOINT`, or the profile): as the endpoint rules of
  // the service make it, from the partitions that the AWS SDK knows
  using Aws::Endpoint::AWSPartitions;
  return Aws::Http::URI(Aws::String(make_sts_endpoint(
      std::string(AWSPartitions::GetPartitionsBlob(),
                  AWSPartitions::PartitionsBlobStrLen),
      region, configuration.useFIPS, configuration.useDualStack)));
}

/// The form of an `AssumeRole` request
std::string make_assume_role_body(const BedrockConfig& config) {
  using Aws::Utils::StringUtils;
  std::string body = "Action=AssumeRole&Version=2011-06-15";
  body += "&RoleArn=";
  body += StringUtils::URLEncode(config.role_arn.c_str());
  body += "&RoleSessionName=";
  body += StringUtils::URLEncode(config.role_session_name.c_str());
  // AWS STS refuses an empty external ID
  if (!config.external_id.empty()) {
    body += "&ExternalId=";
    body += StringUtils::URLEncode(config.external_id.c_str());
  }
  return body;
}

/// Credentials of an IAM role assumed via STS `AssumeRole`, refreshed before
/// they expire. The source credentials come from the configured profile or
/// the default credential chain.
///
/// `AssumeRole` is the one operation of AWS STS that is needed here, and it
/// is a form in, an XML document out: it is sent with the core of the AWS
/// SDK, without the generated client of the service.
class AssumeRoleCredentialsProvider : public Aws::Auth::AWSCredentialsProvider {
 public:
  AssumeRoleCredentialsProvider(const BedrockConfig& config,
                                const std::string& region)
      : request_body_(make_assume_role_body(config)) {
    Aws::Client::ClientConfiguration sts_config(
        client_configuration_with_known_region());
    sts_config.region = region;
    // As with Amazon Bedrock: a signed request is not repeated at another
    // address
    sts_config.followRedirects = Aws::Client::FollowRedirectsPolicy::NEVER;
    endpoint_ = resolve_sts_endpoint(region, sts_config);
    client_ = Aws::MakeShared<AwsApiClient>(
        kAllocationTag, sts_config,
        Aws::MakeShared<Aws::Client::AWSAuthV4Signer>(
            kAllocationTag, make_source_provider(config), kStsServiceName,
            Aws::Region::ComputeSignerRegion(Aws::String(region))),
        "STS", parse_sts_error);

    // Fail at client creation, not at the first request, if the role cannot
    // be assumed
    std::lock_guard<std::mutex> lock(mutex_);
    refresh_locked();
  }

  Aws::Auth::AWSCredentials GetAWSCredentials() override {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = Aws::Utils::DateTime::Now();
    const auto refresh_at =
        credentials_.GetExpiration() -
        std::chrono::milliseconds(kCredentialsRefreshMargin);
    if (now >= refresh_at) {
      try {
        refresh_locked();
      } catch (const ConfigurationError& e) {
        SecureLogger::log_error(e.what());
        // Keep using the cached credentials until they actually expire (the
        // next call retries the refresh); after that, the request fails with
        // an authentication error instead of using any other identity.
        if (now >= credentials_.GetExpiration()) {
          return Aws::Auth::AWSCredentials();
        }
      }
    }
    return credentials_;
  }

 private:
  void refresh_locked() {
    const SerializedRequest request("AssumeRole", request_body_,
                                    kFormContentType);
    auto outcome =
        client_->send(endpoint_, request, Aws::Http::HttpMethod::HTTP_POST);
    if (!outcome.IsSuccess()) {
      const auto& error = outcome.GetError();
      std::string message = "Failed to assume role: ";
      if (!error.GetExceptionName().empty()) {
        message += std::string(error.GetExceptionName()) + ": ";
      }
      throw ConfigurationError(message + std::string(error.GetMessage()));
    }

    // `<AssumeRoleResponse><AssumeRoleResult><Credentials>...`
    const std::string body =
        read_body(outcome.GetResult().GetPayload().GetUnderlyingStream());
    const auto document =
        Aws::Utils::Xml::XmlDocument::CreateFromXmlString(Aws::String(body));
    std::string access_key_id;
    std::string secret_access_key;
    std::string session_token;
    std::string expiration_text;
    if (document.WasParseSuccessful() && !document.GetRootElement().IsNull()) {
      auto result_node =
          document.GetRootElement().FirstChild("AssumeRoleResult");
      if (!result_node.IsNull()) {
        auto credentials_node = result_node.FirstChild("Credentials");
        if (!credentials_node.IsNull()) {
          access_key_id = child_text(credentials_node, "AccessKeyId");
          secret_access_key = child_text(credentials_node, "SecretAccessKey");
          session_token = child_text(credentials_node, "SessionToken");
          expiration_text = child_text(credentials_node, "Expiration");
        }
      }
    }

    const Aws::Utils::DateTime expiration(Aws::String(expiration_text),
                                          Aws::Utils::DateFormat::ISO_8601);
    if (access_key_id.empty() || secret_access_key.empty() ||
        !expiration.WasParseSuccessful()) {
      // The body is not shown: a response that is not understood may still
      // have a secret in it
      throw ConfigurationError(
          "Failed to assume role: the response of AWS STS has no complete "
          "credentials");
    }

    credentials_ = Aws::Auth::AWSCredentials(
        Aws::String(access_key_id), Aws::String(secret_access_key),
        Aws::String(session_token), expiration);
    SecureLogger::log_debug("Assumed role credentials refreshed");
  }

  std::string request_body_;
  Aws::Http::URI endpoint_;
  std::shared_ptr<AwsApiClient> client_;
  std::mutex mutex_;
  Aws::Auth::AWSCredentials credentials_;
};

}  // namespace

std::string get_region_from_env() {
  // Check AWS_REGION first, then AWS_DEFAULT_REGION
  if (const char* region = std::getenv("AWS_REGION")) {
    return region;
  }
  if (const char* region = std::getenv("AWS_DEFAULT_REGION")) {
    return region;
  }
  return "";
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> make_credentials_provider(
    const BedrockConfig& config,
    const std::string& region) {
  // Web identity (EKS / OIDC): the SDK provider re-reads the token file and
  // refreshes the credentials
  if (!config.web_identity_token_file.empty()) {
    if (config.role_arn.empty()) {
      throw ConfigurationError(
          "web_identity_token_file requires role_arn to be set in "
          "BedrockConfig");
    }
    SecureLogger::log_debug("Using STS web identity credentials");
    Aws::Client::ClientConfiguration::CredentialProviderConfiguration
        provider_config;
    provider_config.region = region;
    provider_config.profile = config.profile;
    provider_config.stsCredentialsProviderConfig.roleArn = config.role_arn;
    provider_config.stsCredentialsProviderConfig.sessionName =
        config.role_session_name;
    provider_config.stsCredentialsProviderConfig.tokenFilePath =
        config.web_identity_token_file;
    return std::make_shared<
        Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(
        provider_config);
  }

  // Cross-account access via STS AssumeRole
  if (!config.role_arn.empty()) {
    SecureLogger::log_debug("Using STS AssumeRole credentials");
    return std::make_shared<AssumeRoleCredentialsProvider>(config, region);
  }

  SecureLogger::log_debug(config.profile.empty()
                              ? "Using default AWS credential chain"
                              : "Using AWS profile for credentials");
  return make_source_provider(config);
}

namespace {

class ApplicationCredentialsProvider
    : public Aws::Auth::AWSCredentialsProvider {
 public:
  explicit ApplicationCredentialsProvider(AwsCredentialsSource source)
      : source_(std::move(source)) {}

  Aws::Auth::AWSCredentials GetAWSCredentials() override {
    const AwsCredentials credentials = source_();
    // The signer of the AWS SDK sends a request unsigned when it gets no
    // credentials. A request that cannot be signed is not sent at all.
    if (credentials.access_key_id.empty() ||
        credentials.secret_access_key.empty()) {
      throw ConfigurationError(
          "No AWS credentials: the application has not "
          "supplied an access key to sign the request "
          "with");
    }
    return Aws::Auth::AWSCredentials(Aws::String(credentials.access_key_id),
                                     Aws::String(credentials.secret_access_key),
                                     Aws::String(credentials.session_token));
  }

 private:
  AwsCredentialsSource source_;
};

}  // namespace

std::shared_ptr<Aws::Auth::AWSCredentialsProvider>
make_application_credentials_provider(AwsCredentialsSource source) {
  return Aws::MakeShared<ApplicationCredentialsProvider>(kAllocationTag,
                                                         std::move(source));
}

bool uses_bedrock_api_key(const BedrockConfig& config) {
  if (!config.profile.empty() || !config.role_arn.empty() ||
      !config.web_identity_token_file.empty()) {
    return false;
  }
  const char* api_key = std::getenv(kBedrockApiKeyVariable);
  return api_key != nullptr && *api_key != '\0';
}

std::shared_ptr<Aws::Auth::AWSBearerTokenProviderBase> make_api_key_provider() {
  const char* api_key = std::getenv(kBedrockApiKeyVariable);
  if (api_key == nullptr || *api_key == '\0') {
    throw ConfigurationError(std::string(kBedrockApiKeyVariable) +
                             " is not set");
  }
  return Aws::MakeShared<Aws::Auth::StaticAWSBearerTokenProvider>(
      kAllocationTag, Aws::Auth::AWSBearerToken(Aws::String(api_key)));
}

}  // namespace bedrock
}  // namespace ai
