#include "bedrock_client.h"

#include "ai/bedrock.h"
#include "ai/errors.h"
#include "ai/tools.h"
#include "bedrock_request_mapper.h"
#include "bedrock_response_parser.h"
#include "bedrock_stream.h"
#include "input_validator.h"
#include "model_discovery.h"
#include "secure_logger.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <semaphore>
#include <utility>

namespace ai {
namespace bedrock {

namespace {

/// Releases an acquired semaphore slot on scope exit
class SemaphoreGuard {
 public:
  explicit SemaphoreGuard(std::counting_semaphore<>& semaphore)
      : semaphore_(semaphore) {
    semaphore_.acquire();
  }
  ~SemaphoreGuard() { semaphore_.release(); }

  SemaphoreGuard(const SemaphoreGuard&) = delete;
  SemaphoreGuard& operator=(const SemaphoreGuard&) = delete;

 private:
  std::counting_semaphore<>& semaphore_;
};

}  // namespace

// PImpl implementation
struct BedrockClient::Impl {
  // Shared with streams, which may outlive the client
  BedrockTransports transports;
  std::shared_ptr<std::counting_semaphore<>> request_semaphore;

  BedrockRequestMapper request_mapper;
  BedrockResponseParser response_parser;
  InputValidator input_validator;
  std::string profile;
  std::string endpoint_override;

  Impl(const BedrockConfig& config, BedrockTransports transports_in)
      : transports(std::move(transports_in)),
        input_validator(config.security),
        profile(config.profile),
        endpoint_override(config.endpoint_override) {
    if (config.security.max_concurrent_requests <= 0) {
      throw ConfigurationError("max_concurrent_requests must be positive");
    }
    request_semaphore = std::make_shared<std::counting_semaphore<>>(
        config.security.max_concurrent_requests);

    SecureLogger::log_debug("Bedrock client initialized - region: " +
                            transports.region);
  }

  /// A request of the Converse API: `POST /model/{modelId}/{action}`
  TransportRequest make_converse_request(const char* operation,
                                         const char* action,
                                         const GenerateOptions& options) const {
    TransportRequest request;
    request.operation = operation;
    request.path = {"model", options.model, action};
    request.body = BedrockRequestMapper::serialize(
        request_mapper.map_to_converse_body(options));
    return request;
  }
};

BedrockClient::BedrockClient(const BedrockConfig& config,
                             BedrockTransports transports)
    : pimpl_(std::make_unique<Impl>(config, std::move(transports))) {
  SecureLogger::log_info("Bedrock client created for region: " +
                         pimpl_->transports.region);
}

BedrockClient::~BedrockClient() = default;

GenerateResult BedrockClient::generate_text(const GenerateOptions& options) {
  if (options.has_tools() && options.is_multi_step()) {
    return MultiStepCoordinator::execute_multi_step(
        options, [this](const GenerateOptions& step_options) {
          return generate_text_single_step(step_options);
        });
  }
  return generate_text_single_step(options);
}

GenerateResult BedrockClient::generate_text_single_step(
    const GenerateOptions& options) {
  auto start_time = std::chrono::steady_clock::now();
  SecureLogger::log_debug("generate_text called", options.model);

  if (auto validation_error = pimpl_->input_validator.validate(options)) {
    SecureLogger::log_warn("Input validation failed: " + *validation_error);
    GenerateResult result(*validation_error);
    result.finish_reason = kFinishReasonError;
    result.is_retryable = false;
    return result;
  }

  try {
    const auto request =
        pimpl_->make_converse_request("Converse", "converse", options);

    TransportResponse response;
    {
      // Limit the number of concurrent requests per client
      SemaphoreGuard guard(*pimpl_->request_semaphore);
      response = pimpl_->transports.runtime->send(request);
    }

    auto latency = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start_time);

    if (!response.success) {
      auto result = pimpl_->response_parser.parse_converse_error(response);
      SecureLogger::log_api_error("Converse", options.model,
                                  pimpl_->transports.region,
                                  response.error_name, response.error_message,
                                  result.is_retryable.value_or(false));
      return result;
    }

    auto result =
        pimpl_->response_parser.parse_converse_response(response.body);
    SecureLogger::log_api_call("Converse", options.model,
                               pimpl_->transports.region, response.request_id,
                               latency);

    // Execute tools if the model made tool calls
    if (result.has_tool_calls() && options.has_tools()) {
      result.tool_results = ToolExecutor::execute_tools_with_options(
          result.tool_calls, options, false);
    }

    return result;
  } catch (const std::exception& e) {
    SecureLogger::log_error("Bedrock API exception: " + std::string(e.what()));
    GenerateResult result(std::string("Bedrock API error: ") + e.what());
    result.finish_reason = kFinishReasonError;
    result.is_retryable = false;
    return result;
  }
}

EmbeddingResult BedrockClient::embeddings(const EmbeddingOptions& /*options*/) {
  EmbeddingResult result;
  result.error = "Bedrock embeddings are not supported yet";
  return result;
}

StreamResult BedrockClient::stream_text(const StreamOptions& options) {
  SecureLogger::log_debug("stream_text called", options.model);
  const GenerateOptions& generate_options = options;

  auto impl = std::make_unique<BedrockStreamImpl>();

  if (auto validation_error =
          pimpl_->input_validator.validate(generate_options)) {
    SecureLogger::log_warn("Input validation failed: " + *validation_error);
    impl->fail(*validation_error);
    return StreamResult(std::move(impl));
  }

  TransportRequest request;
  try {
    request = pimpl_->make_converse_request("ConverseStream", "converse-stream",
                                            generate_options);
  } catch (const std::exception& e) {
    impl->fail(std::string("Bedrock API error: ") + e.what());
    return StreamResult(std::move(impl));
  }

  // Limit the number of concurrent requests per client; the stream releases
  // the slot when it completes
  pimpl_->request_semaphore->acquire();
  impl->start_stream(pimpl_->transports.runtime, std::move(request),
                     pimpl_->request_semaphore);

  return StreamResult(std::move(impl));
}

bool BedrockClient::is_valid() const {
  return pimpl_ && pimpl_->transports.runtime != nullptr;
}

std::string BedrockClient::provider_name() const {
  return "bedrock";
}

std::vector<std::string> BedrockClient::supported_models() const {
  return {
      // Claude models on Bedrock
      models::kClaudeFable52,
      models::kClaudeOpus55,
      models::kClaudeSonnet55,
      models::kClaudeHaiku55,
      // Amazon Titan models
      models::kTitanTextExpress,
      models::kTitanTextLite,
      models::kTitanTextPremier,
      // Amazon Nova models
      models::kNovaLite,
      models::kNovaPro,
      models::kNovaMicro,
      // Meta Llama models
      models::kLlama3_8B,
      models::kLlama3_70B,
  };
}

bool BedrockClient::supports_model(const std::string& model_name) const {
  // Any model ID, inference profile or ARN is forwarded to Converse as is;
  // the catalog lives on the AWS side (see `list_models`).
  return !model_name.empty();
}

ModelListResult BedrockClient::list_models() {
  // What Converse can be asked with on demand: the inference profiles
  // (`global.anthropic...`) come first, because a current model is invoked
  // through one and not by its own ID.
  try {
    ModelDiscovery discovery(pimpl_->transports.control_plane);
    ModelListResult listed;
    listed.models = discovery.list_converse_model_ids();
    return listed;
  } catch (const std::exception& e) {
    return ModelListResult("Failed to list Bedrock models: " +
                           std::string(e.what()));
  }
}

std::string BedrockClient::config_info() const {
  std::string info = "Bedrock API (region: " + pimpl_->transports.region;
  if (!pimpl_->profile.empty()) {
    info += ", profile: " + pimpl_->profile;
  }
  if (!pimpl_->endpoint_override.empty()) {
    info += ", endpoint: " + pimpl_->endpoint_override;
  }
  info += ")";
  return info;
}

std::string BedrockClient::default_model() const {
  return models::kDefaultModel;
}

}  // namespace bedrock
}  // namespace ai
