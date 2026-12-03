#include "anthropic_client.h"

#include "ai/anthropic.h"
#include "ai/logger.h"
#include "anthropic_request_builder.h"
#include "anthropic_response_parser.h"
#include "anthropic_stream.h"

#include <algorithm>
#include <memory>

namespace ai {
namespace anthropic {

AnthropicClient::AnthropicClient(const std::string& api_key,
                                 const std::string& base_url)
    : AnthropicClient(api_key,
                      base_url,
                      AuthScheme::kApiKey,
                      std::optional<retry::RetryConfig>{}) {}

AnthropicClient::AnthropicClient(const std::string& api_key,
                                 const std::string& base_url,
                                 const retry::RetryConfig& retry_config)
    : AnthropicClient(api_key,
                      base_url,
                      AuthScheme::kApiKey,
                      std::optional<retry::RetryConfig>(retry_config)) {}

AnthropicClient::AnthropicClient(const std::string& credential,
                                 const std::string& base_url,
                                 AuthScheme auth_scheme)
    : AnthropicClient(credential,
                      base_url,
                      auth_scheme,
                      std::optional<retry::RetryConfig>{}) {}

AnthropicClient::AnthropicClient(const std::string& credential,
                                 const std::string& base_url,
                                 AuthScheme auth_scheme,
                                 std::optional<retry::RetryConfig> retry_config)
    : BaseProviderClient(
          providers::ProviderConfig{
              .api_key = credential,
              .base_url = base_url,
              .completions_endpoint_path = "/v1/messages",
              .embeddings_endpoint_path = "/v1/embeddings",
              .auth_header_name = auth_scheme == AuthScheme::kBearerToken
                                      ? "Authorization"
                                      : "x-api-key",
              .auth_header_prefix =
                  auth_scheme == AuthScheme::kBearerToken ? "Bearer " : "",
              .extra_headers = {{"anthropic-version", "2023-06-01"}},
              .retry_config = retry_config,
              .models_endpoint_path = "/v1/models"},
          std::make_unique<AnthropicRequestBuilder>(),
          std::make_unique<AnthropicResponseParser>()) {
  ai::logger::log_debug("Anthropic client initialized with base_url: {}{}",
                        base_url,
                        config_.retry_config ? " and custom retry config" : "");
}

StreamResult AnthropicClient::stream_text(const StreamOptions& options) {
  ai::logger::log_debug(
      "Starting text streaming - model: {}, prompt length: {}", options.model,
      options.prompt.length());

  // Build request with stream: true
  auto request_json = request_builder_->build_request_json(options);
  request_json["stream"] = true;
  ai::logger::log_debug("Stream request JSON built with stream=true");

  // Create headers
  auto headers = request_builder_->build_headers(config_);
  headers.emplace("Accept", "text/event-stream");

  // Create stream implementation
  auto impl = std::make_unique<AnthropicStreamImpl>();
  impl->start_stream(config_.base_url + config_.completions_endpoint_path,
                     headers, request_json);

  ai::logger::log_info("Text streaming started - model: {}", options.model);

  // Return StreamResult with implementation
  return StreamResult(std::move(impl));
}

std::string AnthropicClient::provider_name() const {
  return "anthropic";
}

std::vector<std::string> AnthropicClient::supported_models() const {
  // The well-known identifiers of `ai::anthropic::models`, aliases and dated
  // snapshots. Not exhaustive: `list_models` asks the API.
  return {models::kClaudeFable52,  models::kClaudeOpus55,
          models::kClaudeSonnet55, models::kClaudeHaiku55,
          models::kClaudeFable51,  models::kClaudeFable5,
          models::kClaudeOpus5,    models::kClaudeOpus48,
          models::kClaudeSonnet5,  models::kClaudeOpus47,
          models::kClaudeSonnet46, models::kClaudeOpus46,
          models::kClaudeHaiku45,  models::kClaudeHaiku45Snapshot,
          models::kClaudeOpus45,   models::kClaudeOpus45Snapshot,
          models::kClaudeSonnet45, models::kClaudeSonnet45Snapshot,
          models::kClaudeOpus41,   models::kClaudeOpus41Snapshot};
}

bool AnthropicClient::supports_model(const std::string& model_name) const {
  // Any model name is forwarded to the API as is; the model catalog lives
  // on the provider side (see `list_models`).
  return !model_name.empty();
}

std::string AnthropicClient::config_info() const {
  return "Anthropic API (base_url: " + config_.base_url + ")";
}

std::string AnthropicClient::default_model() const {
  return models::kDefaultModel;
}

}  // namespace anthropic
}  // namespace ai
