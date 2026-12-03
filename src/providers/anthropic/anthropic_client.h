#pragma once

#include "ai/retry/retry_policy.h"
#include "ai/types/stream_options.h"
#include "providers/base_provider_client.h"

#include <optional>
#include <string>
#include <vector>

namespace ai {
namespace anthropic {

/// How the client presents its credential to the API.
enum class AuthScheme {
  /// An API key, sent in the `x-api-key` header.
  kApiKey,
  /// A bearer token, sent as `Authorization: Bearer <token>`: an OAuth access
  /// token of the Anthropic API, or the token of an LLM gateway.
  kBearerToken,
};

class AnthropicClient : public providers::BaseProviderClient {
 public:
  explicit AnthropicClient(
      const std::string& api_key,
      const std::string& base_url = "https://api.anthropic.com");

  AnthropicClient(const std::string& api_key,
                  const std::string& base_url,
                  const retry::RetryConfig& retry_config);

  /// `credential` is an API key or a bearer token, as `auth_scheme` says.
  AnthropicClient(const std::string& credential,
                  const std::string& base_url,
                  AuthScheme auth_scheme);

  // Override only what's specific to Anthropic
  StreamResult stream_text(const StreamOptions& options) override;
  std::string provider_name() const override;
  std::vector<std::string> supported_models() const override;
  bool supports_model(const std::string& model_name) const override;
  std::string config_info() const override;
  std::string default_model() const override;

  // Member access for testing
  const std::string& get_api_key() const { return config_.api_key; }
  const std::string& get_base_url() const { return config_.base_url; }
  const std::string& get_auth_header_name() const {
    return config_.auth_header_name;
  }
  const std::string& get_auth_header_prefix() const {
    return config_.auth_header_prefix;
  }

 private:
  AnthropicClient(const std::string& credential,
                  const std::string& base_url,
                  AuthScheme auth_scheme,
                  std::optional<retry::RetryConfig> retry_config);
};

}  // namespace anthropic
}  // namespace ai
