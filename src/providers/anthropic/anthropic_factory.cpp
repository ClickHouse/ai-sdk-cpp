#include "anthropic_factory.h"

#include "ai/errors.h"
#include "anthropic_client.h"
#include "utils/env_utils.h"

#include <memory>
#include <optional>

namespace ai {
namespace anthropic {

namespace {
constexpr const char* kDefaultBaseUrl = "https://api.anthropic.com";

std::string get_api_key_or_default(const std::string& api_key) {
  if (!api_key.empty()) {
    return api_key;
  }

  auto env_api_key = utils::non_empty_env("ANTHROPIC_API_KEY");
  if (!env_api_key) {
    throw ConfigurationError(
        "API key not provided and ANTHROPIC_API_KEY environment variable not "
        "set");
  }
  return *std::move(env_api_key);
}

std::string get_base_url_or_default(const std::string& base_url) {
  return base_url.empty() ? kDefaultBaseUrl : base_url;
}
}  // namespace

Client create_client() {
  return Client(std::make_unique<AnthropicClient>(get_api_key_or_default(""),
                                                  kDefaultBaseUrl));
}

Client create_client(const std::string& api_key) {
  return Client(std::make_unique<AnthropicClient>(
      get_api_key_or_default(api_key), kDefaultBaseUrl));
}

Client create_client(const std::string& api_key, const std::string& base_url) {
  return Client(std::make_unique<AnthropicClient>(
      get_api_key_or_default(api_key), get_base_url_or_default(base_url)));
}

Client create_client(const std::string& api_key,
                     const std::string& base_url,
                     const retry::RetryConfig& retry_config) {
  return Client(std::make_unique<AnthropicClient>(
      get_api_key_or_default(api_key), get_base_url_or_default(base_url),
      retry_config));
}

Client create_client_with_auth_token(const std::string& auth_token,
                                     const std::string& base_url) {
  if (auth_token.empty()) {
    throw ConfigurationError("The auth token of the Anthropic client is empty");
  }
  return Client(std::make_unique<AnthropicClient>(
      auth_token, get_base_url_or_default(base_url), AuthScheme::kBearerToken));
}

std::optional<Client> try_create_client() {
  auto api_key = utils::non_empty_env("ANTHROPIC_API_KEY");
  if (!api_key) {
    return std::nullopt;
  }
  return Client(std::make_unique<AnthropicClient>(*api_key, kDefaultBaseUrl));
}

}  // namespace anthropic
}  // namespace ai
