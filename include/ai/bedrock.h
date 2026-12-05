#pragma once

#ifndef AI_SDK_HAS_BEDROCK
#error \
    "Bedrock component not available. Link with ai::bedrock or enable AI_SDK_ENABLE_BEDROCK to use Bedrock functionality."
#endif

#include "types/client.h"

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ai {
namespace bedrock {

namespace models {
/// Claude models on Bedrock, as global cross-region inference profile IDs.
/// The current Claude models cannot be invoked on demand with the bare model
/// ID (`anthropic.claude-...`) in most or all Regions: Bedrock requires an
/// inference profile. Geographic profiles keep the processing in one
/// geography, e.g. "us.anthropic.claude-sonnet-5-5" or
/// "eu.anthropic.claude-opus-5-5"; which geographies exist differs per model.
constexpr const char* kClaudeFable52 = "global.anthropic.claude-fable-5-2";
constexpr const char* kClaudeOpus55 = "global.anthropic.claude-opus-5-5";
constexpr const char* kClaudeSonnet55 = "global.anthropic.claude-sonnet-5-5";
constexpr const char* kClaudeHaiku55 = "global.anthropic.claude-haiku-5-5";

/// Aliases for the current generation of each Claude model family
constexpr const char* kClaudeFable = kClaudeFable52;
constexpr const char* kClaudeOpus = kClaudeOpus55;
constexpr const char* kClaudeSonnet = kClaudeSonnet55;
constexpr const char* kClaudeHaiku = kClaudeHaiku55;

/// Amazon Titan models (direct model IDs - on-demand supported)
constexpr const char* kTitanTextExpress = "amazon.titan-text-express-v1";
constexpr const char* kTitanTextLite = "amazon.titan-text-lite-v1";
constexpr const char* kTitanTextPremier = "amazon.titan-text-premier-v1:0";

/// Amazon Nova models (direct model IDs - on-demand supported)
constexpr const char* kNovaLite = "amazon.nova-lite-v1:0";
constexpr const char* kNovaPro = "amazon.nova-pro-v1:0";
constexpr const char* kNovaMicro = "amazon.nova-micro-v1:0";

/// Meta Llama models
constexpr const char* kLlama3_8B = "meta.llama3-8b-instruct-v1:0";
constexpr const char* kLlama3_70B = "meta.llama3-70b-instruct-v1:0";

/// Default model used when none is specified
constexpr const char* kDefaultModel = kClaudeSonnet;
}  // namespace models

/// Model information returned by model discovery
struct ModelInfo {
  std::string model_id;  // Full model identifier
  std::string provider;  // Model provider (e.g., "anthropic", "amazon", "meta")
  std::string name;      // Human-readable model name
  bool supports_streaming;      // Whether model supports streaming
  bool supports_system_prompt;  // Whether model supports system prompts
  std::vector<std::string> capabilities;  // List of capabilities
};

/// Security configuration for the Bedrock client
struct SecurityConfig {
  /// Maximum concurrent requests per client (default: 10)
  int max_concurrent_requests = 10;

  /// Connection timeout (default: 5 seconds)
  std::chrono::seconds connection_timeout{5};

  /// Request timeout (default: 120 seconds)
  std::chrono::seconds request_timeout{120};

  /// Maximum prompt length in characters (default: 200000)
  size_t max_prompt_length = 200000;

  /// Maximum total message content length (default: 200000)
  size_t max_message_length = 200000;
};

/// Configuration for Bedrock client
///
/// When none of `profile`, `role_arn` and `web_identity_token_file` is set
/// and the `AWS_BEARER_TOKEN_BEDROCK` environment variable has an API key of
/// Amazon Bedrock, the requests carry the key instead of a signature.
struct BedrockConfig {
  /// AWS region (e.g., "us-east-1"). If empty, uses AWS_REGION env var.
  std::string region;

  /// AWS profile name for credential resolution. If empty, uses default chain.
  std::string profile;

  /// Custom endpoint URL for VPC endpoints or local testing.
  std::string endpoint_override;

  /// IAM role ARN for cross-account access via STS AssumeRole.
  /// If set, the provider will assume this role before making API calls.
  std::string role_arn;

  /// External ID for STS AssumeRole (optional, for enhanced security).
  std::string external_id;

  /// Path to web identity token file for EKS/OIDC authentication.
  /// Used with role_arn for web identity federation.
  std::string web_identity_token_file;

  /// Role session name for STS AssumeRole (default:
  /// "bedrock-provider-session").
  std::string role_session_name = "bedrock-provider-session";

  /// Security configuration
  SecurityConfig security;

  /// Whether the application initializes the AWS SDK for C++ itself: it has
  /// called `Aws::InitAPI` before the provider is used, and it calls
  /// `Aws::ShutdownAPI` after the last client of the provider is destroyed.
  ///
  /// The provider does not call `Aws::InitAPI` then. The AWS SDK counts the
  /// calls: a second `Aws::InitAPI` initializes nothing, and it makes the
  /// `Aws::ShutdownAPI` of the application do nothing as well, so the threads
  /// of the AWS SDK are still running when the static objects that they use
  /// are destroyed at the exit of the process.
  bool aws_sdk_initialized_by_application = false;
};

/// Credentials of AWS that an application supplies (see
/// `AwsCredentialsSource`)
struct AwsCredentials {
  std::string access_key_id;
  std::string secret_access_key;
  /// The session token of temporary credentials; empty for long-term ones
  std::string session_token;
};

/// Returns the credentials of AWS to sign a request with. It is called while
/// the client is created, and then for every request, from the thread that
/// sends it: finding the credentials once, and renewing them before they
/// expire, is up to the application. Nothing is ever sent unsigned: if no
/// access key comes back, creating the client throws `ConfigurationError`,
/// and a request fails without being sent. An exception of the source fails
/// them with its message.
using AwsCredentialsSource = std::function<AwsCredentials()>;

/// Create a Bedrock client with default configuration
/// Uses AWS_REGION environment variable and default credential chain
/// @throws ConfigurationError if region is not configured
/// @return Configured Bedrock client
Client create_client();

/// Create a Bedrock client with explicit configuration
/// @param config Bedrock configuration
/// @throws ConfigurationError if region is not configured
/// @return Configured Bedrock client
Client create_client(const BedrockConfig& config);

/// Create a Bedrock client for an application that finds the credentials of
/// AWS in its own way, such as a credential chain of its own. The provider
/// then never looks for credentials itself: neither in the environment, nor
/// in the shared configuration files, nor at the metadata services.
///
/// An API key of Amazon Bedrock in `AWS_BEARER_TOKEN_BEDROCK` is still used
/// instead of a signature, and then the source is not called.
/// @param config Bedrock configuration; `profile`, `role_arn` and
///        `web_identity_token_file` name an identity for the provider to
///        find, so they must be empty
/// @param credentials The source of the credentials
/// @throws ConfigurationError if region is not configured, the source is
///         empty or has no credentials, or the configuration names an
///         identity
/// @return Configured Bedrock client
Client create_client(const BedrockConfig& config,
                     AwsCredentialsSource credentials);

/// Try to create a Bedrock client using environment configuration
/// @return Optional client - has value if credentials and region are available
/// @note This is useful for chaining creation attempts with other providers
std::optional<Client> try_create_client();

/// List available foundation models in the user's AWS account
/// @param config Bedrock configuration (uses region and credentials)
/// @return Vector of ModelInfo for available models
/// @throws ConfigurationError if region is not configured
/// @throws std::runtime_error if API call fails
/// @note Every call queries the Bedrock API (`ListFoundationModels`)
std::vector<ModelInfo> list_available_models(const BedrockConfig& config = {});

/// Check that a model is offered in the configured Region: the model ID (or,
/// for an inference profile ID, the model ID after the geography prefix) is in
/// the `ListFoundationModels` result. Model access grants are not checked.
/// @param model_id The model identifier to validate
/// @param config Bedrock configuration
/// @return true if the model is accessible, false otherwise
/// @note This does not throw - returns false for any access issues
bool validate_model_access(const std::string& model_id,
                           const BedrockConfig& config = {});

/// Get the provider name
/// @return "bedrock"
constexpr const char* provider_name() {
  return "bedrock";
}

}  // namespace bedrock
}  // namespace ai
