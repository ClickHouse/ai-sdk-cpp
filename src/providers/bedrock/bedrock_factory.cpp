#include "bedrock_factory.h"

#include "ai/bedrock.h"
#include "ai/errors.h"
#include "bedrock_client.h"
#include "bedrock_transport.h"
#include "model_discovery.h"
#include "secure_logger.h"

#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>

namespace ai {
namespace bedrock {

// This file is where the provider meets the AWS SDK: `make_transports` builds
// the services of Bedrock over it, and everything else of the provider talks
// to them in JSON.

Client create_client() {
  // Create client with default configuration
  // Uses AWS_REGION environment variable and default credential chain
  BedrockConfig config;
  return create_client(config);
}

Client create_client(const BedrockConfig& config) {
  // Create client with explicit configuration
  SecureLogger::log_debug("Creating Bedrock client with explicit config");
  return Client(
      std::make_unique<BedrockClient>(config, make_transports(config)));
}

Client create_client(const BedrockConfig& config,
                     AwsCredentialsSource credentials) {
  SecureLogger::log_debug(
      "Creating Bedrock client with the credentials of the application");
  return Client(std::make_unique<BedrockClient>(
      config, make_transports(config, std::move(credentials))));
}

std::optional<Client> try_create_client() {
  // Try to create client without throwing
  // Returns nullopt if credentials or region are unavailable
  SecureLogger::log_debug("Attempting to create Bedrock client");

  try {
    BedrockConfig config;
    auto client =
        std::make_unique<BedrockClient>(config, make_transports(config));

    if (client->is_valid()) {
      SecureLogger::log_debug("Bedrock client created successfully");
      return Client(std::move(client));
    }

    SecureLogger::log_debug("Bedrock client is not valid");
    return std::nullopt;

  } catch (const ConfigurationError& e) {
    // Configuration error (e.g., missing region) - return nullopt
    SecureLogger::log_debug("Bedrock client creation failed: " +
                            std::string(e.what()));
    return std::nullopt;
  } catch (const std::exception& e) {
    // Any other error - return nullopt
    SecureLogger::log_debug("Bedrock client creation failed with exception: " +
                            std::string(e.what()));
    return std::nullopt;
  }
}

std::vector<ModelInfo> list_available_models(const BedrockConfig& config) {
  // List available models from user's AWS account
  SecureLogger::log_debug("Listing available models");

  try {
    ModelDiscovery discovery(make_transports(config).control_plane);
    return discovery.list_models();
  } catch (const std::exception& e) {
    SecureLogger::log_error("Failed to list models: " + std::string(e.what()));
    throw;
  }
}

bool validate_model_access(const std::string& model_id,
                           const BedrockConfig& config) {
  // Validate model access - returns false for any access issues, does not throw
  SecureLogger::log_debug("Validating model access: " + model_id);

  try {
    ModelDiscovery discovery(make_transports(config).control_plane);
    return discovery.is_model_accessible(model_id);
  } catch (const std::exception& e) {
    SecureLogger::log_debug("Model access validation failed: " +
                            std::string(e.what()));
    return false;
  }
}

}  // namespace bedrock
}  // namespace ai
