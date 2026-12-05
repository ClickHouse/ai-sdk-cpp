#pragma once

#include "ai/bedrock.h"  // For SecurityConfig, BedrockConfig, ModelInfo

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Forward declarations for AWS SDK types
namespace Aws {
namespace Bedrock {
class BedrockClient;
}
}  // namespace Aws

namespace ai {
namespace bedrock {

/// Lists the foundation models available in a Region
class ModelDiscovery {
 public:
  /// Create model discovery with configuration
  explicit ModelDiscovery(const BedrockConfig& config);

  /// Destructor
  ~ModelDiscovery();

  /// List available models (calls `ListFoundationModels`)
  /// @return Vector of ModelInfo for available models
  /// @throws std::runtime_error if API call fails
  std::vector<ModelInfo> list_models();

  /// The IDs that the Converse API can be asked with on demand: the
  /// system-defined inference profiles of the models that output text
  /// (`ListInferenceProfiles`), followed by the models that output text and
  /// are invoked on demand by their own IDs (`ListFoundationModels`). A
  /// current model is usually invoked through an inference profile only, and
  /// its own ID is refused. Model access grants are not checked.
  /// @throws std::runtime_error if an API call fails
  std::vector<std::string> list_converse_model_ids();

  /// Check if a specific model is accessible
  /// @param model_id The model identifier to check
  /// @return true if model is in the available list
  bool is_model_accessible(const std::string& model_id);

 private:
  /// Fetch models from AWS API
  std::vector<ModelInfo> fetch_models_from_api();

  /// Initialize the Bedrock client
  void initialize_client(const BedrockConfig& config);

  std::shared_ptr<Aws::Bedrock::BedrockClient> client_;
  std::string region_;
};

}  // namespace bedrock
}  // namespace ai
