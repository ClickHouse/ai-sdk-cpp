#pragma once

#include "ai/bedrock.h"  // For ModelInfo
#include "bedrock_transport.h"

#include <memory>
#include <string>
#include <vector>

namespace ai {
namespace bedrock {

/// Lists the foundation models available in a Region
class ModelDiscovery {
 public:
  /// @param control_plane the control plane service of Bedrock
  explicit ModelDiscovery(std::shared_ptr<BedrockTransport> control_plane);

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
  std::shared_ptr<BedrockTransport> control_plane_;
};

}  // namespace bedrock
}  // namespace ai
