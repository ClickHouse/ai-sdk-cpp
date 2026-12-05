#include "model_discovery.h"

#include "bedrock_json.h"
#include "secure_logger.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace ai {
namespace bedrock {

namespace {

// Extract provider from model ID (e.g., "anthropic" from
// "anthropic.claude-3-5-sonnet-v1:0")
std::string extract_provider(const std::string& model_id) {
  auto dot_pos = model_id.find('.');
  if (dot_pos != std::string::npos) {
    return model_id.substr(0, dot_pos);
  }
  return "unknown";
}

/// Whether a JSON array has a string
bool contains_string(const nlohmann::json& array, const char* value) {
  return array.is_array() && std::any_of(array.begin(), array.end(),
                                         [&](const nlohmann::json& item) {
                                           return item.is_string() &&
                                                  json_string(item) == value;
                                         });
}

/// Calls an operation of the control plane that lists something, and
/// returns the JSON object of its response.
/// @throws std::runtime_error with the name of the operation, which tells
///         what permission is missing
nlohmann::json call_list_operation(
    BedrockTransport& control_plane,
    const std::string& operation,
    const std::string& path,
    std::vector<std::pair<std::string, std::string>> query) {
  TransportRequest request;
  request.operation = operation;
  request.method = TransportRequest::Method::kGet;
  request.path = {path};
  request.query = std::move(query);

  const auto response = control_plane.send(request);
  if (!response.success) {
    std::string message = operation + ": ";
    if (!response.error_name.empty()) {
      message += response.error_name + ": ";
    }
    throw std::runtime_error(message + response.error_message);
  }

  auto json =
      nlohmann::json::parse(response.body, nullptr, /*allow_exceptions=*/false);
  if (!json.is_object()) {
    throw std::runtime_error(operation + ": the response is not a JSON object");
  }
  return json;
}

}  // namespace

ModelDiscovery::ModelDiscovery(std::shared_ptr<BedrockTransport> control_plane)
    : control_plane_(std::move(control_plane)) {}

std::vector<ModelInfo> ModelDiscovery::list_models() {
  nlohmann::json listed;
  try {
    listed = call_list_operation(*control_plane_, "ListFoundationModels",
                                 "foundation-models", {});
  } catch (const std::exception& e) {
    SecureLogger::log_error("Failed to list foundation models: " +
                            std::string(e.what()));
    throw std::runtime_error("Failed to list foundation models: " +
                             std::string(e.what()));
  }

  std::vector<ModelInfo> models;
  const auto& summaries = json_member(listed, "modelSummaries");
  if (summaries.is_array()) {
    for (const auto& summary : summaries) {
      ModelInfo info;
      info.model_id = json_string(json_member(summary, "modelId"));
      info.provider = extract_provider(info.model_id);
      info.name = json_string(json_member(summary, "modelName"));

      // Check streaming support
      info.supports_streaming =
          json_bool(json_member(summary, "responseStreamingSupported"));

      // Check for system prompt support (inferred from input modalities)
      const auto& input_modalities = json_member(summary, "inputModalities");
      info.supports_system_prompt = contains_string(input_modalities, "TEXT");

      // Build capabilities list
      if (input_modalities.is_array()) {
        for (const auto& modality : input_modalities) {
          const std::string name = json_string(modality);
          if (name == "TEXT") {
            info.capabilities.push_back("text");
          } else if (name == "IMAGE") {
            info.capabilities.push_back("image");
          } else if (name == "EMBEDDING") {
            info.capabilities.push_back("embedding");
          }
        }
      }

      models.push_back(std::move(info));
    }
  }

  SecureLogger::log_info("Fetched " + std::to_string(models.size()) +
                         " models from Bedrock API");
  return models;
}

std::vector<std::string> ModelDiscovery::list_converse_model_ids() {
  // The models that output text. Without `byInferenceType`: a model that is
  // not invoked on demand by its own ID is the one an inference profile is
  // for.
  const auto listed_models =
      call_list_operation(*control_plane_, "ListFoundationModels",
                          "foundation-models", {{"byOutputModality", "TEXT"}});

  std::set<std::string> text_models;
  std::vector<std::string> on_demand_models;
  const auto& model_summaries = json_member(listed_models, "modelSummaries");
  if (model_summaries.is_array()) {
    for (const auto& summary : model_summaries) {
      const std::string model_id = json_string(json_member(summary, "modelId"));
      if (model_id.empty()) {
        continue;
      }
      text_models.insert(model_id);
      if (contains_string(json_member(summary, "inferenceTypesSupported"),
                          "ON_DEMAND")) {
        on_demand_models.push_back(model_id);
      }
    }
  }

  // A profile names its models by ARN:
  // "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-...".
  const auto is_text_model = [&text_models](const nlohmann::json& model) {
    const std::string model_arn = json_string(json_member(model, "modelArn"));
    const auto slash = model_arn.rfind('/');
    return slash != std::string::npos &&
           text_models.count(model_arn.substr(slash + 1)) != 0;
  };

  std::vector<std::string> ids;
  std::string next_token;
  do {
    std::vector<std::pair<std::string, std::string>> query;
    if (!next_token.empty()) {
      query.emplace_back("nextToken", next_token);
    }
    query.emplace_back("type", "SYSTEM_DEFINED");
    const auto listed_profiles =
        call_list_operation(*control_plane_, "ListInferenceProfiles",
                            "inference-profiles", std::move(query));

    const auto& profile_summaries =
        json_member(listed_profiles, "inferenceProfileSummaries");
    if (profile_summaries.is_array()) {
      for (const auto& profile : profile_summaries) {
        if (json_string(json_member(profile, "status")) != "ACTIVE") {
          continue;
        }
        const auto& profile_models = json_member(profile, "models");
        const std::string profile_id =
            json_string(json_member(profile, "inferenceProfileId"));
        if (!profile_id.empty() && profile_models.is_array() &&
            std::any_of(profile_models.begin(), profile_models.end(),
                        is_text_model)) {
          ids.push_back(profile_id);
        }
      }
    }
    next_token = json_string(json_member(listed_profiles, "nextToken"));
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

}  // namespace bedrock
}  // namespace ai
