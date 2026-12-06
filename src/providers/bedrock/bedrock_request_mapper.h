#pragma once

#include "ai/types/generate_options.h"

#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace ai {
namespace bedrock {

/// `ProviderContentPart::provider` of the blocks of a Converse message that
/// have no provider-neutral form and go back to Converse as they came: the
/// blocks of reasoning (`reasoningContent`). `BedrockResponseParser` records
/// them in the turn of the assistant, and the mapper sends them back in their
/// place when that turn is a part of the next request.
inline constexpr const char* kBedrockProviderName = "bedrock";

/// Maps SDK options to the body of a Bedrock Converse / ConverseStream
/// request
class BedrockRequestMapper {
 public:
  /// The JSON that both `Converse` and `ConverseStream` take. The model is
  /// not a part of it: it is in the path of the request.
  nlohmann::json map_to_converse_body(const GenerateOptions& options) const;

  /// The text of a body to send. A byte sequence that is not UTF-8 (in a
  /// prompt, or in a result of a tool) is replaced with U+FFFD instead of
  /// failing the request: JSON cannot carry it.
  static std::string serialize(const nlohmann::json& body);

  /// Whether the model rejects sampling parameters (`temperature`, `top_p`).
  /// Recognizes model IDs with or without a cross-region inference profile
  /// prefix (e.g. `us.anthropic.claude-opus-5-5`).
  static bool rejects_sampling_parameters(const std::string& model_id);

 private:
  nlohmann::json convert_messages(const Messages& messages) const;

  std::optional<nlohmann::json> convert_message(const Message& message) const;

  nlohmann::json build_inference_config(const GenerateOptions& options) const;

  std::optional<nlohmann::json> build_tool_config(
      const GenerateOptions& options) const;
};

}  // namespace bedrock
}  // namespace ai
