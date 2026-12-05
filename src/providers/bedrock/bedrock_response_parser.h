#pragma once

#include "ai/types/generate_options.h"
#include "bedrock_transport.h"

#include <string>

namespace ai {
namespace bedrock {

/// Parses AWS Bedrock Converse API responses to SDK types
class BedrockResponseParser {
 public:
  BedrockResponseParser() = default;
  ~BedrockResponseParser() = default;

  /// Parse successful Converse response
  /// @param body the JSON of the response
  /// @return SDK GenerateResult; an error one if the body is not what
  ///         Converse answers with
  GenerateResult parse_converse_response(const std::string& body);

  /// Parse Converse error into GenerateResult
  /// @param response a failed response
  /// @return SDK GenerateResult with error information
  GenerateResult parse_converse_error(const TransportResponse& response);

  /// Map Bedrock stop reason ("end_turn", "tool_use", ...) to SDK
  /// FinishReason
  static FinishReason map_stop_reason(const std::string& reason);
};

}  // namespace bedrock
}  // namespace ai
