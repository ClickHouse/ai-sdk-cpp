#include "anthropic_response_parser.h"

#include "../../utils/response_utils.h"
#include "ai/logger.h"

namespace ai {
namespace anthropic {

GenerateResult AnthropicResponseParser::parse_success_completion_response(
    const nlohmann::json& response) {
  ai::logger::log_debug("Parsing Anthropic messages response");

  GenerateResult result;

  // Extract basic fields
  result.id = response.value("id", "");
  result.model = response.value("model", "");

  ai::logger::log_debug("Response ID: {}, Model: {}",
                        result.id.value_or("none"),
                        result.model.value_or("unknown"));

  // Extract content from the response
  if (response.contains("content") && response["content"].is_array()) {
    std::string full_text;
    MessageContent turn;

    for (const auto& content_block : response["content"]) {
      if (content_block.contains("type")) {
        std::string type = content_block["type"];

        if (type == "text" && content_block.contains("text")) {
          auto text = content_block["text"].get<std::string>();
          full_text += text;
          turn.emplace_back(ProviderContentPart{
              "anthropic",
              {{"type", "raw_paired_block"}, {"block", content_block}}});
          turn.emplace_back(TextContentPart{std::move(text)});
        } else if (type == "thinking" || type == "redacted_thinking") {
          turn.emplace_back(ProviderContentPart{"anthropic", content_block});
        } else if (type == "tool_use") {
          // Parse Anthropic tool use
          if (content_block.contains("id") && content_block.contains("name") &&
              content_block.contains("input")) {
            std::string call_id = content_block["id"];
            std::string function_name = content_block["name"];
            const JsonValue& arguments = content_block["input"];

            ToolCall tool_call(call_id, function_name, arguments);
            result.tool_calls.push_back(tool_call);
            turn.emplace_back(ProviderContentPart{
                "anthropic",
                {{"type", "raw_paired_block"}, {"block", content_block}}});
            turn.emplace_back(
                ToolCallContentPart{call_id, function_name, arguments});

            ai::logger::log_debug(
                "Parsed Anthropic tool call: {} with args: {}", function_name,
                arguments.dump());
          }
        } else {
          turn.emplace_back(ProviderContentPart{
              "anthropic", {{"type", "raw_block"}, {"block", content_block}}});
        }
      }
    }

    result.text = full_text;
    ai::logger::log_debug(
        "Extracted message content - length: {}, tool calls: {}",
        result.text.length(), result.tool_calls.size());

    // Add assistant response to messages
    if (!turn.empty()) {
      result.response_messages.emplace_back(kMessageRoleAssistant,
                                            std::move(turn));
    }
  }

  // Extract stop reason
  if (response.contains("stop_reason")) {
    std::string stop_reason = response["stop_reason"];
    result.finish_reason = parse_stop_reason(stop_reason);
    ai::logger::log_debug("Stop reason: {}", stop_reason);
  }

  // Extract usage
  if (response.contains("usage")) {
    auto& usage = response["usage"];
    result.usage.prompt_tokens = usage.value("input_tokens", 0);
    result.usage.completion_tokens = usage.value("output_tokens", 0);
    result.usage.total_tokens =
        result.usage.prompt_tokens + result.usage.completion_tokens;
    ai::logger::log_debug("Token usage - input: {}, output: {}, total: {}",
                          result.usage.prompt_tokens,
                          result.usage.completion_tokens,
                          result.usage.total_tokens);
  }

  // Store full metadata
  result.provider_metadata = response.dump();

  return result;
}

GenerateResult AnthropicResponseParser::parse_error_completion_response(
    int status_code,
    const std::string& body) {
  return utils::parse_standard_error_response("Anthropic", status_code, body);
}

EmbeddingResult AnthropicResponseParser::parse_success_embedding_response(
    const nlohmann::json& response) {
  ai::logger::log_debug("Parsing Anthropic embeddings response");

  EmbeddingResult result;

  // Extract basic fields
  result.model = response.value("model", "");

  // Extract choices
  if (response.contains("data") && !response["data"].empty()) {
    result.data = response["data"];
  }

  // Extract usage
  if (response.contains("usage")) {
    auto& usage = response["usage"];
    result.usage.prompt_tokens = usage.value("prompt_tokens", 0);
    result.usage.completion_tokens = usage.value("completion_tokens", 0);
    result.usage.total_tokens = usage.value("total_tokens", 0);
    ai::logger::log_debug("Token usage - prompt: {}, completion: {}, total: {}",
                          result.usage.prompt_tokens,
                          result.usage.completion_tokens,
                          result.usage.total_tokens);
  }

  // Store full metadata
  result.provider_metadata = response.dump();

  return result;
}

EmbeddingResult AnthropicResponseParser::parse_error_embedding_response(
    int status_code,
    const std::string& body) {
  auto generate_result =
      utils::parse_standard_error_response("Anthropic", status_code, body);
  return EmbeddingResult(generate_result.error);
}

FinishReason AnthropicResponseParser::parse_stop_reason(
    const std::string& reason) {
  if (reason == "end_turn") {
    return kFinishReasonStop;
  }
  if (reason == "max_tokens") {
    return kFinishReasonLength;
  }
  if (reason == "stop_sequence") {
    return kFinishReasonStop;
  }
  if (reason == "tool_use") {
    return kFinishReasonToolCalls;
  }
  if (reason == "refusal") {
    // Safety classifiers declined the request (HTTP 200, details in
    // `stop_details`).
    return kFinishReasonContentFilter;
  }
  return kFinishReasonStop;
}

}  // namespace anthropic
}  // namespace ai
