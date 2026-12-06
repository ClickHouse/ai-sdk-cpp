#include "bedrock_response_parser.h"

#include "ai/logger.h"
#include "bedrock_json.h"
#include "bedrock_request_mapper.h"

namespace ai {
namespace bedrock {

GenerateResult BedrockResponseParser::parse_converse_response(
    const std::string& body) {
  ai::logger::log_debug("Parsing Bedrock Converse response");

  const auto response =
      nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
  if (!response.is_object()) {
    GenerateResult result(
        "Bedrock API error: the response of Converse is not a JSON object");
    result.finish_reason = kFinishReasonError;
    result.is_retryable = false;
    return result;
  }

  GenerateResult gen_result;

  // The blocks of the output message, in their order: the text, the tool
  // calls and the reasoning. A block of reasoning (`reasoningContent`: the
  // reasoning with its signature, or redacted content) has no
  // provider-neutral form, and Converse wants it back as it came, in the turn
  // that it is a part of, when the results of the tool calls of that turn are
  // sent. It is kept as a `ProviderContentPart`.
  MessageContent turn;
  bool has_reasoning = false;
  const auto& content = json_member(
      json_member(json_member(response, "output"), "message"), "content");
  if (content.is_array()) {
    for (const auto& block : content) {
      const auto& text = json_member(block, "text");
      if (text.is_string()) {
        auto piece = text.get<std::string>();
        gen_result.text += piece;
        if (!piece.empty()) {
          turn.emplace_back(TextContentPart{std::move(piece)});
        }
      }

      const auto& tool_use = json_member(block, "toolUse");
      if (tool_use.is_object()) {
        const auto& input = json_member(tool_use, "input");
        gen_result.tool_calls.emplace_back(
            json_string(json_member(tool_use, "toolUseId")),
            json_string(json_member(tool_use, "name")),
            input.is_null() ? nlohmann::json::object() : input);
        const auto& call = gen_result.tool_calls.back();
        turn.emplace_back(
            ToolCallContentPart{call.id, call.tool_name, call.arguments});
        ai::logger::log_debug("Parsed Bedrock tool call: {}", call.tool_name);
      }

      if (json_member(block, "reasoningContent").is_object()) {
        turn.emplace_back(ProviderContentPart{kBedrockProviderName, block});
        has_reasoning = true;
      }
    }
    ai::logger::log_debug("Extracted text length: {}",
                          gen_result.text.length());

    // The response message. A turn with reasoning is given as Converse gave
    // it, so that it is sent back with the reasoning in its place; reasoning
    // alone is not a turn, there is nothing to answer. Without reasoning the
    // text is all that the message has to keep: the tool calls are in
    // `tool_calls`.
    if (has_reasoning &&
        (!gen_result.text.empty() || !gen_result.tool_calls.empty())) {
      gen_result.response_messages.emplace_back(kMessageRoleAssistant,
                                                std::move(turn));
    } else if (!gen_result.text.empty()) {
      gen_result.response_messages.push_back(
          Message::assistant(gen_result.text));
    }
  }

  // Map stop reason to finish reason
  gen_result.finish_reason =
      map_stop_reason(json_string(json_member(response, "stopReason")));
  ai::logger::log_debug("Stop reason mapped to: {}",
                        gen_result.finishReasonToString());

  // Extract usage information
  const auto& usage = json_member(response, "usage");
  gen_result.usage.prompt_tokens = json_int(json_member(usage, "inputTokens"));
  gen_result.usage.completion_tokens =
      json_int(json_member(usage, "outputTokens"));
  gen_result.usage.total_tokens =
      gen_result.usage.prompt_tokens + gen_result.usage.completion_tokens;

  if (gen_result.usage.total_tokens > 0) {
    ai::logger::log_debug("Token usage - input: {}, output: {}, total: {}",
                          gen_result.usage.prompt_tokens,
                          gen_result.usage.completion_tokens,
                          gen_result.usage.total_tokens);
  }

  return gen_result;
}

GenerateResult BedrockResponseParser::parse_converse_error(
    const TransportResponse& response) {
  ai::logger::log_debug("Parsing Bedrock error: {} - {}", response.error_name,
                        response.error_message);

  GenerateResult result;
  result.finish_reason = kFinishReasonError;

  // Build descriptive error message with AWS error code
  if (!response.error_name.empty()) {
    result.error = response.error_name + ": " + response.error_message;
  } else {
    result.error = "BedrockError: " + response.error_message;
  }

  // Whether the request can be repeated is told where the response is
  // received: by the name of the error, and by the HTTP status
  result.is_retryable = response.retryable;

  ai::logger::log_debug("Error is retryable: {}",
                        result.is_retryable.value_or(false));

  return result;
}

FinishReason BedrockResponseParser::map_stop_reason(const std::string& reason) {
  if (reason == "max_tokens") {
    return kFinishReasonLength;
  }
  // Guardrail intervention is a form of content filtering
  if (reason == "content_filtered" || reason == "guardrail_intervened") {
    return kFinishReasonContentFilter;
  }
  if (reason == "tool_use") {
    return kFinishReasonToolCalls;
  }
  // "end_turn" and "stop_sequence" are normal completion; an unknown stop
  // reason is taken for one as well
  return kFinishReasonStop;
}

}  // namespace bedrock
}  // namespace ai
