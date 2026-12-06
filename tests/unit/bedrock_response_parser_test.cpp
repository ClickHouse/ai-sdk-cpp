// Bedrock Response Parser Unit Tests
// Tests response parsing and error mapping

#include <gtest/gtest.h>

#ifdef AI_SDK_HAS_BEDROCK

#include "ai/bedrock.h"
#include "ai/core.h"
#include "providers/bedrock/bedrock_response_parser.h"

namespace ai {
namespace bedrock {
namespace {

class BedrockResponseParserTest : public ::testing::Test {
 protected:
  static TransportResponse failed(const char* name,
                                  const char* message,
                                  bool retryable) {
    TransportResponse response;
    response.status = 400;
    response.error_name = name;
    response.error_message = message;
    response.retryable = retryable;
    return response;
  }

  BedrockResponseParser parser_;
};

// Text, tool calls, stop reason, and usage are extracted from the response
TEST_F(BedrockResponseParserTest, ParsesTextAndToolCalls) {
  auto result = parser_.parse_converse_response(R"({
    "output": {
      "message": {
        "role": "assistant",
        "content": [
          {"text": "Let me check."},
          {"toolUse": {"toolUseId": "call_1", "name": "get_weather",
                       "input": {"city": "Paris"}}}
        ]
      }
    },
    "stopReason": "tool_use",
    "usage": {"inputTokens": 12, "outputTokens": 34, "totalTokens": 46},
    "metrics": {"latencyMs": 551}
  })");

  EXPECT_TRUE(result.is_success());
  EXPECT_EQ(result.text, "Let me check.");
  EXPECT_EQ(result.finish_reason, kFinishReasonToolCalls);
  ASSERT_EQ(result.tool_calls.size(), 1);
  EXPECT_EQ(result.tool_calls[0].id, "call_1");
  EXPECT_EQ(result.tool_calls[0].tool_name, "get_weather");
  EXPECT_EQ(result.tool_calls[0].arguments,
            (nlohmann::json{{"city", "Paris"}}));
  EXPECT_EQ(result.usage.prompt_tokens, 12);
  EXPECT_EQ(result.usage.completion_tokens, 34);
  EXPECT_EQ(result.usage.total_tokens, 46);
}

// The text blocks of the message are concatenated
TEST_F(BedrockResponseParserTest, ConcatenatesTextBlocks) {
  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"role": "assistant",
                           "content": [{"text": "SELECT "}, {"text": "1"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 3, "outputTokens": 2}
  })");

  EXPECT_TRUE(result.is_success());
  EXPECT_EQ(result.text, "SELECT 1");
  EXPECT_EQ(result.finish_reason, kFinishReasonStop);
  EXPECT_TRUE(result.tool_calls.empty());
  ASSERT_EQ(result.response_messages.size(), 1);
  EXPECT_EQ(result.response_messages[0].get_text(), "SELECT 1");
}

// A block of reasoning is kept as it came, in its place in the turn: Converse
// wants it back with the results of the tool calls
TEST_F(BedrockResponseParserTest, KeepsReasoningBlocksInTheTurn) {
  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"role": "assistant", "content": [
      {"reasoningContent": {"reasoningText": {"text": "",
                                              "signature": "c2lnbmF0dXJl"}}},
      {"text": "Let me check."},
      {"toolUse": {"toolUseId": "call_1", "name": "get_weather",
                   "input": {"city": "Paris"}}}]}},
    "stopReason": "tool_use",
    "usage": {"inputTokens": 20, "outputTokens": 10}
  })");

  EXPECT_TRUE(result.is_success());
  EXPECT_EQ(result.text, "Let me check.");
  EXPECT_EQ(result.finish_reason, kFinishReasonToolCalls);
  ASSERT_EQ(result.tool_calls.size(), 1);
  EXPECT_EQ(result.tool_calls[0].id, "call_1");

  ASSERT_EQ(result.response_messages.size(), 1);
  const auto& turn = result.response_messages[0];
  EXPECT_EQ(turn.role, kMessageRoleAssistant);
  ASSERT_EQ(turn.content.size(), 3);

  const auto* reasoning = std::get_if<ProviderContentPart>(&turn.content[0]);
  ASSERT_NE(reasoning, nullptr);
  EXPECT_EQ(reasoning->provider, "bedrock");
  EXPECT_EQ(reasoning->data, nlohmann::json::parse(R"({
    "reasoningContent": {"reasoningText": {"text": "",
                                           "signature": "c2lnbmF0dXJl"}}})"));

  const auto* text = std::get_if<TextContentPart>(&turn.content[1]);
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(text->text, "Let me check.");

  const auto* call = std::get_if<ToolCallContentPart>(&turn.content[2]);
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->id, "call_1");
  EXPECT_EQ(call->tool_name, "get_weather");
  EXPECT_EQ(call->arguments, (nlohmann::json{{"city", "Paris"}}));
}

// Redacted reasoning is kept the same way, after the text that it follows
TEST_F(BedrockResponseParserTest, KeepsRedactedReasoning) {
  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"role": "assistant", "content": [
      {"text": "Done."},
      {"reasoningContent": {"redactedContent": "cmVkYWN0ZWQ="}}]}},
    "stopReason": "end_turn"
  })");

  EXPECT_EQ(result.text, "Done.");
  ASSERT_EQ(result.response_messages.size(), 1);
  const auto& turn = result.response_messages[0];
  ASSERT_EQ(turn.content.size(), 2);
  EXPECT_NE(std::get_if<TextContentPart>(&turn.content[0]), nullptr);
  const auto* reasoning = std::get_if<ProviderContentPart>(&turn.content[1]);
  ASSERT_NE(reasoning, nullptr);
  EXPECT_EQ(reasoning->data, nlohmann::json::parse(R"({
    "reasoningContent": {"redactedContent": "cmVkYWN0ZWQ="}})"));
}

// Reasoning alone is not a turn of the conversation
TEST_F(BedrockResponseParserTest, ReasoningAloneIsNotATurn) {
  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"role": "assistant", "content": [
      {"reasoningContent": {"reasoningText": {"text": "Hm.",
                                              "signature": "c2lnbmF0dXJl"}}}]}},
    "stopReason": "end_turn"
  })");

  EXPECT_TRUE(result.is_success());
  EXPECT_TRUE(result.text.empty());
  EXPECT_TRUE(result.tool_calls.empty());
  EXPECT_TRUE(result.response_messages.empty());
}

// A tool call without an input has an empty object as its arguments
TEST_F(BedrockResponseParserTest, ToolCallWithoutInput) {
  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"content": [
      {"toolUse": {"toolUseId": "call_1", "name": "list_tables"}}]}},
    "stopReason": "tool_use"
  })");

  ASSERT_EQ(result.tool_calls.size(), 1);
  EXPECT_EQ(result.tool_calls[0].arguments, nlohmann::json::object());
  EXPECT_EQ(result.usage.total_tokens, 0);
}

TEST_F(BedrockResponseParserTest, MapsStopReasons) {
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("end_turn"),
            kFinishReasonStop);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("stop_sequence"),
            kFinishReasonStop);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("max_tokens"),
            kFinishReasonLength);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("tool_use"),
            kFinishReasonToolCalls);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("content_filtered"),
            kFinishReasonContentFilter);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("guardrail_intervened"),
            kFinishReasonContentFilter);
  EXPECT_EQ(BedrockResponseParser::map_stop_reason("a_new_stop_reason"),
            kFinishReasonStop);
}

// A body that is not what Converse answers with is an error, and not an
// exception; members of unexpected types are skipped
TEST_F(BedrockResponseParserTest, UnexpectedBodyIsAnError) {
  for (const char* body : {"", "<html>Bad Gateway</html>", "[1, 2]", "null"}) {
    auto result = parser_.parse_converse_response(body);
    EXPECT_FALSE(result.is_success()) << body;
    EXPECT_EQ(result.finish_reason, kFinishReasonError) << body;
    EXPECT_EQ(result.is_retryable, false) << body;
    EXPECT_NE(result.error_message().find("not a JSON object"),
              std::string::npos)
        << body;
  }

  auto result = parser_.parse_converse_response(R"({
    "output": {"message": {"content": [
      "text", {"text": 1}, {"toolUse": "call"}, {"text": "ok"}]}},
    "stopReason": 7,
    "usage": {"inputTokens": "many"}
  })");
  EXPECT_TRUE(result.is_success());
  EXPECT_EQ(result.text, "ok");
  EXPECT_TRUE(result.tool_calls.empty());
  EXPECT_EQ(result.finish_reason, kFinishReasonStop);
  EXPECT_EQ(result.usage.total_tokens, 0);
}

// Whether a request can be repeated is decided where its response is
// received, and the result carries it
TEST_F(BedrockResponseParserTest, ErrorKeepsRetryability) {
  auto throttled = parser_.parse_converse_error(
      failed("ThrottlingException", "Rate exceeded", true));
  EXPECT_EQ(throttled.is_retryable, true);

  auto invalid = parser_.parse_converse_error(
      failed("ValidationException", "Invalid request", false));
  EXPECT_EQ(invalid.is_retryable, false);
}

// Test error message contains exception name
TEST_F(BedrockResponseParserTest, ErrorMessageContainsExceptionName) {
  auto result = parser_.parse_converse_error(
      failed("ValidationException", "Invalid model ID", false));

  ASSERT_TRUE(result.error.has_value());
  EXPECT_EQ(*result.error, "ValidationException: Invalid model ID");
}

// An error without a name, such as a failed connection
TEST_F(BedrockResponseParserTest, ErrorWithoutName) {
  auto result =
      parser_.parse_converse_error(failed("", "Connection refused", true));

  ASSERT_TRUE(result.error.has_value());
  EXPECT_EQ(*result.error, "BedrockError: Connection refused");
}

// Test error result has correct finish reason
TEST_F(BedrockResponseParserTest, ErrorResultHasErrorFinishReason) {
  auto result = parser_.parse_converse_error(
      failed("ValidationException", "Test error", false));

  EXPECT_EQ(result.finish_reason, kFinishReasonError);
  EXPECT_FALSE(result.is_success());
}

}  // namespace
}  // namespace bedrock
}  // namespace ai

#else  // AI_SDK_HAS_BEDROCK

// Placeholder test when Bedrock is not enabled
TEST(BedrockResponseParserTest, BedrockNotEnabled) {
  GTEST_SKIP() << "Bedrock provider not enabled. Set AI_SDK_ENABLE_BEDROCK=ON";
}

#endif  // AI_SDK_HAS_BEDROCK
