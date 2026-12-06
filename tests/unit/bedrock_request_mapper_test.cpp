// Bedrock Request Mapper Unit Tests
// Tests message conversion, parameter mapping, and system prompt handling:
// the JSON body of a request of the Converse API

#include <gtest/gtest.h>

#ifdef AI_SDK_HAS_BEDROCK

#include "ai/bedrock.h"
#include "ai/types/generate_options.h"
#include "ai/types/message.h"
#include "ai/types/tool.h"
#include "providers/bedrock/bedrock_request_mapper.h"

namespace ai {
namespace bedrock {
namespace {

using Json = nlohmann::json;

class BedrockRequestMapperTest : public ::testing::Test {
 protected:
  BedrockRequestMapper mapper_;
};

Json text_block(const char* text) {
  return Json{{"text", text}};
}

// Test basic prompt-to-message conversion
TEST_F(BedrockRequestMapperTest, ConvertsPromptToUserMessage) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Hello, world!";

  const auto body = mapper_.map_to_converse_body(options);

  const Json expected = {
      {"messages",
       Json::array(
           {{{"role", "user"},
             {"content", Json::array({text_block("Hello, world!")})}}})}};
  EXPECT_EQ(body, expected);
}

// The model is a part of the path of the request, and not of its body
TEST_F(BedrockRequestMapperTest, BodyHasNoModelId) {
  GenerateOptions options;
  options.model = "custom-model-id";
  options.prompt = "Test";

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_FALSE(body.contains("modelId"));
  EXPECT_EQ(BedrockRequestMapper::serialize(body).find("custom-model-id"),
            std::string::npos);
}

// Test max_tokens mapping
TEST_F(BedrockRequestMapperTest, MapsMaxTokens) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Test";
  options.max_tokens = 1000;

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_EQ(body["inferenceConfig"], (Json{{"maxTokens", 1000}}));
}

// Without the parameters of inference there is no `inferenceConfig`
TEST_F(BedrockRequestMapperTest, OmitsEmptyInferenceConfig) {
  GenerateOptions options;
  options.model = models::kNovaLite;
  options.prompt = "Test";

  EXPECT_FALSE(
      mapper_.map_to_converse_body(options).contains("inferenceConfig"));
}

// Test temperature mapping
TEST_F(BedrockRequestMapperTest, MapsTemperature) {
  GenerateOptions options;
  options.model = models::kNovaLite;
  options.prompt = "Test";
  options.temperature = 0.7;

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_DOUBLE_EQ(body["inferenceConfig"]["temperature"].get<double>(), 0.7);
}

// Test top_p mapping
TEST_F(BedrockRequestMapperTest, MapsTopP) {
  GenerateOptions options;
  options.model = models::kNovaLite;
  options.prompt = "Test";
  options.top_p = 0.9;

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_DOUBLE_EQ(body["inferenceConfig"]["topP"].get<double>(), 0.9);
}

// Test system prompt mapping
TEST_F(BedrockRequestMapperTest, MapsSystemPrompt) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Test";
  options.system = "You are a helpful assistant.";

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_EQ(body["system"],
            Json::array({text_block("You are a helpful assistant.")}));
}

// Test messages conversion
TEST_F(BedrockRequestMapperTest, ConvertsMessages) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.messages = {
      Message::user("Hello"),
      Message::assistant("Hi there!"),
      Message::user("How are you?"),
  };

  const auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 3);
  EXPECT_EQ(messages[0]["role"], "user");
  EXPECT_EQ(messages[0]["content"], Json::array({text_block("Hello")}));
  EXPECT_EQ(messages[1]["role"], "assistant");
  EXPECT_EQ(messages[1]["content"], Json::array({text_block("Hi there!")}));
  EXPECT_EQ(messages[2]["role"], "user");
  EXPECT_EQ(messages[2]["content"], Json::array({text_block("How are you?")}));
  EXPECT_FALSE(body.contains("system"));
}

// Claude models that reject sampling parameters do not get them
TEST_F(BedrockRequestMapperTest, DropsSamplingParametersForClaude) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Test";
  options.temperature = 0.7;
  options.top_p = 0.9;

  auto body = mapper_.map_to_converse_body(options);
  EXPECT_FALSE(body.contains("inferenceConfig"));

  options.max_tokens = 100;
  body = mapper_.map_to_converse_body(options);
  EXPECT_EQ(body["inferenceConfig"], (Json{{"maxTokens", 100}}));
}

TEST_F(BedrockRequestMapperTest, RecognizesSamplingRejectingModels) {
  EXPECT_TRUE(BedrockRequestMapper::rejects_sampling_parameters(
      "anthropic.claude-opus-5-5"));
  EXPECT_TRUE(BedrockRequestMapper::rejects_sampling_parameters(
      "us.anthropic.claude-sonnet-5-5"));
  EXPECT_TRUE(BedrockRequestMapper::rejects_sampling_parameters(
      "global.anthropic.claude-fable-5-2"));
  EXPECT_TRUE(BedrockRequestMapper::rejects_sampling_parameters(
      "arn:aws:bedrock:us-east-1:123456789012:inference-profile/"
      "us.anthropic.claude-haiku-5-5"));
  EXPECT_FALSE(BedrockRequestMapper::rejects_sampling_parameters(
      "anthropic.claude-sonnet-4-6"));
  EXPECT_FALSE(
      BedrockRequestMapper::rejects_sampling_parameters(models::kNovaLite));
  EXPECT_FALSE(
      BedrockRequestMapper::rejects_sampling_parameters(models::kLlama3_8B));
}

// System messages inside `messages` become system content blocks
TEST_F(BedrockRequestMapperTest, MergesSystemMessagesIntoSystem) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.system = "Be brief.";
  options.messages = {
      Message::system("Answer in English."),
      Message::user("Hello"),
  };

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_EQ(body["system"], Json::array({text_block("Be brief."),
                                         text_block("Answer in English.")}));
  ASSERT_EQ(body["messages"].size(), 1);
  EXPECT_EQ(body["messages"][0]["role"], "user");
}

// With only system messages, the prompt becomes the conversation
TEST_F(BedrockRequestMapperTest, UsesPromptWhenOnlySystemMessages) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Hello";
  options.messages = {Message::system("Be brief.")};

  const auto body = mapper_.map_to_converse_body(options);

  EXPECT_EQ(body["system"], Json::array({text_block("Be brief.")}));
  ASSERT_EQ(body["messages"].size(), 1);
  EXPECT_EQ(body["messages"][0]["role"], "user");
  EXPECT_EQ(body["messages"][0]["content"], Json::array({text_block("Hello")}));
}

// Dropping a system message between two user turns merges them, because
// Converse requires alternating roles
TEST_F(BedrockRequestMapperTest, MergesAdjacentSameRoleTurns) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.messages = {
      Message::user("First"),
      Message::system("Answer in English."),
      Message::user("Second"),
      Message::assistant("Reply"),
  };

  const auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 2);
  EXPECT_EQ(messages[0]["role"], "user");
  EXPECT_EQ(messages[0]["content"],
            Json::array({text_block("First"), text_block("Second")}));
  EXPECT_EQ(messages[1]["role"], "assistant");
}

// When a text turn and a tool result turn are merged, the tool results come
// first, as Claude requires
TEST_F(BedrockRequestMapperTest, MergedTurnPutsToolResultsFirst) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.messages = {
      Message::user("Weather in Paris?"),
      Message::assistant_with_tools(
          "",
          {ToolCallContentPart("call_1", "get_weather", {{"city", "Paris"}})}),
      Message::user("Also, answer in French."),
      Message::tool_results({ToolResultContentPart(
          "call_1", JsonValue{{"temperature", 20}}, false)}),
      Message::user("Thanks!"),
  };

  const auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 3);
  const auto& merged = messages[2];
  EXPECT_EQ(merged["role"], "user");
  ASSERT_EQ(merged["content"].size(), 3);
  EXPECT_EQ(merged["content"][0]["toolResult"]["toolUseId"], "call_1");
  EXPECT_EQ(merged["content"][1], text_block("Also, answer in French."));
  EXPECT_EQ(merged["content"][2], text_block("Thanks!"));
}

ToolSet make_weather_tools() {
  ToolSet tools;
  tools["get_weather"] =
      Tool("Get the weather for a city",
           {{"type", "object"},
            {"properties", {{"city", {{"type", "string"}}}}},
            {"required", {"city"}}},
           [](const JsonValue&, const ToolExecutionContext&) {
             return JsonValue{{"temperature", 20}};
           });
  return tools;
}

TEST_F(BedrockRequestMapperTest, MapsToolsAndToolChoice) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "Weather in Paris?";
  options.tools = make_weather_tools();

  auto body = mapper_.map_to_converse_body(options);

  ASSERT_TRUE(body.contains("toolConfig"));
  const auto& tools = body["toolConfig"]["tools"];
  ASSERT_EQ(tools.size(), 1);
  const auto& spec = tools[0]["toolSpec"];
  EXPECT_EQ(spec["name"], "get_weather");
  EXPECT_EQ(spec["description"], "Get the weather for a city");
  EXPECT_EQ(spec["inputSchema"]["json"]["required"], Json::array({"city"}));
  EXPECT_EQ(body["toolConfig"]["toolChoice"], (Json{{"auto", Json::object()}}));

  options.tool_choice = ToolChoice::required();
  body = mapper_.map_to_converse_body(options);
  EXPECT_EQ(body["toolConfig"]["toolChoice"], (Json{{"any", Json::object()}}));

  options.tool_choice = ToolChoice::specific("get_weather");
  body = mapper_.map_to_converse_body(options);
  EXPECT_EQ(body["toolConfig"]["toolChoice"],
            (Json{{"tool", {{"name", "get_weather"}}}}));

  options.tool_choice = ToolChoice::none();
  body = mapper_.map_to_converse_body(options);
  EXPECT_FALSE(body.contains("toolConfig"));
}

TEST_F(BedrockRequestMapperTest, MapsToolCallsAndResults) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.tools = make_weather_tools();
  options.messages = {
      Message::user("Weather in Paris?"),
      Message::assistant_with_tools(
          "Let me check.",
          {ToolCallContentPart("call_1", "get_weather", {{"city", "Paris"}})}),
      Message::tool_results({ToolResultContentPart(
          "call_1", JsonValue{{"temperature", 20}}, false)}),
  };

  auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 3);

  const auto& assistant = messages[1];
  EXPECT_EQ(assistant["role"], "assistant");
  ASSERT_EQ(assistant["content"].size(), 2);
  EXPECT_EQ(assistant["content"][0], text_block("Let me check."));
  const Json expected_tool_use = {{"toolUseId", "call_1"},
                                  {"name", "get_weather"},
                                  {"input", {{"city", "Paris"}}}};
  EXPECT_EQ(assistant["content"][1]["toolUse"], expected_tool_use);

  // The results of the tools are sent in a turn of the user
  const auto& results = messages[2];
  EXPECT_EQ(results["role"], "user");
  ASSERT_EQ(results["content"].size(), 1);
  const Json expected_tool_result = {
      {"toolUseId", "call_1"},
      {"content", Json::array({Json{{"json", {{"temperature", 20}}}}})},
      {"status", "success"}};
  EXPECT_EQ(results["content"][0]["toolResult"], expected_tool_result);

  // With tool calls in the conversation the tools are sent even for "none"
  options.tool_choice = ToolChoice::none();
  body = mapper_.map_to_converse_body(options);
  EXPECT_TRUE(body.contains("toolConfig"));
  EXPECT_FALSE(body["toolConfig"].contains("toolChoice"));
}

// A block of reasoning of a turn goes back as it came and in its place; the
// part of another provider is not sent
TEST_F(BedrockRequestMapperTest, ReplaysReasoningBlocks) {
  const Json reasoning = {
      {"reasoningContent",
       {{"reasoningText", {{"text", ""}, {"signature", "c2lnbmF0dXJl"}}}}}};

  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.tools = make_weather_tools();
  options.messages = {
      Message::user("Weather in Paris?"),
      Message(
          kMessageRoleAssistant,
          {ProviderContentPart{kBedrockProviderName, reasoning},
           ProviderContentPart{"openai-responses", Json{{"type", "reasoning"}}},
           TextContentPart{"Let me check."},
           ToolCallContentPart("call_1", "get_weather", {{"city", "Paris"}})}),
      Message::tool_results({ToolResultContentPart(
          "call_1", JsonValue{{"temperature", 20}}, false)}),
  };

  const auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 3);
  const auto& assistant = messages[1];
  EXPECT_EQ(assistant["role"], "assistant");
  ASSERT_EQ(assistant["content"].size(), 3);
  EXPECT_EQ(assistant["content"][0], reasoning);
  EXPECT_EQ(assistant["content"][1], text_block("Let me check."));
  EXPECT_EQ(assistant["content"][2]["toolUse"]["toolUseId"], "call_1");
  EXPECT_EQ(messages[2]["role"], "user");
}

// Bedrock takes only a JSON object as the `json` of a tool result: anything
// else is sent as text
TEST_F(BedrockRequestMapperTest, MapsToolResultsThatAreNotObjects) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.tools = make_weather_tools();
  options.messages = {
      Message::user("Weather in Paris?"),
      Message::assistant_with_tools(
          "",
          {ToolCallContentPart("call_1", "get_weather", {{"city", "Paris"}}),
           ToolCallContentPart("call_2", "get_weather", JsonValue())}),
      Message::tool_results(
          {ToolResultContentPart("call_1", JsonValue("sunny"), false),
           ToolResultContentPart("call_2", JsonValue::array({1, 2}), true)}),
  };

  const auto body = mapper_.map_to_converse_body(options);

  const auto& messages = body["messages"];
  ASSERT_EQ(messages.size(), 3);

  // A tool call without arguments has an empty object as its input
  EXPECT_EQ(messages[1]["content"][1]["toolUse"]["input"], Json::object());

  const auto& results = messages[2]["content"];
  ASSERT_EQ(results.size(), 2);
  EXPECT_EQ(results[0]["toolResult"]["content"],
            Json::array({text_block("sunny")}));
  EXPECT_EQ(results[0]["toolResult"]["status"], "success");
  EXPECT_EQ(results[1]["toolResult"]["content"],
            Json::array({text_block("[1,2]")}));
  EXPECT_EQ(results[1]["toolResult"]["status"], "error");
}

// The body is sent as is: text that is not valid UTF-8 must not make the
// serialization throw
TEST_F(BedrockRequestMapperTest, SerializesInvalidUtf8) {
  GenerateOptions options;
  options.model = models::kClaudeSonnet;
  options.prompt = "caf\xE9";

  const auto serialized =
      BedrockRequestMapper::serialize(mapper_.map_to_converse_body(options));

  const auto parsed = Json::parse(serialized, nullptr, false);
  ASSERT_TRUE(parsed.is_object());
  EXPECT_EQ(parsed["messages"][0]["content"][0]["text"], "caf\xEF\xBF\xBD");
}

}  // namespace
}  // namespace bedrock
}  // namespace ai

#else  // AI_SDK_HAS_BEDROCK

// Placeholder test when Bedrock is not enabled
TEST(BedrockRequestMapperTest, BedrockNotEnabled) {
  GTEST_SKIP() << "Bedrock provider not enabled. Set AI_SDK_ENABLE_BEDROCK=ON";
}

#endif  // AI_SDK_HAS_BEDROCK
