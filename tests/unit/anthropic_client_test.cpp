#include <gmock/gmock.h>
#include <gtest/gtest.h>

// Include the Anthropic client headers
#include "ai/anthropic.h"
#include "ai/errors.h"
#include "ai/types/generate_options.h"
#include "ai/types/stream_options.h"

// Include the real Anthropic client implementation for testing
#include "providers/anthropic/anthropic_client.h"
#include "providers/anthropic/anthropic_request_builder.h"
#include "providers/anthropic/anthropic_response_parser.h"

// Test utilities
#include "../utils/test_fixtures.h"

namespace ai {
namespace test {

TEST(AnthropicThinkingReplayTest, PreservesOrderedThinkingAndToolCalls) {
  const nlohmann::json content = nlohmann::json::array(
      {{{"type", "thinking"}, {"thinking", ""}, {"signature", "sig"}},
       {{"type", "text"}, {"text", "Checking"}, {"citations", nullptr}},
       {{"type", "text"}, {"text", ""}},
       {{"type", "redacted_thinking"}, {"data", "opaque"}},
       {{"type", "tool_use"},
        {"id", "call1"},
        {"name", "lookup"},
        {"input", {{"query", "x"}}},
        {"caller", {{"type", "direct"}}}}});
  anthropic::AnthropicResponseParser parser;
  const auto result = parser.parse_success_completion_response(
      {{"content", content}, {"stop_reason", "tool_use"}});
  ASSERT_EQ(result.response_messages.size(), 1u);
  ASSERT_EQ(result.tool_calls.size(), 1u);
  EXPECT_EQ(result.text, "Checking");
  GenerateOptions options;
  options.model = "claude";
  options.messages = {
      Message::user("Question"), result.response_messages[0],
      Message::tool_results({ToolResultContentPart{"call1", "result"}})};
  anthropic::AnthropicRequestBuilder builder;
  const auto request = builder.build_request_json(options);
  ASSERT_EQ(request["messages"].size(), 3u);
  EXPECT_EQ(request["messages"][1]["content"], content);
}

TEST(AnthropicThinkingReplayTest, ReplaysToolOnlyTurnAndIgnoresOtherProviders) {
  const nlohmann::json content = nlohmann::json::array(
      {{{"type", "thinking"}, {"thinking", ""}, {"signature", "sig"}},
       {{"type", "tool_use"},
        {"id", "call1"},
        {"name", "lookup"},
        {"input", nlohmann::json::object()}}});
  anthropic::AnthropicResponseParser parser;
  auto result = parser.parse_success_completion_response(
      {{"content", content}, {"stop_reason", "tool_use"}});
  ASSERT_EQ(result.response_messages.size(), 1u);
  result.response_messages[0].content.emplace_back(
      ProviderContentPart{"google", {{"type", "thinking"}}});
  result.response_messages[0].content.emplace_back(
      ProviderContentPart{"anthropic", {{"type", nullptr}}});
  GenerateOptions options;
  options.model = "claude";
  options.messages = {result.response_messages[0]};
  anthropic::AnthropicRequestBuilder builder;
  EXPECT_EQ(builder.build_request_json(options)["messages"][0]["content"],
            content);
}

TEST(AnthropicThinkingReplayTest, MalformedRawPairFallsBackToText) {
  GenerateOptions options;
  options.model = "claude";
  options.messages.emplace_back(
      kMessageRoleAssistant,
      MessageContent{ProviderContentPart{
                         "anthropic",
                         {{"type", "raw_paired_block"},
                          {"block", {{"type", "text"}, {"text", nullptr}}}}},
                     TextContentPart{"ok"}});
  anthropic::AnthropicRequestBuilder builder;
  EXPECT_EQ(builder.build_request_json(options)["messages"][0]["content"],
            nlohmann::json::array({{{"type", "text"}, {"text", "ok"}}}));
}

TEST(AnthropicThinkingReplayTest, OrdinaryMessagesKeepLegacySerialization) {
  GenerateOptions options;
  options.model = "claude";
  options.messages.emplace_back(
      kMessageRoleAssistant,
      MessageContent{
          TextContentPart{"one"},
          ToolCallContentPart{"id", "tool", nlohmann::json::object()},
          TextContentPart{"two"}});
  anthropic::AnthropicRequestBuilder builder;
  EXPECT_EQ(builder.build_request_json(options)["messages"][0]["content"],
            nlohmann::json::array({{{"type", "text"}, {"text", "onetwo"}},
                                   {{"type", "tool_use"},
                                    {"id", "id"},
                                    {"name", "tool"},
                                    {"input", nlohmann::json::object()}}}));
}

class AnthropicClientTest : public AnthropicTestFixture {
 protected:
  void SetUp() override {
    AnthropicTestFixture::SetUp();
    client_ = std::make_unique<ai::anthropic::AnthropicClient>(
        kTestAnthropicApiKey, kTestAnthropicBaseUrl);
  }

  void TearDown() override {
    client_.reset();
    AnthropicTestFixture::TearDown();
  }

  std::unique_ptr<ai::anthropic::AnthropicClient> client_;
};

// Constructor and Configuration Tests
TEST_F(AnthropicClientTest, ConstructorWithValidApiKey) {
  ai::anthropic::AnthropicClient client("sk-ant-validkey123",
                                        "https://api.anthropic.com");

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "anthropic");
  EXPECT_THAT(client.config_info(), testing::HasSubstr("Anthropic API"));

  // Test public interface access only
  EXPECT_EQ(client.get_api_key(), "sk-ant-validkey123");
  EXPECT_EQ(client.get_base_url(), "https://api.anthropic.com");
  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "api.anthropic.com");
  // EXPECT_TRUE(client.get_use_ssl());
}

TEST_F(AnthropicClientTest, ConstructorWithEmptyApiKey) {
  ai::anthropic::AnthropicClient client("", "https://api.anthropic.com");

  // Real implementation should be invalid with empty API key
  EXPECT_FALSE(client.is_valid());
}

TEST_F(AnthropicClientTest, ConstructorWithCustomBaseUrl) {
  ai::anthropic::AnthropicClient client("sk-ant-test",
                                        "https://custom-anthropic.example.com");

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "anthropic");
  EXPECT_THAT(client.config_info(),
              testing::HasSubstr("custom-anthropic.example.com"));

  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "custom-anthropic.example.com");
  // EXPECT_TRUE(client.get_use_ssl());
}

TEST_F(AnthropicClientTest, ConstructorWithHttpUrl) {
  ai::anthropic::AnthropicClient client("sk-ant-test", "http://localhost:8080");

  EXPECT_TRUE(client.is_valid());
  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "localhost:8080");
  // EXPECT_FALSE(client.get_use_ssl());
}

TEST_F(AnthropicClientTest, ConstructorWithCustomRetryConfig) {
  retry::RetryConfig retry_config;
  retry_config.max_retries = 5;

  ai::anthropic::AnthropicClient client(
      "sk-ant-test", "https://api.anthropic.com", retry_config);

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.get_base_url(), "https://api.anthropic.com");
}

// Authentication Scheme Tests
TEST_F(AnthropicClientTest, ApiKeyIsSentInXApiKeyHeader) {
  ai::anthropic::AnthropicClient client("sk-ant-test",
                                        "https://api.anthropic.com");

  EXPECT_EQ(client.get_auth_header_name(), "x-api-key");
  EXPECT_EQ(client.get_auth_header_prefix(), "");

  ai::anthropic::AnthropicClient explicit_client(
      "sk-ant-test", "https://api.anthropic.com",
      ai::anthropic::AuthScheme::kApiKey);

  EXPECT_EQ(explicit_client.get_auth_header_name(), "x-api-key");
  EXPECT_EQ(explicit_client.get_auth_header_prefix(), "");
}

TEST_F(AnthropicClientTest, AuthTokenIsSentAsBearer) {
  ai::anthropic::AnthropicClient client(
      "token-123", "https://api.anthropic.com",
      ai::anthropic::AuthScheme::kBearerToken);

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.get_api_key(), "token-123");
  EXPECT_EQ(client.get_base_url(), "https://api.anthropic.com");
  EXPECT_EQ(client.get_auth_header_name(), "Authorization");
  EXPECT_EQ(client.get_auth_header_prefix(), "Bearer ");
}

TEST_F(AnthropicClientTest, BearerTokenHeadersKeepTheApiVersion) {
  // The headers of a request are built from the configuration of the client:
  // with a bearer token there is an `Authorization` header and no `x-api-key`.
  providers::ProviderConfig config;
  config.api_key = "token-123";
  config.auth_header_name = "Authorization";
  config.auth_header_prefix = "Bearer ";
  config.extra_headers = {{"anthropic-version", "2023-06-01"}};

  ai::anthropic::AnthropicRequestBuilder builder;
  auto headers = builder.build_headers(config);

  ASSERT_EQ(headers.count("Authorization"), 1U);
  EXPECT_EQ(headers.find("Authorization")->second, "Bearer token-123");
  EXPECT_EQ(headers.count("x-api-key"), 0U);
  ASSERT_EQ(headers.count("anthropic-version"), 1U);
  EXPECT_EQ(headers.find("anthropic-version")->second, "2023-06-01");
}

TEST_F(AnthropicClientTest, CreateClientWithAuthToken) {
  auto client = ai::anthropic::create_client_with_auth_token(
      "token-123", "http://localhost:8080");

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "anthropic");

  auto default_url_client =
      ai::anthropic::create_client_with_auth_token("token-123");
  EXPECT_THAT(default_url_client.config_info(),
              testing::HasSubstr("https://api.anthropic.com"));

  // No fallback to an environment variable: an empty token is an error.
  EXPECT_THROW(ai::anthropic::create_client_with_auth_token(""),
               ai::ConfigurationError);
}

// Model Support Tests
TEST_F(AnthropicClientTest, SupportedModelsContainsExpectedModels) {
  auto models = client_->supported_models();

  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeFable52));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeOpus55));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeSonnet55));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeHaiku55));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeFable51));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeFable5));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeOpus5));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeOpus48));
  EXPECT_THAT(models, testing::Contains(anthropic::models::kClaudeSonnet5));
  EXPECT_THAT(models, testing::Contains("claude-haiku-4-5-20251001"));
  EXPECT_THAT(models, testing::Contains("claude-sonnet-4-5-20250929"));
  EXPECT_FALSE(models.empty());
}

TEST_F(AnthropicClientTest, SupportsValidModel) {
  EXPECT_TRUE(client_->supports_model(anthropic::models::kDefaultModel));
  EXPECT_TRUE(client_->supports_model(anthropic::models::kClaudeFable5));
  EXPECT_TRUE(client_->supports_model(anthropic::models::kClaudeOpus5));
  EXPECT_TRUE(client_->supports_model(anthropic::models::kClaudeOpus48));
  EXPECT_TRUE(client_->supports_model(anthropic::models::kClaudeSonnet5));
  EXPECT_TRUE(client_->supports_model("claude-haiku-4-5-20251001"));
}

TEST_F(AnthropicClientTest, DoesNotSupportEmptyModelName) {
  EXPECT_FALSE(client_->supports_model(""));
}

// Text Generation Tests - Testing error handling without network calls
TEST_F(AnthropicClientTest, GenerateTextWithInvalidApiKey) {
  ai::anthropic::AnthropicClient client("invalid-key",
                                        "https://api.anthropic.com");
  auto options = createBasicAnthropicOptions();

  // This will attempt a real call and should fail gracefully
  auto result = client.generate_text(options);

  // We expect this to fail since we're using an invalid API key
  EXPECT_FALSE(result.is_success());
  EXPECT_FALSE(result.error_message().empty());
}

TEST_F(AnthropicClientTest, GenerateTextWithBadUrl) {
  ai::anthropic::AnthropicClient client(
      "sk-ant-test", "http://invalid-url-that-does-not-exist.example");
  auto options = createBasicAnthropicOptions();

  // This should fail due to network connectivity
  auto result = client.generate_text(options);

  EXPECT_FALSE(result.is_success());
  EXPECT_FALSE(result.error_message().empty());
}

// Configuration Tests
TEST_F(AnthropicClientTest, ConfigurationInfoContainsExpectedData) {
  auto config = client_->config_info();

  EXPECT_FALSE(config.empty());
  EXPECT_THAT(config, testing::HasSubstr("Anthropic"));
  EXPECT_THAT(config, testing::HasSubstr(kTestAnthropicBaseUrl));
}

TEST_F(AnthropicClientTest, ProviderNameIsConsistent) {
  EXPECT_EQ(client_->provider_name(), "anthropic");
}

// Test option validation without network calls
TEST_F(AnthropicClientTest, ValidateOptionsValidation) {
  // Test with empty model
  GenerateOptions invalid_options("", "test prompt");
  EXPECT_FALSE(invalid_options.is_valid());

  // Test with valid Anthropic options
  auto valid_options = createBasicAnthropicOptions();
  EXPECT_TRUE(valid_options.is_valid());
}

TEST_F(AnthropicClientTest, RecentModelsOmitUnsupportedSamplingParameters) {
  anthropic::AnthropicRequestBuilder builder;
  for (const auto* model :
       {anthropic::models::kClaudeFable52, anthropic::models::kClaudeFable51,
        anthropic::models::kClaudeOpus55, anthropic::models::kClaudeSonnet55,
        anthropic::models::kClaudeHaiku55, anthropic::models::kClaudeOpus48,
        anthropic::models::kClaudeOpus47, anthropic::models::kClaudeFable5,
        anthropic::models::kClaudeSonnet5}) {
    GenerateOptions options(model, "Hello");
    options.temperature = 0.7;
    options.top_p = 0.8;

    const auto request = builder.build_request_json(options);

    EXPECT_FALSE(request.contains("temperature")) << model;
    EXPECT_FALSE(request.contains("top_p")) << model;
  }
}

// Stream Tests (Basic validation)
TEST_F(AnthropicClientTest, StreamTextBasicValidation) {
  auto options =
      StreamOptions(GenerateOptions(kTestAnthropicModel, kTestPrompt));

  // For now, just verify the call doesn't crash
  // In a real test environment, this would fail due to network, but should
  // handle gracefully
  auto result = client_->stream_text(options);

  // The stream result should be created even if the underlying request fails
  EXPECT_TRUE(true);  // Just verify no crash occurred
}

// Internal Method Tests - These test the private implementation
// NOTE: These tests have been commented out because the internal methods
// they test (build_request_json, message_role_to_string, parse_stop_reason)
// are not exposed in the actual implementation. The integration tests in
// tests/integration/ provide better coverage by testing the public interface.

/*
TEST_F(AnthropicClientTest, TestInternalJsonBuilding) {
  auto options = createBasicAnthropicOptions();

  // Test the internal JSON building method (exposed via AI_SDK_TESTING)
  auto json = client_->build_request_json(options);

  EXPECT_EQ(json["model"], kTestAnthropicModel);
  EXPECT_TRUE(json.contains("messages"));
  EXPECT_TRUE(json["messages"].is_array());
  EXPECT_FALSE(json["messages"].empty());
  EXPECT_TRUE(json.contains("max_tokens"));
}

TEST_F(AnthropicClientTest, TestMessageRoleConversion) {
  // Test the internal message role conversion method
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleSystem), "system");
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleUser), "user");
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleAssistant),
            "assistant");
}

TEST_F(AnthropicClientTest, TestStopReasonParsing) {
  // Test the internal stop reason parsing method (Anthropic uses different
  // names)
  EXPECT_EQ(client_->parse_stop_reason("end_turn"), kFinishReasonStop);
  EXPECT_EQ(client_->parse_stop_reason("max_tokens"), kFinishReasonLength);
  EXPECT_EQ(client_->parse_stop_reason("stop_sequence"), kFinishReasonStop);
  EXPECT_EQ(client_->parse_stop_reason("tool_use"), kFinishReasonToolCalls);
  EXPECT_EQ(client_->parse_stop_reason("refusal"),
            kFinishReasonContentFilter);
  EXPECT_EQ(client_->parse_stop_reason("unknown"),
            kFinishReasonStop);  // Anthropic defaults unknown to stop
}
*/

}  // namespace test
}  // namespace ai
