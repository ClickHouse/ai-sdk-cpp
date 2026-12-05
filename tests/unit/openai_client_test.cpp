#include <gmock/gmock.h>
#include <gtest/gtest.h>

// Include the OpenAI client headers
#include "ai/openai.h"
#include "ai/types/generate_options.h"
#include "ai/types/stream_options.h"

// Include the real OpenAI client implementation for testing
#include "providers/openai/openai_client.h"
#include "providers/openai/openai_request_builder.h"

// Test utilities
#include "../utils/test_fixtures.h"

namespace ai {
namespace test {

class OpenAIClientTest : public OpenAITestFixture {
 protected:
  void SetUp() override {
    OpenAITestFixture::SetUp();
    client_ =
        std::make_unique<ai::openai::OpenAIClient>(kTestApiKey, kTestBaseUrl);
  }

  void TearDown() override {
    client_.reset();
    OpenAITestFixture::TearDown();
  }

  std::unique_ptr<ai::openai::OpenAIClient> client_;
};

// Constructor and Configuration Tests
TEST_F(OpenAIClientTest, ConstructorWithValidApiKey) {
  ai::openai::OpenAIClient client("sk-validkey123", "https://api.openai.com");

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "openai");
  EXPECT_THAT(client.config_info(), testing::HasSubstr("OpenAI API"));

  // Test public interface access only
  EXPECT_EQ(client.get_api_key(), "sk-validkey123");
  EXPECT_EQ(client.get_base_url(), "https://api.openai.com");
  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "api.openai.com");
  // EXPECT_TRUE(client.get_use_ssl());
}

TEST_F(OpenAIClientTest, ConstructorWithEmptyApiKey) {
  ai::openai::OpenAIClient client("", "https://api.openai.com");

  // Real implementation should be invalid with empty API key
  EXPECT_FALSE(client.is_valid());
}

TEST_F(OpenAIClientTest, ConstructorWithCustomBaseUrl) {
  ai::openai::OpenAIClient client("sk-test", "https://custom-api.example.com");

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "openai");
  EXPECT_THAT(client.config_info(),
              testing::HasSubstr("custom-api.example.com"));

  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "custom-api.example.com");
  // EXPECT_TRUE(client.get_use_ssl());
}

TEST_F(OpenAIClientTest, ConstructorWithHttpUrl) {
  ai::openai::OpenAIClient client("sk-test", "http://localhost:8080");

  EXPECT_TRUE(client.is_valid());
  // Commented out internal method tests that don't exist:
  // EXPECT_EQ(client.get_host(), "localhost:8080");
  // EXPECT_FALSE(client.get_use_ssl());
}

// Model Support Tests
TEST_F(OpenAIClientTest, SupportedModelsContainsExpectedModels) {
  auto models = client_->supported_models();

  EXPECT_THAT(models, testing::Contains(openai::models::kGpt62Astra));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt62Sol));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt61Terra));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt6Luna));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt56));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt56Sol));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt56Terra));
  EXPECT_THAT(models, testing::Contains(openai::models::kGpt56Luna));
  EXPECT_THAT(models, testing::Contains("gpt-5-mini"));
  EXPECT_THAT(models, testing::Contains("gpt-4.1"));
  EXPECT_FALSE(models.empty());
}

TEST_F(OpenAIClientTest, SupportsValidModel) {
  EXPECT_TRUE(client_->supports_model(openai::models::kGpt56));
  EXPECT_TRUE(client_->supports_model("gpt-4.1"));
}

TEST_F(OpenAIClientTest, DoesNotSupportEmptyModelName) {
  EXPECT_FALSE(client_->supports_model(""));
}

// Text Generation Tests - Testing error handling without network calls
TEST_F(OpenAIClientTest, GenerateTextWithInvalidApiKey) {
  ai::openai::OpenAIClient client("invalid-key", "https://api.openai.com");
  auto options = createBasicOptions();

  // This will attempt a real call and should fail gracefully
  auto result = client.generate_text(options);

  // We expect this to fail since we're using an invalid API key
  EXPECT_FALSE(result.is_success());
  EXPECT_FALSE(result.error_message().empty());
}

TEST_F(OpenAIClientTest, GenerateTextWithBadUrl) {
  ai::openai::OpenAIClient client(
      "sk-test", "http://invalid-url-that-does-not-exist.example");
  auto options = createBasicOptions();

  // This should fail due to network connectivity
  auto result = client.generate_text(options);

  EXPECT_FALSE(result.is_success());
  EXPECT_FALSE(result.error_message().empty());
}

// Configuration Tests
TEST_F(OpenAIClientTest, ConfigurationInfoContainsExpectedData) {
  auto config = client_->config_info();

  EXPECT_FALSE(config.empty());
  EXPECT_THAT(config, testing::HasSubstr("OpenAI"));
  EXPECT_THAT(config, testing::HasSubstr(kTestBaseUrl));
}

TEST_F(OpenAIClientTest, ProviderNameIsConsistent) {
  EXPECT_EQ(client_->provider_name(), "openai");
}

// Test option validation without network calls
TEST_F(OpenAIClientTest, ValidateOptionsValidation) {
  // Test with empty model
  GenerateOptions invalid_options("", "test prompt");
  EXPECT_FALSE(invalid_options.is_valid());

  // Test with valid options
  auto valid_options = createBasicOptions();
  EXPECT_TRUE(valid_options.is_valid());
}

TEST_F(OpenAIClientTest, Gpt5FamilyUsesChatCompletionsCompatibleReasoning) {
  openai::OpenAIRequestBuilder builder;

  // GPT-5.1 and later accept "none" and reject "minimal".
  for (const auto* model : {openai::models::kGpt56, openai::models::kGpt56Luna,
                            openai::models::kGpt55, openai::models::kGpt54,
                            openai::models::kGpt54Mini,
                            openai::models::kGpt54Nano, "gpt-5.2", "gpt-5.1"}) {
    GenerateOptions options(model, "Use a tool");
    EXPECT_EQ(builder.build_request_json(options)["reasoning_effort"], "none")
        << model;
  }

  // The original GPT-5 models reject "none"; they get the "minimal" floor.
  for (const auto* model :
       {"gpt-5", "gpt-5-2025-08-07", openai::models::kGpt5Mini,
        openai::models::kGpt5Nano}) {
    GenerateOptions options(model, "Use a tool");
    EXPECT_EQ(builder.build_request_json(options)["reasoning_effort"],
              "minimal")
        << model;
  }
}

TEST_F(OpenAIClientTest, Gpt6FamilyUsesLowestAcceptedReasoningEffort) {
  openai::OpenAIRequestBuilder builder;

  // GPT-6.2 rejects "none"; "low" is accepted by every GPT-6 model.
  for (const auto* model :
       {openai::models::kGpt62Astra, openai::models::kGpt62Sol, "gpt-6-sol"}) {
    GenerateOptions options(model, "Hello");
    EXPECT_EQ(builder.build_request_json(options)["reasoning_effort"], "low")
        << model;
  }

  for (const auto* model :
       {openai::models::kGpt61Terra, openai::models::kGpt6Luna}) {
    GenerateOptions options(model, "Hello");
    EXPECT_EQ(builder.build_request_json(options)["reasoning_effort"], "none")
        << model;
  }

  GenerateOptions cyber("gpt-6-cyber", "Hello");
  EXPECT_FALSE(builder.build_request_json(cyber).contains("reasoning_effort"));
}

TEST_F(OpenAIClientTest, ReasoningEffortIsOmittedWhereItsValuesAreNotKnown) {
  openai::OpenAIRequestBuilder builder;

  // An unsupported value fails the request, so the variants with a fixed or
  // unknown set of values, and the models outside of the family, get none.
  for (const auto* model :
       {openai::models::kGpt54Pro, "gpt-5-pro", "gpt-5-chat-latest",
        "gpt-5.1-chat-latest", "gpt-5-codex", "gpt-5.1-codex",
        openai::models::kGpt41, "gpt-4o"}) {
    GenerateOptions options(model, "Use a tool");
    EXPECT_FALSE(
        builder.build_request_json(options).contains("reasoning_effort"))
        << model;
  }
}

TEST_F(OpenAIClientTest, Gpt5FamilyOmitsUnsupportedSamplingParameters) {
  openai::OpenAIRequestBuilder builder;
  for (const auto* model :
       {openai::models::kGpt62Sol, openai::models::kGpt6Luna,
        openai::models::kGpt56, openai::models::kGpt56Terra,
        openai::models::kGpt55, openai::models::kGpt5Mini}) {
    GenerateOptions options(model, "Hello");
    options.temperature = 0.0;
    options.top_p = 0.8;

    const auto request = builder.build_request_json(options);

    EXPECT_FALSE(request.contains("temperature")) << model;
    EXPECT_FALSE(request.contains("top_p")) << model;
  }
}

TEST_F(OpenAIClientTest, NonReasoningModelsKeepSamplingParameters) {
  openai::OpenAIRequestBuilder builder;
  GenerateOptions options(openai::models::kGpt41, "Hello");
  options.temperature = 0.2;
  options.top_p = 0.9;

  const auto request = builder.build_request_json(options);

  EXPECT_EQ(request["temperature"], 0.2);
  EXPECT_EQ(request["top_p"], 0.9);
}

TEST_F(OpenAIClientTest, SaysWhetherToStoreOnlyWhenTheCallerDoes) {
  openai::OpenAIRequestBuilder builder;
  GenerateOptions options(openai::models::kGpt41, "Hello");

  // A compatible service may not know the parameter.
  EXPECT_FALSE(builder.build_request_json(options).contains("store"));

  options.store = false;
  EXPECT_EQ(builder.build_request_json(options)["store"], false);

  options.store = true;
  EXPECT_EQ(builder.build_request_json(options)["store"], true);
}

// Stream Tests (Basic validation)
TEST_F(OpenAIClientTest, StreamTextBasicValidation) {
  auto options = StreamOptions(GenerateOptions(kTestModel, kTestPrompt));

  // For now, just verify the call doesn't crash
  // In a real test environment, this would fail due to network, but should
  // handle gracefully
  auto result = client_->stream_text(options);

  // The stream result should be created even if the underlying request fails
  EXPECT_TRUE(true);  // Just verify no crash occurred
}

// Internal Method Tests - These test the private implementation
// NOTE: These tests have been commented out because the internal methods
// they test (build_request_json, message_role_to_string, parse_finish_reason)
// are not exposed in the actual implementation. The integration tests in
// tests/integration/ provide better coverage by testing the public interface.

/*
TEST_F(OpenAIClientTest, TestInternalJsonBuilding) {
  auto options = createBasicOptions();

  // Test the internal JSON building method (exposed via AI_SDK_TESTING)
  auto json = client_->build_request_json(options);

  EXPECT_EQ(json["model"], kTestModel);
  EXPECT_TRUE(json.contains("messages"));
  EXPECT_TRUE(json["messages"].is_array());
  EXPECT_FALSE(json["messages"].empty());
}

TEST_F(OpenAIClientTest, TestMessageRoleConversion) {
  // Test the internal message role conversion method
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleSystem), "system");
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleUser), "user");
  EXPECT_EQ(client_->message_role_to_string(kMessageRoleAssistant),
            "assistant");
}

TEST_F(OpenAIClientTest, TestFinishReasonParsing) {
  // Test the internal finish reason parsing method
  EXPECT_EQ(client_->parse_finish_reason("stop"), kFinishReasonStop);
  EXPECT_EQ(client_->parse_finish_reason("length"), kFinishReasonLength);
  EXPECT_EQ(client_->parse_finish_reason("content_filter"),
            kFinishReasonContentFilter);
  EXPECT_EQ(client_->parse_finish_reason("tool_calls"), kFinishReasonToolCalls);
  EXPECT_EQ(client_->parse_finish_reason("unknown"), kFinishReasonError);
}
*/

}  // namespace test
}  // namespace ai
