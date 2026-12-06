// Bedrock client unit tests over fakes of the services of Bedrock: what the
// client asks them, and what it makes of their answers. No AWS SDK, no
// credentials and no network are involved.

#include <gtest/gtest.h>

#ifdef AI_SDK_HAS_BEDROCK

#include "../utils/fake_bedrock_transport.h"
#include "ai/bedrock.h"
#include "ai/errors.h"
#include "ai/types/tool.h"
#include "providers/bedrock/bedrock_client.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace bedrock {
namespace {

using test::FakeBedrockServices;
using test::FakeBedrockTransport;
using test::HeldBedrockTransport;

using Json = nlohmann::json;
using Query = std::vector<std::pair<std::string, std::string>>;

const char* const kTextAnswer = R"({
  "output": {"message": {"role": "assistant",
                         "content": [{"text": "SELECT 1"}]}},
  "stopReason": "end_turn",
  "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15}
})";

class BedrockConverseTest : public ::testing::Test {
 protected:
  FakeBedrockServices services_;
  BedrockConfig config_;
};

TEST_F(BedrockConverseTest, SendsConverseRequest) {
  services_.runtime->responses = {FakeBedrockTransport::ok(kTextAnswer)};
  BedrockClient client(config_, services_.transports());

  GenerateOptions options(models::kNovaLite, "Count the rows");
  options.system = "Answer with a query.";
  options.max_tokens = 100;
  const auto result = client.generate_text(options);

  ASSERT_TRUE(result.is_success()) << result.error_message();
  EXPECT_EQ(result.text, "SELECT 1");
  EXPECT_EQ(result.finish_reason, kFinishReasonStop);
  EXPECT_EQ(result.usage.total_tokens, 15);

  const auto requests = services_.runtime->requests();
  ASSERT_EQ(requests.size(), 1);
  EXPECT_EQ(requests[0].operation, "Converse");
  EXPECT_EQ(requests[0].method, TransportRequest::Method::kPost);
  EXPECT_EQ(requests[0].path,
            (std::vector<std::string>{"model", models::kNovaLite, "converse"}));
  EXPECT_TRUE(requests[0].query.empty());

  const Json expected_body = {
      {"system", Json::array({Json{{"text", "Answer with a query."}}})},
      {"messages",
       Json::array(
           {{{"role", "user"},
             {"content", Json::array({Json{{"text", "Count the rows"}}})}}})},
      {"inferenceConfig", {{"maxTokens", 100}}}};
  EXPECT_EQ(Json::parse(requests[0].body), expected_body);

  // The model lists are not asked for a request of the model
  EXPECT_TRUE(services_.control_plane->requests().empty());
}

// An inference profile is addressed by its ARN, which has slashes and
// colons: it stays one segment of the path, for the transport to escape
TEST_F(BedrockConverseTest, ModelIdIsOneSegmentOfThePath) {
  services_.runtime->responses = {FakeBedrockTransport::ok(kTextAnswer)};
  BedrockClient client(config_, services_.transports());

  const std::string profile_arn =
      "arn:aws:bedrock:us-east-1:123456789012:inference-profile/"
      "us.anthropic.claude-sonnet-5-5";
  const auto result = client.generate_text(GenerateOptions(profile_arn, "Hi"));

  ASSERT_TRUE(result.is_success()) << result.error_message();
  const auto requests = services_.runtime->requests();
  ASSERT_EQ(requests.size(), 1);
  EXPECT_EQ(requests[0].path,
            (std::vector<std::string>{"model", profile_arn, "converse"}));
}

TEST_F(BedrockConverseTest, ReportsTheErrorOfTheService) {
  services_.runtime->responses = {FakeBedrockTransport::error(
      "ThrottlingException", "Too many requests", /*retryable=*/true, 429)};
  BedrockClient client(config_, services_.transports());

  const auto result =
      client.generate_text(GenerateOptions(models::kNovaLite, "Hi"));

  EXPECT_FALSE(result.is_success());
  EXPECT_EQ(result.error_message(), "ThrottlingException: Too many requests");
  EXPECT_EQ(result.finish_reason, kFinishReasonError);
  EXPECT_EQ(result.is_retryable, true);
}

// An answer that is not the JSON of Converse (a proxy in between, say) is
// an error of the request, and not an exception
TEST_F(BedrockConverseTest, UnexpectedAnswerIsAnError) {
  services_.runtime->responses = {
      FakeBedrockTransport::ok("<html>It works!</html>")};
  BedrockClient client(config_, services_.transports());

  const auto result =
      client.generate_text(GenerateOptions(models::kNovaLite, "Hi"));

  EXPECT_FALSE(result.is_success());
  EXPECT_NE(result.error_message().find("not a JSON object"),
            std::string::npos);
}

// What the validator refuses is not sent
TEST_F(BedrockConverseTest, DoesNotSendInvalidInput) {
  config_.security.max_prompt_length = 10;
  BedrockClient client(config_, services_.transports());

  auto result = client.generate_text(
      GenerateOptions(models::kNovaLite, "A prompt that is too long"));
  EXPECT_FALSE(result.is_success());
  EXPECT_NE(result.error_message().find("Prompt exceeds maximum length"),
            std::string::npos);

  result = client.generate_text(GenerateOptions("a model", "Hi"));
  EXPECT_FALSE(result.is_success());
  EXPECT_NE(result.error_message().find("Invalid model ID format"),
            std::string::npos);

  auto stream =
      client.stream_text(StreamOptions(GenerateOptions("a model", "Hi")));
  bool saw_error = false;
  for (const auto& event : stream) {
    saw_error = saw_error || event.is_error();
  }
  EXPECT_TRUE(saw_error);

  EXPECT_TRUE(services_.runtime->requests().empty());
}

// The model calls a tool, the tool runs, and its result goes back
TEST_F(BedrockConverseTest, RunsToolsBetweenTheSteps) {
  services_.runtime->responses = {
      FakeBedrockTransport::ok(R"({
        "output": {"message": {"role": "assistant", "content": [
          {"toolUse": {"toolUseId": "call_1", "name": "get_weather",
                       "input": {"city": "Paris"}}}]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 20, "outputTokens": 10}
      })"),
      FakeBedrockTransport::ok(R"({
        "output": {"message": {"role": "assistant",
                               "content": [{"text": "It is 20 degrees."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 40, "outputTokens": 6}
      })"),
  };
  BedrockClient client(config_, services_.transports());

  std::optional<Json> tool_arguments;
  GenerateOptions options(models::kNovaLite, "Weather in Paris?");
  options.max_steps = 2;
  options.tools["get_weather"] =
      Tool("Get the weather for a city",
           {{"type", "object"},
            {"properties", {{"city", {{"type", "string"}}}}},
            {"required", {"city"}}},
           [&](const JsonValue& arguments, const ToolExecutionContext&) {
             tool_arguments = arguments;
             return JsonValue{{"temperature", 20}};
           });

  const auto result = client.generate_text(options);

  ASSERT_TRUE(result.is_success()) << result.error_message();
  EXPECT_EQ(result.text, "It is 20 degrees.");
  ASSERT_TRUE(tool_arguments.has_value());
  EXPECT_EQ(*tool_arguments, (Json{{"city", "Paris"}}));

  // The second request carries the call of the tool and its result
  const auto requests = services_.runtime->requests();
  ASSERT_EQ(requests.size(), 2);
  const Json second = Json::parse(requests[1].body);
  bool has_tool_use = false;
  bool has_tool_result = false;
  for (const auto& message : second["messages"]) {
    for (const auto& block : message["content"]) {
      if (block.contains("toolUse")) {
        has_tool_use = true;
        EXPECT_EQ(message["role"], "assistant");
        EXPECT_EQ(block["toolUse"]["toolUseId"], "call_1");
      }
      if (block.contains("toolResult")) {
        has_tool_result = true;
        EXPECT_EQ(message["role"], "user");
        EXPECT_EQ(block["toolResult"]["toolUseId"], "call_1");
        EXPECT_EQ(block["toolResult"]["content"],
                  Json::array({Json{{"json", {{"temperature", 20}}}}}));
      }
    }
  }
  EXPECT_TRUE(has_tool_use);
  EXPECT_TRUE(has_tool_result);
  EXPECT_TRUE(second.contains("toolConfig"));
}

// The reasoning of the turn that calls a tool goes back with the result of
// the tool, where it was: before the text and the call
TEST_F(BedrockConverseTest, SendsTheReasoningBackWithTheToolResults) {
  services_.runtime->responses = {
      FakeBedrockTransport::ok(R"({
        "output": {"message": {"role": "assistant", "content": [
          {"reasoningContent": {"reasoningText": {
              "text": "", "signature": "c2lnbmF0dXJl"}}},
          {"text": "Let me check."},
          {"toolUse": {"toolUseId": "call_1", "name": "get_weather",
                       "input": {"city": "Paris"}}}]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 20, "outputTokens": 10}
      })"),
      FakeBedrockTransport::ok(R"({
        "output": {"message": {"role": "assistant",
                               "content": [{"text": "It is 20 degrees."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 40, "outputTokens": 6}
      })"),
  };
  BedrockClient client(config_, services_.transports());

  GenerateOptions options(models::kClaudeSonnet, "Weather in Paris?");
  options.max_steps = 2;
  options.tools["get_weather"] =
      Tool("Get the weather for a city",
           {{"type", "object"},
            {"properties", {{"city", {{"type", "string"}}}}},
            {"required", {"city"}}},
           [](const JsonValue&, const ToolExecutionContext&) {
             return JsonValue{{"temperature", 20}};
           });

  const auto result = client.generate_text(options);

  ASSERT_TRUE(result.is_success()) << result.error_message();

  const auto requests = services_.runtime->requests();
  ASSERT_EQ(requests.size(), 2);
  const Json second = Json::parse(requests[1].body);
  ASSERT_EQ(second["messages"].size(), 3);

  const auto& assistant = second["messages"][1];
  EXPECT_EQ(assistant["role"], "assistant");
  ASSERT_EQ(assistant["content"].size(), 3);
  EXPECT_EQ(assistant["content"][0], Json::parse(R"({
    "reasoningContent": {"reasoningText": {
        "text": "", "signature": "c2lnbmF0dXJl"}}})"));
  EXPECT_EQ(assistant["content"][1], (Json{{"text", "Let me check."}}));
  EXPECT_EQ(assistant["content"][2]["toolUse"]["toolUseId"], "call_1");

  const auto& results = second["messages"][2];
  EXPECT_EQ(results["role"], "user");
  EXPECT_EQ(results["content"][0]["toolResult"]["toolUseId"], "call_1");
}

TEST_F(BedrockConverseTest, StreamsOverConverseStream) {
  services_.runtime->events = {
      {"messageStart", R"({"role":"assistant"})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"SELECT "}})"},
      {"contentBlockDelta", R"({"contentBlockIndex":0,"delta":{"text":"1"}})"},
      {"contentBlockStop", R"({"contentBlockIndex":0})"},
      {"messageStop", R"({"stopReason":"end_turn"})"},
      {"metadata", R"({"usage":{"inputTokens":12,"outputTokens":3}})"},
  };
  BedrockClient client(config_, services_.transports());

  auto stream = client.stream_text(
      StreamOptions(GenerateOptions(models::kNovaLite, "Count the rows")));

  std::string text;
  std::optional<StreamEvent> finish;
  for (const auto& event : stream) {
    if (event.is_text_delta()) {
      text += event.text_delta;
    } else if (event.is_finish()) {
      finish = event;
    } else {
      ADD_FAILURE() << "An unexpected event: " << event.error.value_or("");
    }
  }
  EXPECT_EQ(text, "SELECT 1");
  ASSERT_TRUE(finish.has_value());
  EXPECT_EQ(finish->finish_reason, kFinishReasonStop);
  ASSERT_TRUE(finish->usage.has_value());
  EXPECT_EQ(finish->usage->prompt_tokens, 12);

  const auto requests = services_.runtime->requests();
  ASSERT_EQ(requests.size(), 1);
  EXPECT_EQ(requests[0].operation, "ConverseStream");
  EXPECT_EQ(requests[0].method, TransportRequest::Method::kPost);
  EXPECT_EQ(requests[0].path,
            (std::vector<std::string>{"model", models::kNovaLite,
                                      "converse-stream"}));
  EXPECT_EQ(Json::parse(requests[0].body)["messages"][0]["content"][0]["text"],
            "Count the rows");
}

// A stream may outlive the client that created it: it shares ownership of
// everything its background thread uses
TEST_F(BedrockConverseTest, StreamOutlivesClient) {
  auto held = std::make_shared<HeldBedrockTransport>();
  BedrockTransports transports = services_.transports();
  transports.runtime = held;

  std::optional<StreamResult> stream;
  {
    BedrockClient client(config_, std::move(transports));
    stream.emplace(client.stream_text(
        StreamOptions(GenerateOptions(models::kNovaLite, "Hello"))));
    held->started.get_future().wait();
  }  // The client is destroyed while the response is still open
  held->release.set_value();

  std::string text;
  bool saw_finish = false;
  int events_after_finish = 0;
  for (const auto& event : *stream) {
    if (saw_finish) {
      // The finish event is the last one, even though it is pushed by
      // another thread while this one iterates
      ++events_after_finish;
    } else if (event.is_text_delta()) {
      text += event.text_delta;
    } else if (event.is_finish()) {
      saw_finish = true;
      EXPECT_EQ(event.finish_reason, kFinishReasonStop);
    }
  }
  EXPECT_EQ(text, "SELECT");
  EXPECT_TRUE(saw_finish);
  EXPECT_EQ(events_after_finish, 0);
}

// The requests of one client are limited in number; a finished stream gives
// its slot back
TEST_F(BedrockConverseTest, StreamGivesItsSlotBack) {
  config_.security.max_concurrent_requests = 1;
  services_.runtime->events = {{"messageStop", R"({"stopReason":"end_turn"})"}};
  services_.runtime->responses = {FakeBedrockTransport::ok(kTextAnswer)};
  BedrockClient client(config_, services_.transports());

  for (int i = 0; i < 2; ++i) {
    auto stream = client.stream_text(
        StreamOptions(GenerateOptions(models::kNovaLite, "Hello")));
    for (const auto& event : stream) {
      EXPECT_TRUE(event.is_finish());
    }
  }

  // Would wait forever for the only slot otherwise
  EXPECT_TRUE(client.generate_text(GenerateOptions(models::kNovaLite, "Hi"))
                  .is_success());
}

// The list of the models is what Converse can be asked with: the inference
// profiles of the models that output text first, then the models that are
// invoked on demand by their own IDs
TEST_F(BedrockConverseTest, ListsInferenceProfilesFirst) {
  services_.control_plane->responses = {
      FakeBedrockTransport::ok(R"({"modelSummaries": [
        {"modelId": "anthropic.claude-sonnet-5-5",
         "inferenceTypesSupported": ["INFERENCE_PROFILE"]},
        {"modelId": "amazon.nova-lite-v1:0",
         "inferenceTypesSupported": ["ON_DEMAND", "INFERENCE_PROFILE"]},
        {"modelId": "amazon.provisioned-only-v1:0",
         "inferenceTypesSupported": ["PROVISIONED"]},
        {"inferenceTypesSupported": ["ON_DEMAND"]}
      ]})"),
      FakeBedrockTransport::ok(R"({
        "inferenceProfileSummaries": [
          {"inferenceProfileId": "global.anthropic.claude-sonnet-5-5",
           "status": "ACTIVE",
           "models": [{"modelArn":
             "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-5-5"}]},
          {"inferenceProfileId": "us.stability.image-model-v1",
           "status": "ACTIVE",
           "models": [{"modelArn":
             "arn:aws:bedrock:us-east-1::foundation-model/stability.image-model-v1"}]}
        ],
        "nextToken": "page-2"
      })"),
      FakeBedrockTransport::ok(R"({
        "inferenceProfileSummaries": [
          {"inferenceProfileId": "us.amazon.nova-lite-v1:0",
           "status": "ACTIVE",
           "models": [{"modelArn":
             "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0"}]},
          {"inferenceProfileId": "us.amazon.retired-v1:0",
           "status": "LEGACY",
           "models": [{"modelArn":
             "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0"}]}
        ]
      })"),
  };
  BedrockClient client(config_, services_.transports());

  const auto listed = client.list_models();

  ASSERT_TRUE(listed.is_success()) << listed.error_message();
  EXPECT_EQ(listed.models, (std::vector<std::string>{
                               "global.anthropic.claude-sonnet-5-5",
                               "us.amazon.nova-lite-v1:0",
                               "amazon.nova-lite-v1:0",
                           }));

  const auto requests = services_.control_plane->requests();
  ASSERT_EQ(requests.size(), 3);
  for (const auto& request : requests) {
    EXPECT_EQ(request.method, TransportRequest::Method::kGet);
    EXPECT_TRUE(request.body.empty());
  }
  EXPECT_EQ(requests[0].operation, "ListFoundationModels");
  EXPECT_EQ(requests[0].path, (std::vector<std::string>{"foundation-models"}));
  EXPECT_EQ(requests[0].query, (Query{{"byOutputModality", "TEXT"}}));
  EXPECT_EQ(requests[1].operation, "ListInferenceProfiles");
  EXPECT_EQ(requests[1].path, (std::vector<std::string>{"inference-profiles"}));
  EXPECT_EQ(requests[1].query, (Query{{"type", "SYSTEM_DEFINED"}}));
  EXPECT_EQ(requests[2].query,
            (Query{{"nextToken", "page-2"}, {"type", "SYSTEM_DEFINED"}}));

  // The runtime service is not asked for the list
  EXPECT_TRUE(services_.runtime->requests().empty());
}

// The error names the operation, which tells what permission is missing
TEST_F(BedrockConverseTest, ListModelsNamesTheFailedOperation) {
  services_.control_plane->responses = {
      FakeBedrockTransport::ok(R"({"modelSummaries": []})"),
      FakeBedrockTransport::error("AccessDeniedException",
                                  "Not allowed to list the profiles", false,
                                  403),
  };
  BedrockClient client(config_, services_.transports());

  auto listed = client.list_models();
  EXPECT_FALSE(listed.is_success());
  EXPECT_EQ(listed.error_message(),
            "Failed to list Bedrock models: ListInferenceProfiles: "
            "AccessDeniedException: Not allowed to list the profiles");

  services_.control_plane->responses = {FakeBedrockTransport::ok("[]")};
  listed = BedrockClient(config_, services_.transports()).list_models();
  EXPECT_FALSE(listed.is_success());
  EXPECT_NE(listed.error_message().find(
                "ListFoundationModels: the response is not a JSON object"),
            std::string::npos);
}

TEST_F(BedrockConverseTest, DescribesItself) {
  config_.profile = "analytics";
  config_.endpoint_override = "https://bedrock.example.test";
  BedrockClient client(config_, services_.transports());

  EXPECT_TRUE(client.is_valid());
  EXPECT_EQ(client.provider_name(), "bedrock");
  EXPECT_EQ(client.default_model(), models::kDefaultModel);
  EXPECT_EQ(client.config_info(),
            "Bedrock API (region: us-east-1, profile: analytics, endpoint: "
            "https://bedrock.example.test)");
  EXPECT_TRUE(client.supports_model("vendor.some-new-model-v1:0"));
  EXPECT_FALSE(client.supports_model(""));
}

TEST_F(BedrockConverseTest, RequiresPositiveConcurrency) {
  config_.security.max_concurrent_requests = 0;
  EXPECT_THROW(BedrockClient(config_, services_.transports()),
               ConfigurationError);
}

}  // namespace
}  // namespace bedrock
}  // namespace ai

#else  // AI_SDK_HAS_BEDROCK

TEST(BedrockConverseTest, BedrockNotEnabled) {
  GTEST_SKIP() << "Bedrock provider not enabled. Set AI_SDK_ENABLE_BEDROCK=ON";
}

#endif  // AI_SDK_HAS_BEDROCK
