// Bedrock Stream Unit Tests
// Tests streaming event handling and ordering, with a fake of the service

#include <gtest/gtest.h>

#ifdef AI_SDK_HAS_BEDROCK

#include "../utils/fake_bedrock_transport.h"
#include "ai/bedrock.h"
#include "ai/types/stream_event.h"
#include "providers/bedrock/bedrock_stream.h"

#include <memory>
#include <string>
#include <vector>

namespace ai {
namespace bedrock {
namespace {

using test::FakeBedrockTransport;
using test::HeldBedrockTransport;

TransportRequest converse_stream_request() {
  TransportRequest request;
  request.operation = "ConverseStream";
  request.path = {"model", models::kClaudeSonnet, "converse-stream"};
  request.body = "{}";
  return request;
}

/// Reads a stream up to its finish event (or its end)
std::vector<StreamEvent> read_all(BedrockStreamImpl& impl) {
  std::vector<StreamEvent> events;
  while (impl.has_more_events()) {
    events.push_back(impl.get_next_event());
    if (events.back().is_finish()) {
      break;
    }
  }
  return events;
}

/// Runs a stream over the events of a fake service
std::vector<StreamEvent> run_stream(
    std::shared_ptr<FakeBedrockTransport> transport) {
  BedrockStreamImpl impl;
  impl.start_stream(std::move(transport), converse_stream_request());
  auto events = read_all(impl);
  EXPECT_FALSE(impl.has_more_events());
  return events;
}

// Test stream implementation can be created
TEST(BedrockStreamTest, CanCreateStreamImpl) {
  BedrockStreamImpl impl;
  // A newly created stream that hasn't been started yet
  // returns true for has_more_events because it's waiting for events
  // The stream is not complete until start_stream is called and finishes
  EXPECT_TRUE(impl.has_more_events());
}

// Test stream can be stopped
TEST(BedrockStreamTest, CanStopStream) {
  BedrockStreamImpl impl;
  impl.stop_stream();
  // After stopping, the stream should still report has_more_events as true
  // because stream_complete_ is only set when the stream thread finishes
  // For a stream that was never started, stop_stream is a no-op
  EXPECT_TRUE(impl.has_more_events());
}

// Test a rejected stream yields its error immediately and then ends
TEST(BedrockStreamTest, FailedStreamYieldsErrorAndCompletes) {
  BedrockStreamImpl impl;
  impl.fail("Invalid model ID format: bad model");

  auto event = impl.get_next_event();
  EXPECT_EQ(event.type, kStreamEventTypeError);
  ASSERT_TRUE(event.error.has_value());
  EXPECT_EQ(event.error.value(), "Invalid model ID format: bad model");

  auto finish = impl.get_next_event();
  EXPECT_EQ(finish.type, kStreamEventTypeFinish);
  EXPECT_EQ(finish.finish_reason, kFinishReasonError);
  EXPECT_FALSE(impl.has_more_events());
}

// The events of ConverseStream become text deltas, whole tool calls, and a
// finish event with the stop reason and the usage
TEST(BedrockStreamTest, StreamsTextToolCallsAndUsage) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"messageStart", R"({"role":"assistant"})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"Let me "}})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"check."}})"},
      {"contentBlockStop", R"({"contentBlockIndex":0})"},
      {"contentBlockStart",
       R"({"contentBlockIndex":1,"start":{"toolUse":
           {"toolUseId":"call_1","name":"get_weather"}}})"},
      // The input of a tool arrives as pieces of a JSON text
      {"contentBlockDelta",
       R"({"contentBlockIndex":1,"delta":{"toolUse":{"input":"{\"ci"}}})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":1,
           "delta":{"toolUse":{"input":"ty\":\"Paris\"}"}}})"},
      {"contentBlockStop", R"({"contentBlockIndex":1})"},
      {"messageStop", R"({"stopReason":"tool_use"})"},
      {"metadata",
       R"({"usage":{"inputTokens":12,"outputTokens":34,"totalTokens":46},
           "metrics":{"latencyMs":551}})"},
  };

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 4);
  EXPECT_TRUE(events[0].is_text_delta());
  EXPECT_EQ(events[0].text_delta, "Let me ");
  EXPECT_EQ(events[1].text_delta, "check.");

  ASSERT_TRUE(events[2].is_tool_call());
  ASSERT_TRUE(events[2].tool_call.has_value());
  EXPECT_EQ(events[2].tool_call->id, "call_1");
  EXPECT_EQ(events[2].tool_call->tool_name, "get_weather");
  EXPECT_EQ(events[2].tool_call->arguments,
            (nlohmann::json{{"city", "Paris"}}));

  ASSERT_TRUE(events[3].is_finish());
  EXPECT_EQ(events[3].finish_reason, kFinishReasonToolCalls);
  ASSERT_TRUE(events[3].usage.has_value());
  EXPECT_EQ(events[3].usage->prompt_tokens, 12);
  EXPECT_EQ(events[3].usage->completion_tokens, 34);

  const auto requests = transport->requests();
  ASSERT_EQ(requests.size(), 1);
  EXPECT_EQ(requests[0].operation, "ConverseStream");
}

// A tool call without an input has an empty object as its arguments, and
// an event of an unknown type is skipped
TEST(BedrockStreamTest, ToolCallWithoutInputAndUnknownEvents) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"contentBlockStart",
       R"({"contentBlockIndex":0,"start":{"toolUse":
           {"toolUseId":"call_1","name":"list_tables"}}})"},
      {"aNewKindOfEvent", R"({"something":"else"})"},
      {"contentBlockStop", R"({"contentBlockIndex":0})"},
      {"messageStop", R"({"stopReason":"tool_use"})"},
  };

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 2);
  ASSERT_TRUE(events[0].is_tool_call());
  EXPECT_EQ(events[0].tool_call->arguments, nlohmann::json::object());
  ASSERT_TRUE(events[1].is_finish());
  EXPECT_EQ(events[1].finish_reason, kFinishReasonToolCalls);
  EXPECT_FALSE(events[1].usage.has_value());
}

// An event that is not JSON fails the stream instead of being lost
TEST(BedrockStreamTest, InvalidJsonEventIsAnError) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"SELECT"}})"},
      {"contentBlockDelta", R"({"contentBlockIndex":0,"delta":{"te)"},
      {"messageStop", R"({"stopReason":"end_turn"})"},
  };

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 3);
  EXPECT_EQ(events[0].text_delta, "SELECT");
  ASSERT_TRUE(events[1].is_error());
  EXPECT_EQ(events[1].error.value(),
            "Invalid JSON in the stream event 'contentBlockDelta'");
  // A failed stream does not finish with a clean stop reason
  ASSERT_TRUE(events[2].is_finish());
  EXPECT_EQ(events[2].finish_reason, kFinishReasonError);
}

// A stream that ends without `messageStop` was cut off: what has arrived of
// it is not taken for a whole answer
TEST(BedrockStreamTest, StreamWithoutMessageStopIsAnError) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"messageStart", R"({"role":"assistant"})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"SELECT"}})"},
  };

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 3);
  EXPECT_EQ(events[0].text_delta, "SELECT");
  ASSERT_TRUE(events[1].is_error());
  EXPECT_EQ(events[1].error.value(),
            "Stream error: the stream of events ended before the end of the "
            "message");
  ASSERT_TRUE(events[2].is_finish());
  EXPECT_EQ(events[2].finish_reason, kFinishReasonError);
}

// A tool call whose input is not JSON is an error, and not a call
TEST(BedrockStreamTest, InvalidToolInputIsAnError) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"contentBlockStart",
       R"({"contentBlockIndex":0,"start":{"toolUse":
           {"toolUseId":"call_1","name":"get_weather"}}})"},
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"toolUse":{"input":"{\"city\":"}}})"},
      {"contentBlockStop", R"({"contentBlockIndex":0})"},
      {"messageStop", R"({"stopReason":"tool_use"})"},
  };

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 2);
  ASSERT_TRUE(events[0].is_error());
  EXPECT_NE(events[0].error.value().find(
                "Invalid JSON input for tool call 'get_weather'"),
            std::string::npos);
  ASSERT_TRUE(events[1].is_finish());
  EXPECT_EQ(events[1].finish_reason, kFinishReasonError);
}

// A request that the service refuses yields its error, with the name of it
TEST(BedrockStreamTest, RefusedRequestYieldsError) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events_response = FakeBedrockTransport::error(
      "ThrottlingException", "Rate exceeded", /*retryable=*/true, 429);

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 2);
  ASSERT_TRUE(events[0].is_error());
  EXPECT_EQ(events[0].error.value(), "ThrottlingException: Rate exceeded");
  ASSERT_TRUE(events[1].is_finish());
  EXPECT_EQ(events[1].finish_reason, kFinishReasonError);
}

// A stream that breaks in the middle keeps what has arrived and then fails
TEST(BedrockStreamTest, ErrorAfterEvents) {
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {
      {"contentBlockDelta",
       R"({"contentBlockIndex":0,"delta":{"text":"SELECT"}})"},
  };
  transport->events_response =
      FakeBedrockTransport::error("", "Connection reset", /*retryable=*/true);

  const auto events = run_stream(transport);

  ASSERT_EQ(events.size(), 3);
  EXPECT_EQ(events[0].text_delta, "SELECT");
  ASSERT_TRUE(events[1].is_error());
  EXPECT_EQ(events[1].error.value(), "Stream error: Connection reset");
  ASSERT_TRUE(events[2].is_finish());
  EXPECT_EQ(events[2].finish_reason, kFinishReasonError);
}

// The slot of the concurrency limit is given back when the stream completes
TEST(BedrockStreamTest, ReleasesSemaphore) {
  auto semaphore = std::make_shared<BedrockStreamImpl::Semaphore>(1);
  auto transport = std::make_shared<FakeBedrockTransport>();
  transport->events = {{"messageStop", R"({"stopReason":"end_turn"})"}};

  {
    BedrockStreamImpl impl;
    semaphore->acquire();
    impl.start_stream(transport, converse_stream_request(), semaphore);
    const auto events = read_all(impl);
    ASSERT_EQ(events.size(), 1);
    EXPECT_EQ(events[0].finish_reason, kFinishReasonStop);
  }

  // Exactly one slot is back: neither kept nor released twice
  EXPECT_TRUE(semaphore->try_acquire());
  EXPECT_FALSE(semaphore->try_acquire());
}

// A stream owns what its thread uses, so it goes on after its creator let
// go of the service
TEST(BedrockStreamTest, StreamSharesTheTransport) {
  auto transport = std::make_shared<HeldBedrockTransport>();
  HeldBedrockTransport* service = transport.get();
  std::weak_ptr<HeldBedrockTransport> weak = transport;

  BedrockStreamImpl impl;
  impl.start_stream(std::move(transport), converse_stream_request());
  service->started.get_future().wait();
  // The stream holds the only reference now
  ASSERT_FALSE(weak.expired());
  service->release.set_value();

  const auto events = read_all(impl);
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(events[0].text_delta, "SELECT");
  EXPECT_EQ(events[1].finish_reason, kFinishReasonStop);
}

// Stopping a stream abandons its request, and yields neither an error nor a
// finish event for it
TEST(BedrockStreamTest, StopAbandonsTheRequest) {
  auto transport = std::make_shared<HeldBedrockTransport>();
  transport->wait_for_stop = true;

  BedrockStreamImpl impl;
  impl.start_stream(transport, converse_stream_request());
  transport->started.get_future().wait();

  impl.stop_stream();

  EXPECT_TRUE(transport->abandoned);
  // What arrived before the stop is still there to read, and nothing else
  const auto event = impl.get_next_event();
  EXPECT_TRUE(event.is_text_delta());
  EXPECT_EQ(event.text_delta, "SELECT");
  EXPECT_FALSE(impl.has_more_events());
}

}  // namespace
}  // namespace bedrock
}  // namespace ai

#else  // AI_SDK_HAS_BEDROCK

// Placeholder test when Bedrock is not enabled
TEST(BedrockStreamTest, BedrockNotEnabled) {
  GTEST_SKIP() << "Bedrock provider not enabled. Set AI_SDK_ENABLE_BEDROCK=ON";
}

#endif  // AI_SDK_HAS_BEDROCK
