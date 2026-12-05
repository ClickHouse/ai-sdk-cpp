#pragma once

#include "providers/bedrock/bedrock_transport.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ai {
namespace bedrock {
namespace test {

/// A service of Bedrock that answers from a script instead of the network,
/// and remembers what it was asked
class FakeBedrockTransport : public BedrockTransport {
 public:
  static TransportResponse ok(std::string body) {
    TransportResponse response;
    response.success = true;
    response.status = 200;
    response.body = std::move(body);
    response.request_id = "fake-request-id";
    return response;
  }

  static TransportResponse error(std::string name,
                                 std::string message,
                                 bool retryable = false,
                                 int status = 400) {
    TransportResponse response;
    response.status = status;
    response.error_name = std::move(name);
    response.error_message = std::move(message);
    response.retryable = retryable;
    return response;
  }

  /// What `send` answers with, one response per request; the last one
  /// repeats
  std::vector<TransportResponse> responses;

  /// The events that `send_for_events` delivers, as pairs of a type and a
  /// JSON, and what it returns after them
  std::vector<std::pair<std::string, std::string>> events;
  TransportResponse events_response = ok("");

  TransportResponse send(const TransportRequest& request) override {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.push_back(request);
    if (responses.empty()) {
      return error("", "The fake transport has no response for this request");
    }
    return responses[std::min(requests_.size(), responses.size()) - 1];
  }

  TransportResponse send_for_events(
      const TransportRequest& request,
      const EventHandler& on_event,
      const ContinueHandler& should_continue) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      requests_.push_back(request);
    }
    for (const auto& [type, payload] : events) {
      if (!should_continue()) {
        break;
      }
      on_event(type, payload);
    }
    return events_response;
  }

  std::vector<TransportRequest> requests() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<TransportRequest> requests_;
};

/// A service that has sent the beginning of a stream of events, and keeps
/// the response open until it is told to end it (or, with `wait_for_stop`,
/// until the request is abandoned)
class HeldBedrockTransport : public BedrockTransport {
 public:
  TransportResponse send(const TransportRequest& /*request*/) override {
    return FakeBedrockTransport::error("", "Not a streaming request");
  }

  TransportResponse send_for_events(
      const TransportRequest& /*request*/,
      const EventHandler& on_event,
      const ContinueHandler& should_continue) override {
    on_event("contentBlockDelta",
             R"({"contentBlockIndex":0,"delta":{"text":"SELECT"}})");
    started.set_value();
    if (wait_for_stop) {
      // An HTTP client asks whether to go on between the pieces of a
      // response
      while (should_continue()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      abandoned = true;
      return FakeBedrockTransport::error("", "The request was abandoned");
    }
    release.get_future().wait();
    on_event("messageStop", R"({"stopReason":"end_turn"})");
    return FakeBedrockTransport::ok("");
  }

  bool wait_for_stop = false;
  /// Set when the first event has been delivered
  std::promise<void> started;
  /// Set it to let the response end
  std::promise<void> release;
  std::atomic<bool> abandoned{false};
};

/// The two services of Bedrock, both fake
struct FakeBedrockServices {
  std::shared_ptr<FakeBedrockTransport> runtime =
      std::make_shared<FakeBedrockTransport>();
  std::shared_ptr<FakeBedrockTransport> control_plane =
      std::make_shared<FakeBedrockTransport>();

  BedrockTransports transports() const {
    BedrockTransports result;
    result.runtime = runtime;
    result.control_plane = control_plane;
    result.region = "us-east-1";
    return result;
  }
};

}  // namespace test
}  // namespace bedrock
}  // namespace ai
