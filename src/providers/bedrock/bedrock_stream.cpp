#include "bedrock_stream.h"

#include "ai/logger.h"
#include "bedrock_json.h"
#include "bedrock_response_parser.h"

namespace ai {
namespace bedrock {

BedrockStreamImpl::~BedrockStreamImpl() {
  stop_stream();
  // Release the semaphore if the stream thread never ran to completion
  if (semaphore_) {
    semaphore_->release();
  }
}

void BedrockStreamImpl::start_stream(
    std::shared_ptr<BedrockTransport> transport,
    TransportRequest request,
    std::shared_ptr<Semaphore> semaphore) {
  ai::logger::log_debug("Starting Bedrock ConverseStream");
  semaphore_ = std::move(semaphore);

  stream_thread_ = std::thread([this, transport = std::move(transport),
                                request = std::move(request)]() mutable {
    run_stream(std::move(transport), std::move(request));
  });
}

void BedrockStreamImpl::run_stream(std::shared_ptr<BedrockTransport> transport,
                                   TransportRequest request) {
  try {
    // The request is abandoned when the consumer stops the stream
    const auto response = transport->send_for_events(
        request,
        [this](const std::string& type, const std::string& payload) {
          on_event(type, payload);
        },
        [this] { return !stop_requested_.load(); });
    if (!response.success && !stop_requested_) {
      on_error(response);
    } else if (response.success && !stop_requested_ && !errored_ &&
               !message_stopped_) {
      // A whole answer ends with `messageStop`. A stream that was cut off
      // may still end as a body that is complete for the HTTP client, and
      // what has arrived of it is not the answer.
      push_error(
          "Stream error: the stream of events ended before the end of the "
          "message");
    }
  } catch (const std::exception& e) {
    ai::logger::log_error("Bedrock stream thread exception: {}", e.what());
    push_error(std::string("Stream error: ") + e.what());
  }

  mark_complete();
}

void BedrockStreamImpl::fail(const std::string& error_message) {
  push_error(error_message);
  mark_complete();
}

StreamEvent BedrockStreamImpl::get_next_event() {
  // No timeout of its own: gaps between events can be long while the model
  // thinks, and a stalled connection is ended by the request timeout of the
  // transport, after which the stream thread pushes an error and completes.
  std::unique_lock<std::mutex> lock(queue_mutex_);
  queue_cv_.wait(lock, [this] { return !event_queue_.empty() || complete_; });

  if (event_queue_.empty()) {
    return StreamEvent("");
  }

  StreamEvent event = std::move(event_queue_.front());
  event_queue_.pop_front();
  return event;
}

bool BedrockStreamImpl::has_more_events() const {
  std::lock_guard<std::mutex> lock(queue_mutex_);
  return !event_queue_.empty() || !complete_;
}

void BedrockStreamImpl::stop_stream() {
  stop_requested_ = true;
  if (stream_thread_.joinable()) {
    stream_thread_.join();
  }
}

void BedrockStreamImpl::on_event(const std::string& type,
                                 const std::string& payload) {
  if (stop_requested_) {
    return;
  }

  const auto event =
      nlohmann::json::parse(payload, nullptr, /*allow_exceptions=*/false);
  if (event.is_discarded()) {
    push_error("Invalid JSON in the stream event '" + type + "'");
    return;
  }

  if (type == "contentBlockStart") {
    on_content_block_start(event);
  } else if (type == "contentBlockDelta") {
    on_content_block_delta(event);
  } else if (type == "contentBlockStop") {
    on_content_block_stop(event);
  } else if (type == "messageStop") {
    on_message_stop(event);
  } else if (type == "metadata") {
    on_metadata(event);
  }
  // "messageStart" has only the role, which is always the assistant one; an
  // event of an unknown type is skipped
}

void BedrockStreamImpl::on_content_block_start(const nlohmann::json& event) {
  const auto& tool_use = json_member(json_member(event, "start"), "toolUse");
  if (!tool_use.is_object()) {
    return;
  }
  pending_tool_calls_[json_int(json_member(event, "contentBlockIndex"))] =
      PendingToolCall{json_string(json_member(tool_use, "toolUseId")),
                      json_string(json_member(tool_use, "name")),
                      {}};
}

void BedrockStreamImpl::on_content_block_delta(const nlohmann::json& event) {
  const auto& delta = json_member(event, "delta");

  const auto& text = json_member(delta, "text");
  if (text.is_string()) {
    push_event(StreamEvent(text.get<std::string>()));
  }

  const auto& tool_use = json_member(delta, "toolUse");
  if (tool_use.is_object()) {
    const auto it = pending_tool_calls_.find(
        json_int(json_member(event, "contentBlockIndex")));
    if (it != pending_tool_calls_.end()) {
      it->second.input_json += json_string(json_member(tool_use, "input"));
    }
  }
}

void BedrockStreamImpl::on_content_block_stop(const nlohmann::json& event) {
  flush_tool_call(json_int(json_member(event, "contentBlockIndex")));
}

void BedrockStreamImpl::flush_tool_call(int content_block_index) {
  const auto it = pending_tool_calls_.find(content_block_index);
  if (it == pending_tool_calls_.end()) {
    return;
  }
  PendingToolCall pending = std::move(it->second);
  pending_tool_calls_.erase(it);

  nlohmann::json arguments = nlohmann::json::object();
  if (!pending.input_json.empty()) {
    arguments = nlohmann::json::parse(pending.input_json, nullptr,
                                      /*allow_exceptions=*/false);
    if (arguments.is_discarded()) {
      push_error("Invalid JSON input for tool call '" + pending.name +
                 "': " + pending.input_json);
      return;
    }
  }
  push_event(
      StreamEvent(ToolCall(pending.id, pending.name, std::move(arguments))));
}

void BedrockStreamImpl::on_message_stop(const nlohmann::json& event) {
  message_stopped_ = true;
  const auto& stop_reason = json_member(event, "stopReason");
  if (!stop_reason.is_string()) {
    return;
  }
  finish_reason_ =
      BedrockResponseParser::map_stop_reason(stop_reason.get<std::string>());
}

void BedrockStreamImpl::on_metadata(const nlohmann::json& event) {
  const auto& usage = json_member(event, "usage");
  if (!usage.is_object()) {
    return;
  }
  usage_ = Usage(json_int(json_member(usage, "inputTokens")),
                 json_int(json_member(usage, "outputTokens")));
}

void BedrockStreamImpl::on_error(const TransportResponse& response) {
  ai::logger::log_error("Bedrock stream error: {} - {}", response.error_name,
                        response.error_message);
  if (!response.error_name.empty()) {
    push_error(response.error_name + ": " + response.error_message);
  } else {
    push_error("Stream error: " + response.error_message);
  }
}

void BedrockStreamImpl::push_event(StreamEvent event) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    event_queue_.push_back(std::move(event));
  }
  queue_cv_.notify_one();
}

void BedrockStreamImpl::push_error(const std::string& message) {
  errored_ = true;
  push_event(StreamEvent(kStreamEventTypeError, message));
}

void BedrockStreamImpl::mark_complete() {
  if (semaphore_) {
    semaphore_->release();
    semaphore_.reset();
  }

  std::optional<StreamEvent> finish_event;
  if (errored_) {
    // Do not stamp a failed stream with a clean finish reason or usage
    finish_event.emplace(kStreamEventTypeFinish, kFinishReasonError);
  } else if (!stop_requested_) {
    if (usage_) {
      finish_event.emplace(kStreamEventTypeFinish, *usage_, finish_reason_);
    } else {
      finish_event.emplace(kStreamEventTypeFinish, finish_reason_);
    }
  }

  // Push the finish event and mark the stream complete in one critical
  // section: otherwise a consumer that has just read the finish event could
  // see `has_more_events() == true`, wait, and get an empty event after it.
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (finish_event) {
      event_queue_.push_back(std::move(*finish_event));
    }
    complete_ = true;
  }
  queue_cv_.notify_all();
}

}  // namespace bedrock
}  // namespace ai
