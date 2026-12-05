#pragma once

#include "ai/bedrock.h"

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace bedrock {

/// A request to a service of Amazon Bedrock
struct TransportRequest {
  enum class Method { kGet, kPost };

  /// The name of the operation ("Converse"): it names the request in the
  /// logs and in the traces of the AWS SDK
  std::string operation;
  Method method = Method::kPost;
  /// The path, one segment at a time. A segment is escaped as a whole, so the
  /// ARN of an inference profile, with its `/`, stays one segment.
  std::vector<std::string> path;
  /// The parameters of the query string, in the order they are sent in
  std::vector<std::pair<std::string, std::string>> query;
  /// The JSON of the request; empty when the request has no body
  std::string body;
};

/// What a request ended with
struct TransportResponse {
  bool success = false;
  /// The HTTP status; 0 when there was no response
  int status = 0;
  /// The body of a successful response. Empty for a response that is a stream
  /// of events: the events were given to the handler.
  std::string body;
  /// Of a failure: the name that the service gives to the error
  /// ("ThrottlingException"; empty when it has none), what the error says,
  /// and whether the same request can succeed later
  std::string error_name;
  std::string error_message;
  bool retryable = false;
  std::string request_id;
};

/// Sends requests to one service of Amazon Bedrock: finds its endpoint,
/// authorizes the requests, repeats the ones that can be repeated.
///
/// The rest of the provider speaks JSON to this interface and knows nothing
/// of the AWS SDK, so it is tested without it.
class BedrockTransport {
 public:
  /// Takes an event of a response stream: the type of the event
  /// ("contentBlockDelta") and its JSON. Must not throw.
  using EventHandler =
      std::function<void(const std::string& type, const std::string& payload)>;
  /// Whether to go on with a request; asked while a response is read
  using ContinueHandler = std::function<bool()>;

  virtual ~BedrockTransport() = default;

  virtual TransportResponse send(const TransportRequest& request) = 0;

  /// Sends a request whose response is a stream of events, and gives every
  /// event to `on_event` as it arrives, on the calling thread. Returns when
  /// the stream ends. An error that the service reports inside the stream
  /// makes the response a failed one.
  virtual TransportResponse send_for_events(
      const TransportRequest& request,
      const EventHandler& on_event,
      const ContinueHandler& should_continue) = 0;
};

/// The two services that the provider asks: the runtime (`Converse`,
/// `ConverseStream`) and the control plane (the lists of the models and of
/// the inference profiles). They have endpoints of their own, and take the
/// same identity.
struct BedrockTransports {
  std::shared_ptr<BedrockTransport> runtime;
  std::shared_ptr<BedrockTransport> control_plane;
  /// The Region of the configuration, or of the environment
  std::string region;
};

/// The transports over the AWS SDK for C++, with the identity that the
/// configuration names, or that the AWS SDK finds.
/// @throws ConfigurationError if the Region is not known, or the identity of
///         the configuration cannot be used
BedrockTransports make_transports(const BedrockConfig& config);

/// The transports over the AWS SDK for C++, with the credentials that the
/// application supplies. Nothing here refers to the credential chain of the
/// AWS SDK, so an application that calls only this one does not link it.
/// @throws ConfigurationError if the Region is not known, the source is
///         empty or has no credentials, or the configuration names an
///         identity
BedrockTransports make_transports(const BedrockConfig& config,
                                  AwsCredentialsSource credentials);

}  // namespace bedrock
}  // namespace ai
