#include "bedrock_transport.h"

#include "ai/errors.h"
#include "aws_api_client.h"
#include "aws_sdk_manager.h"
#include "bedrock_credentials.h"
#include "bedrock_json.h"
#include "secure_logger.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <optional>
#include <streambuf>
#include <string>
#include <utility>

#include <aws/bedrock-runtime/BedrockRuntimeEndpointProvider.h>
#include <aws/bedrock/BedrockEndpointProvider.h>
#include <aws/core/Region.h>
#include <aws/core/auth/signer/AWSAuthBearerSigner.h>
#include <aws/core/auth/signer/AWSAuthV4Signer.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/utils/Array.h>
#include <aws/core/utils/event/EventStreamDecoder.h>
#include <aws/core/utils/event/EventStreamHandler.h>

namespace ai {
namespace bedrock {

namespace {

const char kAllocationTag[] = "BedrockTransport";

// The name that the requests of both services are signed for. It is also
// the name that the generated clients of both services look their endpoint
// settings up by, in the environment and in the profile
// (`AWS_ENDPOINT_URL_BEDROCK`).
const char kSigningName[] = "bedrock";

const char kJsonContentType[] = "application/json";
const char kErrorTypeHeader[] = "x-amzn-errortype";
const char kRequestIdHeader[] = "x-amzn-requestid";

// The headers of a message of an event stream
const char kMessageTypeHeader[] = ":message-type";
const char kEventTypeHeader[] = ":event-type";
const char kExceptionTypeHeader[] = ":exception-type";
const char kErrorCodeHeader[] = ":error-code";
const char kErrorMessageHeader[] = ":error-message";

// How much of a response stream is read at once
constexpr size_t kEventBufferSize = 8192;

// How much of a response that is not a stream of events is kept, to tell what
// it was
constexpr size_t kMaxKeptBodySize = 64 * 1024;

/// A member of a JSON object that is a string; empty otherwise
std::string string_member(const nlohmann::json& json, const char* name) {
  return json_string(json_member(json, name));
}

/// An error of Amazon Bedrock: a JSON object with a `message`, named by a
/// header or by the `__type` member
ServiceError parse_bedrock_error(const std::string& body,
                                 const Aws::Http::HttpResponse& response) {
  ServiceError error;
  const auto json =
      nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);

  // "ValidationException", which also comes as
  // "ValidationException:http://internal.amazon.com/coral/..." and as
  // "com.amazon.coral.validate#ValidationException"
  error.name = response.HasHeader(kErrorTypeHeader)
                   ? std::string(response.GetHeader(kErrorTypeHeader))
                   : string_member(json, "__type");
  if (const auto pound = error.name.find('#'); pound != std::string::npos) {
    error.name.erase(0, pound + 1);
  }
  if (const auto colon = error.name.find(':'); colon != std::string::npos) {
    error.name.erase(colon);
  }

  error.message = string_member(json, "message");
  if (error.message.empty()) {
    error.message = string_member(json, "Message");
  }
  if (error.message.empty()) {
    error.message = describe_unexpected_body(body);
  }

  // The model did not answer in time. The service defines the error as one
  // that is not repeated, while its HTTP status (408) is of those that are.
  if (error.name == "ModelTimeoutException") {
    error.retryable = false;
  }
  return error;
}

/// Takes the messages of an event stream from the decoder of the AWS SDK:
/// gives the events to the handler of the caller, and keeps the error that
/// ends the stream
class EventDispatcher : public Aws::Utils::Event::EventStreamHandler {
 public:
  explicit EventDispatcher(const BedrockTransport::EventHandler& on_event)
      : on_event_(on_event) {}

  void OnEvent() override {
    if (failure_) {
      return;
    }
    if (!*this) {
      // The decoder could not read the stream: what it says about it is in
      // the place of the payload
      fail("", "Cannot read the stream of events: " +
                   std::string(GetEventPayloadAsString()));
      return;
    }

    const std::string message_type = header(kMessageTypeHeader);
    if (message_type == "event") {
      delivered_ = true;
      // This is called from the C code of the decoder: an exception must not
      // pass through it
      try {
        on_event_(header(kEventTypeHeader),
                  std::string(GetEventPayloadAsString()));
      } catch (const std::exception& e) {
        fail("", e.what());
      }
    } else if (message_type == "exception" || message_type == "error") {
      // An error that is modeled by the service has its name in
      // `:exception-type` and its message in the JSON of the payload; any
      // other one has them in the headers
      std::string name = header(kErrorCodeHeader);
      if (name.empty()) {
        name = header(kExceptionTypeHeader);
      }
      std::string message = header(kErrorMessageHeader);
      if (message.empty()) {
        const std::string payload(GetEventPayloadAsString());
        message = string_member(
            nlohmann::json::parse(payload, nullptr, /*allow_exceptions=*/false),
            "message");
        if (message.empty()) {
          message = describe_unexpected_body(payload);
        }
      }
      fail(name, message);
    }
    // A message of another type is skipped, as the AWS SDK does
  }

  /// An attempt of the request starts. What the previous attempt has
  /// failed with does not count anymore: an error of a proxy, for one, which
  /// an HTTP client writes to the stream as well, is not a stream of events,
  /// and the decoder says so.
  void start_attempt() {
    if (delivered_) {
      // A request whose events have been given out is not repeated (see
      // `StreamedResponse`): another attempt would give them out once more
      fail("",
           "The stream of events was started again after a part of it had "
           "been read");
      return;
    }
    failure_.reset();
  }

  /// The error that ended the stream, if one did
  const std::optional<ServiceError>& failure() const { return failure_; }

  /// Whether an event has been given out
  bool delivered() const { return delivered_; }

 private:
  std::string header(const char* name) {
    const auto& headers = GetEventHeaders();
    const auto it = headers.find(name);
    if (it == headers.end()) {
      return {};
    }
    return std::string(it->second.GetEventHeaderValueAsString());
  }

  void fail(const std::string& name, const std::string& message) {
    failure_ = ServiceError{name, message, std::nullopt};
  }

  const BedrockTransport::EventHandler& on_event_;
  std::optional<ServiceError> failure_;
  bool delivered_ = false;
};

/// What an HTTP client writes a response to, when it writes the response as
/// it arrives instead of giving a stream to read it from. What is written and
/// flushed goes to the decoder, so an event is given out as soon as it has
/// arrived: an HTTP client of the AWS SDK flushes every piece of a response
/// to a request for events. It does not flush the body of an error of the
/// service, which stays here and is read back as it is. The beginning of what
/// has gone to the decoder is read back as well until an event is found in
/// it: an error that the client did not recognize, such as the one of a
/// proxy, is not a stream of events.
///
/// The stream of the AWS SDK for this (`EventDecoderStream`) gives back only
/// what the decoder has refused, and only what was flushed, so the body of
/// an error of the service is lost in it.
class EventStreamBuffer : public std::streambuf {
 public:
  EventStreamBuffer(Aws::Utils::Event::EventStreamDecoder& decoder,
                    const EventDispatcher& dispatcher)
      : decoder_(decoder), dispatcher_(dispatcher), buffer_(kEventBufferSize) {}

 protected:
  std::streamsize xsputn(const char* data, std::streamsize size) override {
    pending_.append(data, static_cast<size_t>(size));
    written_ += size;
    return size;
  }

  int_type overflow(int_type ch) override {
    if (!traits_type::eq_int_type(ch, traits_type::eof())) {
      pending_.push_back(traits_type::to_char_type(ch));
      ++written_;
    }
    return traits_type::not_eof(ch);
  }

  int sync() override {
    if (!dispatcher_.delivered() && kept_.size() < kMaxKeptBodySize) {
      kept_.append(pending_, 0, kMaxKeptBodySize - kept_.size());
    }

    // What comes after an error of the stream is not read
    char* piece = reinterpret_cast<char*>(buffer_.GetUnderlyingData());
    for (size_t pos = 0; pos < pending_.size() && !dispatcher_.failure();) {
      const size_t size = std::min(kEventBufferSize, pending_.size() - pos);
      std::memcpy(piece, pending_.data() + pos, size);
      decoder_.Pump(buffer_, size);
      pos += size;
    }
    pending_.clear();

    if (dispatcher_.delivered()) {
      kept_.clear();
    }
    return 0;
  }

  int_type underflow() override {
    if (gptr() == egptr() && !read_started_) {
      read_started_ = true;
      kept_ += pending_;
      pending_.clear();
      setg(kept_.data(), kept_.data(), kept_.data() + kept_.size());
    }
    return gptr() == egptr() ? traits_type::eof()
                             : traits_type::to_int_type(*gptr());
  }

  /// An HTTP client asks where it writes to: how much it has written
  pos_type seekoff(off_type offset,
                   std::ios_base::seekdir direction,
                   std::ios_base::openmode which) override {
    if (offset == 0 && direction == std::ios_base::cur &&
        which == std::ios_base::out) {
      return pos_type(written_);
    }
    return pos_type(off_type(-1));
  }

 private:
  Aws::Utils::Event::EventStreamDecoder& decoder_;
  const EventDispatcher& dispatcher_;
  Aws::Utils::ByteBuffer buffer_;
  std::string pending_;
  std::string kept_;
  off_type written_ = 0;
  bool read_started_ = false;
};

class EventStream : public Aws::IOStream, public StreamedResponse {
 public:
  EventStream(Aws::Utils::Event::EventStreamDecoder& decoder,
              const EventDispatcher& dispatcher)
      : Aws::IOStream(nullptr),
        dispatcher_(dispatcher),
        buffer_(decoder, dispatcher) {
    rdbuf(&buffer_);
  }

  bool part_is_taken() const override { return dispatcher_.delivered(); }

 private:
  const EventDispatcher& dispatcher_;
  EventStreamBuffer buffer_;
};

/// Reads a response stream and decodes it, giving out every event as soon as
/// it has arrived
void pump_events(Aws::IOStream& stream,
                 Aws::Utils::Event::EventStreamDecoder& decoder,
                 const EventDispatcher& dispatcher,
                 const BedrockTransport::ContinueHandler& should_continue) {
  Aws::Utils::ByteBuffer buffer(kEventBufferSize);
  char* data = reinterpret_cast<char*>(buffer.GetUnderlyingData());

  // `peek` waits for the next byte, and `readsome` takes what is already
  // there: a plain `read` would wait until the buffer is full, and an event
  // would be given out long after it has arrived.
  while (!dispatcher.failure() && should_continue() &&
         stream.peek() != std::char_traits<char>::eof()) {
    std::streamsize size =
        stream.readsome(data, static_cast<std::streamsize>(kEventBufferSize));
    if (size <= 0) {
      // The stream does not tell how much of it is there. The byte that
      // `peek` has seen is.
      stream.read(data, 1);
      size = stream.gcount();
      if (size <= 0) {
        break;
      }
    }
    decoder.Pump(buffer, static_cast<size_t>(size));
  }
}

/// What a request ended with, without the body of the response
TransportResponse to_response(const Aws::Client::StreamOutcome& outcome) {
  TransportResponse response;
  if (outcome.IsSuccess()) {
    const auto& result = outcome.GetResult();
    response.success = true;
    response.status = static_cast<int>(result.GetResponseCode());
    const auto& headers = result.GetHeaderValueCollection();
    if (const auto it = headers.find(kRequestIdHeader); it != headers.end()) {
      response.request_id = it->second;
    }
    return response;
  }

  const auto& error = outcome.GetError();
  // The code of a request that got no response is a negative one
  response.status = std::max(0, static_cast<int>(error.GetResponseCode()));
  response.error_name = error.GetExceptionName();
  response.error_message = error.GetMessage();
  response.retryable = error.ShouldRetry();
  response.request_id = error.GetRequestId();
  return response;
}

class AwsBedrockTransport : public BedrockTransport {
 public:
  AwsBedrockTransport(std::shared_ptr<AwsApiClient> client,
                      Aws::Http::URI endpoint)
      : client_(std::move(client)), endpoint_(std::move(endpoint)) {}

  TransportResponse send(const TransportRequest& request) override {
    const SerializedRequest aws_request(request.operation, request.body,
                                        kJsonContentType);
    auto outcome =
        client_->send(make_uri(request), aws_request,
                      request.method == TransportRequest::Method::kGet
                          ? Aws::Http::HttpMethod::HTTP_GET
                          : Aws::Http::HttpMethod::HTTP_POST);
    TransportResponse response = to_response(outcome);
    if (response.success) {
      response.body =
          read_body(outcome.GetResult().GetPayload().GetUnderlyingStream());
    }
    return response;
  }

  TransportResponse send_for_events(
      const TransportRequest& request,
      const EventHandler& on_event,
      const ContinueHandler& should_continue) override {
    // The response is destroyed before the decoder that its stream writes to
    EventDispatcher dispatcher(on_event);
    Aws::Utils::Event::EventStreamDecoder decoder(&dispatcher);

    SerializedRequest aws_request(request.operation, request.body,
                                  kJsonContentType,
                                  /*event_stream_response=*/true);
    // An HTTP client that writes the response as it arrives writes it to the
    // stream that the request gives it: this one decodes what is written to
    // it. A request that is repeated starts a new stream, and the decoder is
    // put to the start of a message: the previous attempt may have ended in
    // the middle of one.
    aws_request.SetResponseStreamFactory([&decoder, &dispatcher] {
      decoder.Reset();
      decoder.ResetEventStreamHandler(&dispatcher);
      dispatcher.start_attempt();
      return Aws::New<EventStream>(kAllocationTag, decoder, dispatcher);
    });
    aws_request.SetContinueRequestHandler(
        [&should_continue](const Aws::Http::HttpRequest*) {
          return should_continue();
        });

    auto outcome = client_->send(make_uri(request), aws_request,
                                 Aws::Http::HttpMethod::HTTP_POST);
    if (outcome.IsSuccess()) {
      Aws::IOStream& body =
          outcome.GetResult().GetPayload().GetUnderlyingStream();
      if (dynamic_cast<EventStream*>(&body) != nullptr) {
        // What the HTTP client has written and not flushed
        body.flush();
      } else {
        // An HTTP client of the application may instead return as soon as it
        // has the headers, with a stream of its own to read the body from.
        // Then the body is still to be read.
        pump_events(body, decoder, dispatcher, should_continue);
      }
    }

    TransportResponse response = to_response(outcome);
    if (response.success && dispatcher.failure()) {
      response.success = false;
      response.error_name = dispatcher.failure()->name;
      response.error_message = dispatcher.failure()->message;
    }
    return response;
  }

 private:
  Aws::Http::URI make_uri(const TransportRequest& request) const {
    Aws::Http::URI uri = endpoint_;
    // Everything but the unreserved characters of RFC 3986 is encoded, the
    // colon and the slash of a model identifier too. By default the AWS SDK
    // leaves the colon as it is and signs the path so: an HTTP client of the
    // application that encodes the path itself, with the colon, would then
    // send another path than the signed one, and the service would refuse
    // the signature.
    uri.SetRfc3986Encoded(true);
    for (const auto& segment : request.path) {
      uri.AddPathSegment(Aws::String(segment));
    }
    for (const auto& [name, value] : request.query) {
      uri.AddQueryStringParameter(name.c_str(), Aws::String(value));
    }
    return uri;
  }

  std::shared_ptr<AwsApiClient> client_;
  Aws::Http::URI endpoint_;
};

/// The endpoint of a service, by the endpoint rules that the AWS SDK has for
/// it: the endpoint that the configuration, the environment or the profile
/// sets, or the one of the Region (with its FIPS and dual-stack variants,
/// in the partition of the Region)
template <typename EndpointProvider, typename ServiceConfiguration>
Aws::Http::URI resolve_endpoint(
    const Aws::Client::ClientConfiguration& configuration) {
  EndpointProvider provider;
  provider.InitBuiltInParameters(ServiceConfiguration(configuration),
                                 kSigningName);
  const auto outcome = provider.ResolveEndpoint({});
  if (!outcome.IsSuccess()) {
    throw ConfigurationError("Cannot find the endpoint of Amazon Bedrock: " +
                             std::string(outcome.GetError().GetMessage()));
  }
  return outcome.GetResult().GetURI();
}

/// Makes the credentials that sign the requests, for the Region of the
/// transports. It is not called when the requests carry an API key.
using CredentialsProviderFactory =
    std::function<std::shared_ptr<Aws::Auth::AWSCredentialsProvider>(
        const std::string& region)>;

BedrockTransports make_transports_with(
    const BedrockConfig& config,
    const CredentialsProviderFactory& make_credentials) {
  ensure_aws_sdk_initialized(config);

  BedrockTransports transports;
  transports.region =
      config.region.empty() ? get_region_from_env() : config.region;
  if (transports.region.empty()) {
    throw ConfigurationError(
        "AWS region not configured. Set AWS_REGION environment variable or "
        "provide region in BedrockConfig.");
  }

  Aws::Client::ClientConfiguration control_plane_config(
      client_configuration_with_known_region());
  control_plane_config.region = transports.region;
  control_plane_config.connectTimeoutMs =
      static_cast<long>(config.security.connection_timeout.count() * 1000);
  control_plane_config.requestTimeoutMs =
      static_cast<long>(config.security.request_timeout.count() * 1000);
  // A redirect is not followed. Amazon Bedrock answers at the endpoint that
  // it is asked at, and an HTTP client that follows a redirect repeats the
  // request, with its API key or its signed headers and with the
  // conversation, at whatever address the answer names: another host, or a
  // connection without TLS, where the signer would not have sent the API key
  control_plane_config.followRedirects =
      Aws::Client::FollowRedirectsPolicy::NEVER;

  // `endpoint_override` is the endpoint of the runtime (a VPC endpoint, or a
  // local one in a test), not of the control plane that lists the models
  Aws::Client::ClientConfiguration runtime_config(control_plane_config);
  if (!config.endpoint_override.empty()) {
    runtime_config.endpointOverride = config.endpoint_override;
  }

  // One identity for both services: the API key of Bedrock, or credentials
  // to sign the requests with
  std::shared_ptr<Aws::Client::AWSAuthSigner> signer;
  if (uses_bedrock_api_key(config)) {
    SecureLogger::log_debug("Using the API key of Amazon Bedrock");
    signer = Aws::MakeShared<Aws::Client::AWSAuthBearerSigner>(
        kAllocationTag, make_api_key_provider());
  } else {
    signer = Aws::MakeShared<Aws::Client::AWSAuthV4Signer>(
        kAllocationTag, make_credentials(transports.region), kSigningName,
        Aws::Region::ComputeSignerRegion(Aws::String(transports.region)));
  }

  transports.runtime = std::make_shared<AwsBedrockTransport>(
      Aws::MakeShared<AwsApiClient>(kAllocationTag, runtime_config, signer,
                                    "Bedrock Runtime", parse_bedrock_error),
      resolve_endpoint<
          Aws::BedrockRuntime::Endpoint::BedrockRuntimeEndpointProvider,
          Aws::BedrockRuntime::BedrockRuntimeClientConfiguration>(
          runtime_config));
  transports.control_plane = std::make_shared<AwsBedrockTransport>(
      Aws::MakeShared<AwsApiClient>(kAllocationTag, control_plane_config,
                                    signer, "Bedrock", parse_bedrock_error),
      resolve_endpoint<Aws::Bedrock::Endpoint::BedrockEndpointProvider,
                       Aws::Bedrock::BedrockClientConfiguration>(
          control_plane_config));
  return transports;
}

}  // namespace

// The two functions below differ in where the credentials come from, and
// only the first one refers to the credential chain of the AWS SDK (through
// `make_credentials_provider`). Keep it so: the chain brings a lot of code
// with it, which an application that supplies the credentials should not
// have to link.

BedrockTransports make_transports(const BedrockConfig& config) {
  // A role, a web identity, a profile, or the default credential chain
  return make_transports_with(config, [&config](const std::string& region) {
    return make_credentials_provider(config, region);
  });
}

BedrockTransports make_transports(const BedrockConfig& config,
                                  AwsCredentialsSource credentials) {
  if (!credentials) {
    throw ConfigurationError(
        "The source of the AWS credentials of the application is empty");
  }
  // These tell the provider what identity to find, which it does not do
  // here. Ignoring them would sign the requests as someone else than asked.
  if (!config.profile.empty() || !config.role_arn.empty() ||
      !config.web_identity_token_file.empty()) {
    throw ConfigurationError(
        "`profile`, `role_arn` and `web_identity_token_file` of BedrockConfig "
        "cannot be used together with the credentials of the application");
  }
  return make_transports_with(config, [&credentials](const std::string&) {
    return make_application_credentials_provider(std::move(credentials));
  });
}

}  // namespace bedrock
}  // namespace ai
