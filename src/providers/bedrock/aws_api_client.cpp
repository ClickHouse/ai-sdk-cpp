#include "aws_api_client.h"

#include <iterator>
#include <utility>

#include <aws/core/client/AWSErrorMarshaller.h>
#include <aws/core/client/CoreErrors.h>
#include <aws/core/http/HttpRequest.h>

namespace ai {
namespace bedrock {

namespace {

const char kAllocationTag[] = "BedrockApiClient";
const char kRequestIdHeader[] = "x-amzn-requestid";

// How much of an unexpected body is shown in an error
constexpr size_t kMaxShownBodyLength = 300;

}  // namespace

SerializedRequest::SerializedRequest(std::string name,
                                     std::string body,
                                     const char* content_type,
                                     bool event_stream_response)
    : name_(std::move(name)),
      body_(std::move(body)),
      content_type_(content_type),
      event_stream_response_(event_stream_response) {}

Aws::String SerializedRequest::SerializePayload() const {
  return Aws::String(body_);
}

Aws::Http::HeaderValueCollection SerializedRequest::GetHeaders() const {
  Aws::Http::HeaderValueCollection headers;
  if (!body_.empty()) {
    headers.emplace(Aws::Http::CONTENT_TYPE_HEADER, content_type_);
  }
  return headers;
}

const char* SerializedRequest::GetServiceRequestName() const {
  return name_.c_str();
}

bool SerializedRequest::HasEventStreamResponse() const {
  return event_stream_response_;
}

AwsApiClient::AwsApiClient(
    const Aws::Client::ClientConfiguration& configuration,
    const std::shared_ptr<Aws::Client::AWSAuthSigner>& signer,
    const char* service_name,
    ServiceErrorParser parse_error)
    // The marshaller is asked only for the errors that all the services
    // share (`FindErrorByName`): the body of an error is read by
    // `parse_error`.
    : Aws::Client::AWSClient(
          configuration,
          signer,
          Aws::MakeShared<Aws::Client::JsonErrorMarshaller>(kAllocationTag)),
      signer_name_(signer->GetName()),
      parse_error_(parse_error) {
  SetServiceClientName(service_name);
}

Aws::Client::StreamOutcome AwsApiClient::send(
    const Aws::Http::URI& uri,
    const Aws::AmazonWebServiceRequest& request,
    Aws::Http::HttpMethod method) const {
  return MakeRequestWithUnparsedResponse(uri, request, method,
                                         signer_name_.c_str());
}

Aws::Client::AWSError<Aws::Client::CoreErrors> AwsApiClient::BuildAWSError(
    const std::shared_ptr<Aws::Http::HttpResponse>& response) const {
  using Aws::Client::AWSError;
  using Aws::Client::CoreErrors;

  if (response->HasClientError()) {
    // There is no response, or not a whole one: the connection failed, or
    // the request was not sent at all
    const auto* streamed =
        dynamic_cast<const StreamedResponse*>(&response->GetResponseBody());
    const bool retryable =
        response->GetClientErrorType() == CoreErrors::NETWORK_CONNECTION &&
        !(streamed != nullptr && streamed->part_is_taken());
    AWSError<CoreErrors> error(response->GetClientErrorType(), "",
                               response->GetClientErrorMessage(), retryable);
    error.SetResponseCode(response->GetResponseCode());
    return error;
  }

  const auto code = response->GetResponseCode();
  // The body is read as a stream, to its end. It is not asked how long it
  // is: an HTTP client may give a stream that is only read from, which does
  // not answer that.
  const ServiceError parsed =
      parse_error_(read_body(response->GetResponseBody()), *response);

  AWSError<CoreErrors> error =
      GetErrorMarshaller()->FindErrorByName(parsed.name.c_str());
  if (error.GetErrorType() == CoreErrors::UNKNOWN) {
    const bool retryable =
        parsed.retryable.value_or(Aws::Http::IsRetryableHttpResponseCode(code));
    error = AWSError<CoreErrors>(CoreErrors::UNKNOWN, Aws::String(parsed.name),
                                 Aws::String(parsed.message), retryable);
  } else {
    error.SetExceptionName(Aws::String(parsed.name));
    error.SetMessage(Aws::String(parsed.message));
  }

  error.SetResponseHeaders(response->GetHeaders());
  error.SetResponseCode(code);
  if (response->HasHeader(kRequestIdHeader)) {
    error.SetRequestId(response->GetHeader(kRequestIdHeader));
  }
  return error;
}

std::string read_body(Aws::IOStream& stream) {
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

std::string describe_unexpected_body(const std::string& body) {
  if (body.empty()) {
    return "the response has no body";
  }
  if (body.size() <= kMaxShownBodyLength) {
    return body;
  }
  return body.substr(0, kMaxShownBodyLength) + "...";
}

}  // namespace bedrock
}  // namespace ai
