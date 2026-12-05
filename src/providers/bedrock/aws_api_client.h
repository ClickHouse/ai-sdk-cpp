#pragma once

#include <memory>
#include <optional>
#include <string>

#include <aws/core/AmazonSerializableWebServiceRequest.h>
#include <aws/core/client/AWSClient.h>
#include <aws/core/client/AWSError.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/http/HttpResponse.h>
#include <aws/core/http/HttpTypes.h>
#include <aws/core/http/URI.h>
#include <aws/core/utils/memory/stl/AWSStreamFwd.h>

namespace ai {
namespace bedrock {

/// What the body of a failed response says
struct ServiceError {
  /// The name that the service gives to the error; empty when it has none
  std::string name;
  std::string message;
  /// Set when the name alone tells whether the request can be repeated.
  /// Otherwise the errors that all the services of AWS share are told by the
  /// AWS SDK, and the rest by the HTTP status.
  std::optional<bool> retryable;
};

/// Reads an error out of the body of a failed response, in the format of the
/// service (JSON for Amazon Bedrock, XML for AWS STS)
using ServiceErrorParser =
    ServiceError (*)(const std::string& body,
                     const Aws::Http::HttpResponse& response);

/// What the stream of a response tells about itself when the response is
/// taken from it part by part, before the request ends
class StreamedResponse {
 public:
  virtual ~StreamedResponse() = default;

  /// Whether a part of the response has been taken. The request is then not
  /// repeated when it fails: its response would be taken once more from the
  /// start.
  virtual bool part_is_taken() const = 0;
};

/// A request whose body is already serialized
class SerializedRequest : public Aws::AmazonSerializableWebServiceRequest {
 public:
  /// @param name the name of the operation
  /// @param body the body, or an empty string for a request without one
  /// @param content_type the type of the body
  /// @param event_stream_response whether the response is a stream of events:
  ///        an HTTP client that writes the response as it arrives then
  ///        writes every part of it at once
  SerializedRequest(std::string name,
                    std::string body,
                    const char* content_type,
                    bool event_stream_response = false);

  Aws::String SerializePayload() const override;
  Aws::Http::HeaderValueCollection GetHeaders() const override;
  const char* GetServiceRequestName() const override;
  bool HasEventStreamResponse() const override;

 private:
  std::string name_;
  std::string body_;
  const char* content_type_;
  bool event_stream_response_;
};

/// A client of an AWS service made of the core of the AWS SDK for C++ alone.
///
/// The AWS SDK generates a client for every service, with a class for every
/// operation of the service and for every structure in its requests and
/// responses: hundreds of classes for Amazon Bedrock, of which the provider
/// needs four operations. What makes a request an AWS one is in the core,
/// and this client takes it from there: the HTTP client, the signature (or
/// the bearer token), the repeated attempts with their delays, the user
/// agent. The requests and the responses are the text that the caller makes
/// and reads.
class AwsApiClient : public Aws::Client::AWSClient {
 public:
  /// @param service_name the name of the service, for the user agent
  AwsApiClient(const Aws::Client::ClientConfiguration& configuration,
               const std::shared_ptr<Aws::Client::AWSAuthSigner>& signer,
               const char* service_name,
               ServiceErrorParser parse_error);

  /// Sends a request, repeating it as the retry strategy of the
  /// configuration says, and returns the response with its body not read
  Aws::Client::StreamOutcome send(const Aws::Http::URI& uri,
                                  const Aws::AmazonWebServiceRequest& request,
                                  Aws::Http::HttpMethod method) const;

 protected:
  Aws::Client::AWSError<Aws::Client::CoreErrors> BuildAWSError(
      const std::shared_ptr<Aws::Http::HttpResponse>& response) const override;

 private:
  std::string signer_name_;
  ServiceErrorParser parse_error_;
};

/// Everything that is left to read in a stream
std::string read_body(Aws::IOStream& stream);

/// The start of a body that is not what the service was expected to answer,
/// to show in an error
std::string describe_unexpected_body(const std::string& body);

}  // namespace bedrock
}  // namespace ai
