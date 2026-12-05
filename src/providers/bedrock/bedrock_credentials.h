#pragma once

#include "ai/bedrock.h"

#include <memory>
#include <string>

// The header of a client brings the auth scheme types: their own headers
// do not include what they need.
#include <aws/bedrock-runtime/BedrockRuntimeClient.h>
#include <aws/core/auth/AWSCredentialsProvider.h>

namespace ai {
namespace bedrock {

/// Region from `AWS_REGION`, else `AWS_DEFAULT_REGION`, else empty
std::string get_region_from_env();

/// Credentials provider for a Bedrock configuration: web identity (with
/// `role_arn`), STS AssumeRole (`role_arn`), the configured profile, or the
/// default credential chain. Assumed-role credentials are refreshed before
/// they expire.
/// @throws ConfigurationError if the configuration is invalid or the role
///         cannot be assumed
std::shared_ptr<Aws::Auth::AWSCredentialsProvider> make_credentials_provider(
    const BedrockConfig& config,
    const std::string& region);

/// Whether the requests carry the API key of Amazon Bedrock instead of a
/// signature: the `AWS_BEARER_TOKEN_BEDROCK` environment variable has one,
/// and the configuration names no identity of its own (a profile, a role or
/// a web identity token).
bool uses_bedrock_api_key(const BedrockConfig& config);

/// The ways to authorize a request that a client of Bedrock is constructed
/// with: the type that its generated constructor takes.
using BedrockAuthSchemes = Aws::UnorderedMap<
    Aws::String,
    Aws::Crt::Variant<smithy::SigV4AuthScheme, smithy::BearerTokenAuthScheme>>;

/// The API key of the `AWS_BEARER_TOKEN_BEDROCK` environment variable, sent
/// as a bearer token, as the only way to authorize the requests of a client.
///
/// An AWS client that is constructed with a credentials provider signs with
/// it and has no other way to authorize a request. One that is constructed
/// from the configuration of the service alone knows the API key, but it
/// also makes the default credential chain of that configuration and looks
/// for a token of IAM Identity Center first. So the client is given the one
/// scheme it is to use.
/// @param service_name the signing name of the service (`GetServiceName` of
///        the client)
/// @throws ConfigurationError if the variable is not set
BedrockAuthSchemes make_api_key_auth_schemes(const char* service_name,
                                             const std::string& region);

}  // namespace bedrock
}  // namespace ai
