#pragma once

#include "ai/bedrock.h"

#include <memory>
#include <string>

#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/auth/bearer-token-provider/AWSBearerTokenProviderBase.h>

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

/// A credentials provider that asks the application for the credentials
/// every time the AWS SDK wants them. It never lets a request go without a
/// signature: no credentials from the application is an error.
std::shared_ptr<Aws::Auth::AWSCredentialsProvider>
make_application_credentials_provider(AwsCredentialsSource source);

/// Whether the requests carry the API key of Amazon Bedrock instead of a
/// signature: the `AWS_BEARER_TOKEN_BEDROCK` environment variable has one,
/// and the configuration names no identity of its own (a profile, a role or
/// a web identity token).
bool uses_bedrock_api_key(const BedrockConfig& config);

/// The API key of the `AWS_BEARER_TOKEN_BEDROCK` environment variable, to
/// send as a bearer token.
/// @throws ConfigurationError if the variable is not set
std::shared_ptr<Aws::Auth::AWSBearerTokenProviderBase> make_api_key_provider();

}  // namespace bedrock
}  // namespace ai
