#pragma once

#include "ai/bedrock.h"

#include <aws/core/client/ClientConfiguration.h>

namespace ai {
namespace bedrock {

/// Initializes the AWS SDK for C++ once per process, unless the application
/// does it (`BedrockConfig::aws_sdk_initialized_by_application`).
///
/// The SDK does not support `Aws::InitAPI` after `Aws::ShutdownAPI`, and
/// calling `Aws::ShutdownAPI` from a static destructor races with other static
/// objects (and with streams that may still be running on background
/// threads). So the SDK is initialized on first use and is never shut down:
/// its resources are released by the operating system at process exit.
void ensure_aws_sdk_initialized(const BedrockConfig& config);

/// The initial values of a client configuration whose Region the caller sets.
///
/// The default constructor of the configuration asks the EC2 instance
/// metadata service for the Region when neither the environment nor the
/// profile names one: a network request, made every time a client is
/// created, for a value that is overwritten. This does not change where the
/// credentials are looked for: the credential chain is made separately, and
/// still uses the role of the instance.
Aws::Client::ClientConfigurationInitValues
client_configuration_with_known_region();

}  // namespace bedrock
}  // namespace ai
