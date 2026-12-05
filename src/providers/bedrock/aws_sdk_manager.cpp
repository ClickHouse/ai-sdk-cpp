#include "aws_sdk_manager.h"

#include "secure_logger.h"

#include <mutex>

#include <aws/core/Aws.h>

namespace ai {
namespace bedrock {

void ensure_aws_sdk_initialized(const BedrockConfig& config) {
  if (config.aws_sdk_initialized_by_application) {
    return;
  }

  static std::once_flag once;
  std::call_once(once, [] {
    // Intentionally leaked: see the comment in the header.
    auto* options = new Aws::SDKOptions();
    Aws::InitAPI(*options);
    SecureLogger::log_debug("AWS SDK initialized");
  });
}

Aws::Client::ClientConfigurationInitValues
client_configuration_with_known_region() {
  Aws::Client::ClientConfigurationInitValues init_values;
  init_values.shouldDisableIMDS = true;
  return init_values;
}

}  // namespace bedrock
}  // namespace ai
