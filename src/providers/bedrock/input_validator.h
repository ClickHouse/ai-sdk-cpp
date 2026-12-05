#pragma once

#include "ai/bedrock.h"  // For SecurityConfig
#include "ai/types/generate_options.h"
#include "ai/types/message.h"

#include <chrono>
#include <optional>
#include <string>

namespace ai {
namespace bedrock {

/// Validates all input parameters before making API calls
class InputValidator {
 public:
  /// Create validator with default security config
  InputValidator();

  /// Create validator with custom security config
  explicit InputValidator(const SecurityConfig& config);

  /// Validate GenerateOptions, returns error message if invalid
  /// @param options The options to validate
  /// @return std::nullopt if valid, error message string if invalid
  std::optional<std::string> validate(const GenerateOptions& options) const;

  /// Check that a model ID can be an identifier: it is not empty and has no
  /// whitespace, control or non-ASCII characters. The form is not checked:
  /// Bedrock says whether it has such a model, inference profile or ARN.
  /// @param model_id The model identifier to validate
  /// @return true if it can be sent to Bedrock
  bool is_valid_model_id(const std::string& model_id) const;

  /// Validate max_tokens is positive (the upper bound depends on the model and
  /// is checked by Bedrock)
  /// @param max_tokens The max_tokens value
  /// @return true if valid
  bool is_valid_max_tokens(int max_tokens) const;

  /// Validate prompt length against configured maximum
  /// @param prompt The prompt string
  /// @return true if within length limit
  bool is_valid_prompt_length(const std::string& prompt) const;

  /// Validate total message content length
  /// @param messages The messages to validate
  /// @return true if total content within limit
  bool is_valid_message_length(const Messages& messages) const;

  /// Get the current security configuration
  const SecurityConfig& config() const { return config_; }

 private:
  SecurityConfig config_;

  /// Calculate total content length across all messages
  size_t calculate_message_length(const Messages& messages) const;
};

}  // namespace bedrock
}  // namespace ai
