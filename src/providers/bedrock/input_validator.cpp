#include "input_validator.h"

#include <algorithm>
#include <sstream>

namespace ai {
namespace bedrock {

InputValidator::InputValidator() : config_() {}

InputValidator::InputValidator(const SecurityConfig& config)
    : config_(config) {}

std::optional<std::string> InputValidator::validate(
    const GenerateOptions& options) const {
  // Validate model ID
  if (options.model.empty()) {
    return "Model ID is required";
  }
  if (!is_valid_model_id(options.model)) {
    return "Invalid model ID format: " + options.model;
  }

  // Validate max_tokens if set
  if (options.max_tokens.has_value()) {
    if (!is_valid_max_tokens(options.max_tokens.value())) {
      return "Max tokens must be positive, got: " +
             std::to_string(options.max_tokens.value());
    }
  }

  // Validate prompt length
  if (!options.prompt.empty()) {
    if (!is_valid_prompt_length(options.prompt)) {
      return "Prompt exceeds maximum length of " +
             std::to_string(config_.max_prompt_length) + " characters";
    }
  }

  // Validate message content length
  if (!options.messages.empty()) {
    if (!is_valid_message_length(options.messages)) {
      return "Total message content exceeds maximum length of " +
             std::to_string(config_.max_message_length) + " characters";
    }
  }

  // Validate system prompt length
  if (!options.system.empty()) {
    if (options.system.length() > config_.max_prompt_length) {
      return "System prompt exceeds maximum length of " +
             std::to_string(config_.max_prompt_length) + " characters";
    }
  }

  // Must have a prompt or a non-system message: Bedrock takes system
  // messages separately, and a conversation cannot be empty
  const bool has_conversation_message =
      std::any_of(options.messages.begin(), options.messages.end(),
                  [](const Message& message) {
                    return message.role != kMessageRoleSystem;
                  });
  if (options.prompt.empty() && !has_conversation_message) {
    return "Either prompt or non-system messages must be provided";
  }

  return std::nullopt;  // Valid
}

bool InputValidator::is_valid_model_id(const std::string& model_id) const {
  // A model ID, the ID of an inference profile or an ARN: which of them
  // exist, and in which form, is for Bedrock to say. Only what cannot be an
  // identifier at all is refused here: an empty one, and one with whitespace,
  // control or non-ASCII characters.
  return !model_id.empty() &&
         std::all_of(model_id.begin(), model_id.end(),
                     [](unsigned char c) { return c > 0x20 && c < 0x7F; });
}

bool InputValidator::is_valid_max_tokens(int max_tokens) const {
  return max_tokens > 0;
}

bool InputValidator::is_valid_prompt_length(const std::string& prompt) const {
  return prompt.length() <= config_.max_prompt_length;
}

bool InputValidator::is_valid_message_length(const Messages& messages) const {
  return calculate_message_length(messages) <= config_.max_message_length;
}

size_t InputValidator::calculate_message_length(
    const Messages& messages) const {
  size_t total_length = 0;

  for (const auto& message : messages) {
    for (const auto& part : message.content) {
      if (const auto* text_part = std::get_if<TextContentPart>(&part)) {
        total_length += text_part->text.length();
      }
    }
  }

  return total_length;
}

}  // namespace bedrock
}  // namespace ai
