#include "credential_redactor.h"

#include <regex>

namespace ai {
namespace bedrock {

namespace {
// The patterns are built on first use, not before `main`: a program that
// links the provider and never logs does not pay for them.

// AWS Access Key ID pattern: AKIA followed by 16 alphanumeric characters
// Also matches ASIA (temporary credentials) and AIDA (IAM user IDs)
const std::regex& access_key_id_pattern() {
  static const std::regex pattern(R"((A[KS]IA|AIDA)[A-Z0-9]{16})");
  return pattern;
}

// AWS Secret Access Key in a credential context, like
// "SecretAccessKey": "..." or secret_access_key=...: a 40 character
// base64-like string alone would match too much
const std::regex& secret_key_in_context_pattern() {
  static const std::regex pattern(
      R"((secret[_-]?access[_-]?key|SecretAccessKey)\s*[=:"']\s*([A-Za-z0-9+/]{40}))",
      std::regex::icase);
  return pattern;
}

// AWS Session Token pattern: Long base64 string (typically 300+ chars)
// Session tokens start with specific patterns
const std::regex& session_token_pattern() {
  static const std::regex pattern(
      R"((FwoGZXIvYXdzE|IQoJb3JpZ2luX2Vj)[A-Za-z0-9+/=]{100,})");
  return pattern;
}

// AWS Account ID in ARN context: 12 digit number after arn:aws:...:
const std::regex& account_id_in_arn_pattern() {
  static const std::regex pattern(
      R"((arn:aws:[a-z0-9-]+:[a-z0-9-]*:)([0-9]{12})(:))");
  return pattern;
}

// AWS credentials in environment variable format
const std::regex& env_credential_pattern() {
  static const std::regex pattern(
      R"((AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|aws_secret_access_key|aws_session_token)\s*[=:]\s*([^\s'"]+))");
  return pattern;
}

}  // namespace

std::string CredentialRedactor::redact(const std::string& input) {
  if (input.empty()) {
    return input;
  }

  std::string result = input;

  // Order matters - redact more specific patterns first
  result = redact_session_token(result);
  result = redact_access_key_id(result);
  result = redact_secret_key(result);
  result = redact_account_id(result);

  // Redact credentials in environment variable format
  result = std::regex_replace(result, env_credential_pattern(),
                              "$1=" + std::string(kRedactedPlaceholder));

  return result;
}

bool CredentialRedactor::contains_sensitive_data(const std::string& input) {
  if (input.empty()) {
    return false;
  }

  // Check for any sensitive patterns
  if (std::regex_search(input, access_key_id_pattern())) {
    return true;
  }
  if (std::regex_search(input, session_token_pattern())) {
    return true;
  }
  if (std::regex_search(input, account_id_in_arn_pattern())) {
    return true;
  }
  if (std::regex_search(input, env_credential_pattern())) {
    return true;
  }

  // Secret key detection is more heuristic, so we're conservative here
  // Only flag if it looks like it's in a credential context
  return false;
}

std::string CredentialRedactor::redact_access_key_id(const std::string& input) {
  return std::regex_replace(input, access_key_id_pattern(),
                            kRedactedPlaceholder);
}

std::string CredentialRedactor::redact_secret_key(const std::string& input) {
  // Be more conservative with secret key detection to avoid false positives
  // Only redact if it appears to be in a credential context
  return std::regex_replace(input, secret_key_in_context_pattern(),
                            "$1" + std::string(kRedactedPlaceholder));
}

std::string CredentialRedactor::redact_session_token(const std::string& input) {
  return std::regex_replace(input, session_token_pattern(),
                            kRedactedPlaceholder);
}

std::string CredentialRedactor::redact_account_id(const std::string& input) {
  // Only redact account IDs in ARN context to avoid false positives
  return std::regex_replace(input, account_id_in_arn_pattern(),
                            "$1" + std::string(kRedactedPlaceholder) + "$3");
}

}  // namespace bedrock
}  // namespace ai
