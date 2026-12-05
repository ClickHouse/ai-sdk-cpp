#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace ai {
namespace bedrock {

/// Reading what a service has answered, where nothing is taken for granted:
/// a member that is missing, or is of another type, reads as an empty value.

/// A member of a JSON object, or null if the value is not an object or has
/// no such member
inline const nlohmann::json& json_member(const nlohmann::json& json,
                                         const char* name) {
  static const nlohmann::json null_value;
  if (!json.is_object()) {
    return null_value;
  }
  const auto it = json.find(name);
  return it == json.end() ? null_value : *it;
}

inline std::string json_string(const nlohmann::json& json) {
  return json.is_string() ? json.get<std::string>() : std::string();
}

inline int json_int(const nlohmann::json& json) {
  return json.is_number_integer() ? json.get<int>() : 0;
}

inline bool json_bool(const nlohmann::json& json) {
  return json.is_boolean() && json.get<bool>();
}

}  // namespace bedrock
}  // namespace ai
