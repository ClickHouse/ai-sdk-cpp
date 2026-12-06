#include "bedrock_request_mapper.h"

#include "ai/logger.h"

#include <algorithm>
#include <array>
#include <string_view>

namespace ai {
namespace bedrock {

namespace {

// Claude models that reject `temperature` and `top_p`, as first-party model ID
// prefixes. Mirrors `kSamplingRejectingModelPrefixes` in
// `anthropic_request_builder.cpp`, plus Claude Haiku 5.
constexpr std::array<std::string_view, 6> kSamplingRejectingClaudePrefixes = {
    "claude-opus-5",  "claude-opus-4-8", "claude-opus-4-7",
    "claude-fable-5", "claude-sonnet-5", "claude-haiku-5"};

constexpr std::string_view kAnthropicModelPrefix = "anthropic.";

constexpr const char* kRoleUser = "user";
constexpr const char* kRoleAssistant = "assistant";

bool messages_use_tools(const Messages& messages) {
  return std::any_of(messages.begin(), messages.end(), [](const Message& m) {
    return m.has_tool_calls() || m.has_tool_results();
  });
}

nlohmann::json text_block(const std::string& text) {
  return nlohmann::json{{"text", text}};
}

bool is_tool_result(const nlohmann::json& content_block) {
  return content_block.contains("toolResult");
}

}  // namespace

bool BedrockRequestMapper::rejects_sampling_parameters(
    const std::string& model_id) {
  // Bedrock IDs look like `anthropic.claude-opus-5-5`, optionally with a
  // cross-region prefix (`us.`, `global.`) or inside an inference profile ARN.
  const auto pos =
      model_id.find(std::string(kAnthropicModelPrefix) + "claude-");
  if (pos == std::string::npos) {
    return false;
  }
  const std::string_view first_party_id =
      std::string_view(model_id).substr(pos + kAnthropicModelPrefix.size());
  return std::any_of(kSamplingRejectingClaudePrefixes.begin(),
                     kSamplingRejectingClaudePrefixes.end(),
                     [&](std::string_view prefix) {
                       return first_party_id.starts_with(prefix);
                     });
}

std::string BedrockRequestMapper::serialize(const nlohmann::json& body) {
  return body.dump(-1, ' ', /*ensure_ascii=*/false,
                   nlohmann::json::error_handler_t::replace);
}

nlohmann::json BedrockRequestMapper::map_to_converse_body(
    const GenerateOptions& options) const {
  nlohmann::json body = nlohmann::json::object();

  // Bedrock takes system prompts separately from the conversation: the
  // `system` option and every system message become system content blocks.
  nlohmann::json system = nlohmann::json::array();
  if (!options.system.empty()) {
    system.push_back(text_block(options.system));
  }
  for (const auto& message : options.messages) {
    if (message.role == kMessageRoleSystem) {
      const std::string text = message.get_text();
      if (!text.empty()) {
        system.push_back(text_block(text));
      }
    }
  }
  if (!system.empty()) {
    body["system"] = std::move(system);
  }

  // The conversation: the non-system messages, or the prompt if there are
  // none (e.g. only system messages were given)
  nlohmann::json messages = convert_messages(options.messages);
  if (messages.empty() && !options.prompt.empty()) {
    messages.push_back(
        {{"role", kRoleUser},
         {"content", nlohmann::json::array({text_block(options.prompt)})}});
  }
  body["messages"] = std::move(messages);

  nlohmann::json inference_config = build_inference_config(options);
  if (!inference_config.empty()) {
    body["inferenceConfig"] = std::move(inference_config);
  }

  if (auto tool_config = build_tool_config(options)) {
    body["toolConfig"] = std::move(*tool_config);
  }

  return body;
}

nlohmann::json BedrockRequestMapper::convert_messages(
    const Messages& messages) const {
  nlohmann::json bedrock_messages = nlohmann::json::array();

  for (const auto& message : messages) {
    // System messages are sent as system content blocks (see
    // map_to_converse_body)
    if (message.role == kMessageRoleSystem) {
      continue;
    }
    auto converted = convert_message(message);
    if (!converted) {
      continue;
    }
    // Converse requires alternating roles; dropping system (or empty)
    // messages can leave two turns of the same role next to each other, so
    // merge such turns (as the Anthropic API does itself). In a merged turn
    // the tool results go first: Claude requires `tool_result` blocks to
    // come before any other content of the user turn that answers the tool
    // calls (text may follow them).
    if (!bedrock_messages.empty() &&
        bedrock_messages.back()["role"] == (*converted)["role"]) {
      auto& previous = bedrock_messages.back();
      nlohmann::json merged = nlohmann::json::array();
      for (const bool tool_results : {true, false}) {
        for (const auto* turn : {&previous, &*converted}) {
          for (const auto& block : (*turn)["content"]) {
            if (is_tool_result(block) == tool_results) {
              merged.push_back(block);
            }
          }
        }
      }
      previous["content"] = std::move(merged);
    } else {
      bedrock_messages.push_back(std::move(*converted));
    }
  }

  return bedrock_messages;
}

std::optional<nlohmann::json> BedrockRequestMapper::convert_message(
    const Message& message) const {
  nlohmann::json content = nlohmann::json::array();

  for (const auto& part : message.content) {
    if (const auto* text_part = std::get_if<TextContentPart>(&part)) {
      if (text_part->text.empty()) {
        continue;  // Bedrock rejects empty text blocks
      }
      content.push_back(text_block(text_part->text));
    } else if (const auto* tool_call =
                   std::get_if<ToolCallContentPart>(&part)) {
      content.push_back({{"toolUse",
                          {{"toolUseId", tool_call->id},
                           {"name", tool_call->tool_name},
                           {"input", tool_call->arguments.is_null()
                                         ? nlohmann::json::object()
                                         : tool_call->arguments}}}});
    } else if (const auto* tool_result =
                   std::get_if<ToolResultContentPart>(&part)) {
      nlohmann::json result_content;
      // Bedrock accepts only JSON objects as `json` tool results
      if (tool_result->result.is_object()) {
        result_content = {{"json", tool_result->result}};
      } else if (tool_result->result.is_string()) {
        result_content = text_block(tool_result->result.get<std::string>());
      } else {
        result_content = text_block(serialize(tool_result->result));
      }

      content.push_back(
          {{"toolResult",
            {{"toolUseId", tool_result->tool_call_id},
             {"content", nlohmann::json::array({std::move(result_content)})},
             {"status", tool_result->is_error ? "error" : "success"}}}});
    } else if (const auto* provider_part =
                   std::get_if<ProviderContentPart>(&part)) {
      // A block of reasoning that Converse gave in this turn. It goes back as
      // it came, signature included, and in its place: before the tool
      // calls that it led to. The part of another provider is not for
      // Converse.
      if (provider_part->provider == kBedrockProviderName &&
          provider_part->data.is_object() &&
          provider_part->data.contains("reasoningContent")) {
        content.push_back(provider_part->data);
      }
    }
  }

  if (content.empty()) {
    return std::nullopt;  // Bedrock rejects messages without content
  }

  // Bedrock expects tool results in user messages
  const bool assistant =
      message.role == kMessageRoleAssistant && !message.has_tool_results();
  return nlohmann::json{{"role", assistant ? kRoleAssistant : kRoleUser},
                        {"content", std::move(content)}};
}

nlohmann::json BedrockRequestMapper::build_inference_config(
    const GenerateOptions& options) const {
  nlohmann::json config = nlohmann::json::object();

  if (options.max_tokens.has_value()) {
    config["maxTokens"] = options.max_tokens.value();
  }

  const bool drop_sampling = rejects_sampling_parameters(options.model);
  const auto set_sampling = [&](const char* name, const char* member,
                                const std::optional<double>& value) {
    if (!value) {
      return;
    }
    if (drop_sampling) {
      ai::logger::log_warn(
          "Ignoring {} for {} because the model does not support sampling "
          "parameters",
          name, options.model);
      return;
    }
    config[member] = *value;
  };
  set_sampling("temperature", "temperature", options.temperature);
  set_sampling("top_p", "topP", options.top_p);

  return config;
}

std::optional<nlohmann::json> BedrockRequestMapper::build_tool_config(
    const GenerateOptions& options) const {
  if (!options.has_tools()) {
    return std::nullopt;
  }

  // Converse has no "none" tool choice. Omit the tools, unless the
  // conversation already contains tool calls: Bedrock requires a tool
  // configuration for requests with `toolUse` / `toolResult` blocks.
  const bool tools_disabled = options.tool_choice.type == ToolChoiceType::kNone;
  if (tools_disabled && !messages_use_tools(options.messages)) {
    return std::nullopt;
  }

  nlohmann::json tools = nlohmann::json::array();
  for (const auto& tool_name : options.get_active_tool_names()) {
    const auto it = options.tools.find(tool_name);
    if (it == options.tools.end()) {
      continue;
    }

    nlohmann::json spec = {{"name", tool_name},
                           {"inputSchema",
                            {{"json", it->second.parameters_schema.is_null()
                                          ? nlohmann::json{{"type", "object"}}
                                          : it->second.parameters_schema}}}};
    if (!it->second.description.empty()) {
      spec["description"] = it->second.description;
    }
    tools.push_back({{"toolSpec", std::move(spec)}});
  }

  if (tools.empty()) {
    return std::nullopt;
  }

  nlohmann::json tool_config = {{"tools", std::move(tools)}};
  switch (options.tool_choice.type) {
    case ToolChoiceType::kRequired:
      tool_config["toolChoice"] = {{"any", nlohmann::json::object()}};
      break;
    case ToolChoiceType::kSpecific:
      if (options.tool_choice.tool_name) {
        tool_config["toolChoice"] = {
            {"tool", {{"name", *options.tool_choice.tool_name}}}};
      }
      break;
    case ToolChoiceType::kAuto:
      tool_config["toolChoice"] = {{"auto", nlohmann::json::object()}};
      break;
    case ToolChoiceType::kNone:
      ai::logger::log_warn(
          "Bedrock Converse has no \"none\" tool choice; sending the tools "
          "because the conversation contains tool calls");
      break;
  }

  return tool_config;
}

}  // namespace bedrock
}  // namespace ai
