#pragma once

#include "ai/types/client.h"
#include "ai/types/embedding_options.h"
#include "ai/types/generate_options.h"
#include "ai/types/stream_options.h"
#include "ai/types/stream_result.h"
#include "bedrock_transport.h"

#include <memory>
#include <string>
#include <vector>

// Forward declaration for BedrockConfig
namespace ai {
namespace bedrock {
struct BedrockConfig;
}
}  // namespace ai

namespace ai {
namespace bedrock {

/// Bedrock client implementation
/// Unlike OpenAI/Anthropic providers, this does not extend BaseProviderClient
/// because its requests go through the AWS SDK rather than through httplib.
class BedrockClient : public Client {
 public:
  /// @param transports the services of Bedrock to send the requests to
  ///        (`make_transports` for the ones over the AWS SDK)
  BedrockClient(const BedrockConfig& config, BedrockTransports transports);
  ~BedrockClient();

  // Non-copyable, non-movable due to PImpl
  BedrockClient(const BedrockClient&) = delete;
  BedrockClient& operator=(const BedrockClient&) = delete;
  BedrockClient(BedrockClient&&) = delete;
  BedrockClient& operator=(BedrockClient&&) = delete;

  // Client interface
  GenerateResult generate_text(const GenerateOptions& options) override;
  EmbeddingResult embeddings(const EmbeddingOptions& options) override;
  StreamResult stream_text(const StreamOptions& options) override;

  bool is_valid() const override;
  std::string provider_name() const override;
  std::vector<std::string> supported_models() const override;
  bool supports_model(const std::string& model_name) const override;
  ModelListResult list_models() override;
  std::string config_info() const override;
  std::string default_model() const override;

 private:
  GenerateResult generate_text_single_step(const GenerateOptions& options);

  struct Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace bedrock
}  // namespace ai
