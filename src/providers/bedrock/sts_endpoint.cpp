#include "sts_endpoint.h"

#include "ai/errors.h"
#include "bedrock_json.h"

#include <regex>

namespace ai {
namespace bedrock {

namespace {

/// The partition of a Region: the one that lists the Region, or else the one
/// whose Regions are named like it, or else `aws`. This is the order in which
/// the endpoint rules of AWS find it (`aws.partition`).
const nlohmann::json& find_partition(const nlohmann::json& partitions,
                                     const std::string& region) {
  for (const auto& partition : partitions) {
    if (json_member(partition, "regions").contains(region)) {
      return partition;
    }
  }
  for (const auto& partition : partitions) {
    const std::string pattern =
        json_string(json_member(partition, "regionRegex"));
    if (!pattern.empty() && std::regex_match(region, std::regex(pattern))) {
      return partition;
    }
  }
  for (const auto& partition : partitions) {
    if (json_string(json_member(partition, "id")) == "aws") {
      return partition;
    }
  }
  throw ConfigurationError("Cannot find the partition of AWS for the region " +
                           region);
}

}  // namespace

std::string make_sts_endpoint(const std::string& partitions,
                              const std::string& region,
                              bool use_fips,
                              bool use_dual_stack) {
  const auto json =
      nlohmann::json::parse(partitions, nullptr, /*allow_exceptions=*/false);
  const auto& outputs = json_member(
      find_partition(json_member(json, "partitions"), region), "outputs");
  const std::string name = json_string(json_member(outputs, "name"));
  const std::string dns_suffix = json_string(json_member(outputs, "dnsSuffix"));
  const std::string dual_stack_dns_suffix =
      json_string(json_member(outputs, "dualStackDnsSuffix"));
  if (dns_suffix.empty()) {
    throw ConfigurationError(
        "Cannot find the endpoint of AWS STS for the region " + region);
  }

  const bool has_fips = json_bool(json_member(outputs, "supportsFIPS"));
  const bool has_dual_stack =
      json_bool(json_member(outputs, "supportsDualStack")) &&
      !dual_stack_dns_suffix.empty();

  if (use_fips && use_dual_stack) {
    if (!has_fips || !has_dual_stack) {
      throw ConfigurationError(
          "FIPS and dual-stack endpoints are asked for, and AWS STS does not "
          "have one of them in the partition " +
          name);
    }
    return "https://sts-fips." + region + "." + dual_stack_dns_suffix;
  }
  if (use_fips) {
    if (!has_fips) {
      throw ConfigurationError(
          "A FIPS endpoint is asked for, and AWS STS does not have one in "
          "the partition " +
          name);
    }
    // In AWS GovCloud (US) the Regional endpoint is the FIPS one
    if (name == "aws-us-gov") {
      return "https://sts." + region + ".amazonaws.com";
    }
    return "https://sts-fips." + region + "." + dns_suffix;
  }
  if (use_dual_stack) {
    if (!has_dual_stack) {
      throw ConfigurationError(
          "A dual-stack endpoint is asked for, and AWS STS does not have one "
          "in the partition " +
          name);
    }
    return "https://sts." + region + "." + dual_stack_dns_suffix;
  }
  return "https://sts." + region + "." + dns_suffix;
}

}  // namespace bedrock
}  // namespace ai
