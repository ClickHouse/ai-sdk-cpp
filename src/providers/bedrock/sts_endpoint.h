#pragma once

#include <string>

namespace ai {
namespace bedrock {

/// The endpoint of AWS STS in a Region, the way the endpoint rules of the
/// service make it: the Regional endpoint, or its FIPS or dual-stack variant.
///
/// `partitions` is the JSON that describes the partitions of AWS, the one
/// that the AWS SDK has (`Aws::Endpoint::AWSPartitions`). It says which
/// partition a Region is in, the DNS suffixes of the partition, and which
/// variants of the endpoints it has.
///
/// Throws `ConfigurationError` when the partition does not have the variant
/// that is asked for.
std::string make_sts_endpoint(const std::string& partitions,
                              const std::string& region,
                              bool use_fips,
                              bool use_dual_stack);

}  // namespace bedrock
}  // namespace ai
