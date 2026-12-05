// The endpoint of AWS STS, as the endpoint rules of the service make it

#include <gtest/gtest.h>

#ifdef AI_SDK_HAS_BEDROCK

#include "ai/errors.h"
#include "providers/bedrock/sts_endpoint.h"

#include <string>

namespace ai {
namespace bedrock {
namespace {

// A few partitions, in the format of the partitions of the AWS SDK. The last
// one is made up: a partition without the variants of the endpoints.
const char kPartitions[] = R"({
  "partitions": [
    {
      "id": "aws",
      "outputs": {
        "dnsSuffix": "amazonaws.com",
        "dualStackDnsSuffix": "api.aws",
        "name": "aws",
        "supportsDualStack": true,
        "supportsFIPS": true
      },
      "regionRegex": "^(us|eu|ap|sa|ca|me|af|il|mx)\\-\\w+\\-\\d+$",
      "regions": {"us-east-1": {}, "eu-west-1": {}}
    },
    {
      "id": "aws-cn",
      "outputs": {
        "dnsSuffix": "amazonaws.com.cn",
        "dualStackDnsSuffix": "api.amazonwebservices.com.cn",
        "name": "aws-cn",
        "supportsDualStack": true,
        "supportsFIPS": true
      },
      "regionRegex": "^cn\\-\\w+\\-\\d+$",
      "regions": {"cn-north-1": {}}
    },
    {
      "id": "aws-us-gov",
      "outputs": {
        "dnsSuffix": "amazonaws.com",
        "dualStackDnsSuffix": "api.aws",
        "name": "aws-us-gov",
        "supportsDualStack": true,
        "supportsFIPS": true
      },
      "regionRegex": "^us\\-gov\\-\\w+\\-\\d+$",
      "regions": {"us-gov-west-1": {}}
    },
    {
      "id": "plain",
      "outputs": {
        "dnsSuffix": "plain.example",
        "name": "plain",
        "supportsDualStack": false,
        "supportsFIPS": false
      },
      "regionRegex": "^plain\\-\\w+\\-\\d+$",
      "regions": {}
    }
  ]
})";

std::string endpoint(const std::string& region,
                     bool use_fips = false,
                     bool use_dual_stack = false) {
  return make_sts_endpoint(kPartitions, region, use_fips, use_dual_stack);
}

TEST(BedrockStsEndpointTest, RegionalEndpoint) {
  EXPECT_EQ(endpoint("us-east-1"), "https://sts.us-east-1.amazonaws.com");
  EXPECT_EQ(endpoint("cn-north-1"), "https://sts.cn-north-1.amazonaws.com.cn");
  EXPECT_EQ(endpoint("us-gov-west-1"),
            "https://sts.us-gov-west-1.amazonaws.com");
}

// A Region that no partition lists is of the partition whose Regions are
// named like it, and of `aws` when there is none
TEST(BedrockStsEndpointTest, RegionThatIsNotListed) {
  EXPECT_EQ(endpoint("cn-northwest-1"),
            "https://sts.cn-northwest-1.amazonaws.com.cn");
  EXPECT_EQ(endpoint("us-gov-east-1"),
            "https://sts.us-gov-east-1.amazonaws.com");
  EXPECT_EQ(endpoint("plain-north-1"),
            "https://sts.plain-north-1.plain.example");
  EXPECT_EQ(endpoint("somewhere"), "https://sts.somewhere.amazonaws.com");
}

TEST(BedrockStsEndpointTest, FipsEndpoint) {
  EXPECT_EQ(endpoint("us-east-1", /*use_fips=*/true),
            "https://sts-fips.us-east-1.amazonaws.com");
  EXPECT_EQ(endpoint("cn-north-1", /*use_fips=*/true),
            "https://sts-fips.cn-north-1.amazonaws.com.cn");
  // In AWS GovCloud (US) the Regional endpoint is the FIPS one
  EXPECT_EQ(endpoint("us-gov-west-1", /*use_fips=*/true),
            "https://sts.us-gov-west-1.amazonaws.com");
}

TEST(BedrockStsEndpointTest, DualStackEndpoint) {
  EXPECT_EQ(endpoint("eu-west-1", /*use_fips=*/false, /*use_dual_stack=*/true),
            "https://sts.eu-west-1.api.aws");
  EXPECT_EQ(endpoint("eu-west-1", /*use_fips=*/true, /*use_dual_stack=*/true),
            "https://sts-fips.eu-west-1.api.aws");
}

// A variant that the partition does not have is not replaced with the
// Regional endpoint silently
TEST(BedrockStsEndpointTest, VariantThatThePartitionDoesNotHave) {
  EXPECT_THROW(endpoint("plain-north-1", /*use_fips=*/true),
               ConfigurationError);
  EXPECT_THROW(
      endpoint("plain-north-1", /*use_fips=*/false, /*use_dual_stack=*/true),
      ConfigurationError);
  EXPECT_THROW(
      endpoint("plain-north-1", /*use_fips=*/true, /*use_dual_stack=*/true),
      ConfigurationError);
}

TEST(BedrockStsEndpointTest, PartitionsThatCannotBeRead) {
  EXPECT_THROW(make_sts_endpoint("not JSON", "us-east-1", false, false),
               ConfigurationError);
  EXPECT_THROW(make_sts_endpoint("{}", "us-east-1", false, false),
               ConfigurationError);
}

}  // namespace
}  // namespace bedrock
}  // namespace ai

#else  // AI_SDK_HAS_BEDROCK

// Placeholder test when Bedrock is not enabled
TEST(BedrockStsEndpointTest, BedrockNotEnabled) {
  GTEST_SKIP() << "Bedrock support not enabled";
}

#endif  // AI_SDK_HAS_BEDROCK
