#include <basalt/utils/time_utils.hpp>

#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

TEST(TimeUtils, SelectsHalfOpenDurationRangeFromStartFrame) {
  const std::vector<int64_t> timestamps = {1000000000LL, 1100000000LL,
                                           1250000000LL, 1600000000LL};

  const basalt::TimestampRange range =
      basalt::selectTimestampRange(timestamps, 1, 0, 0.5);

  EXPECT_EQ(range.begin_index, 1U);
  EXPECT_EQ(range.end_index, 3U);
  EXPECT_EQ(range.start_t_ns, 1100000000LL);
  EXPECT_EQ(range.last_t_ns, 1250000000LL);
  EXPECT_EQ(range.deadline_t_ns, 1600000000LL);
  EXPECT_TRUE(range.duration_limited);
}

TEST(TimeUtils, UsesEarlierOfFrameAndDurationLimits) {
  const std::vector<int64_t> timestamps = {1000000000LL, 1100000000LL,
                                           1200000000LL, 1300000000LL};

  const basalt::TimestampRange frame_limited =
      basalt::selectTimestampRange(timestamps, 1, 1, 1.0);
  EXPECT_EQ(frame_limited.end_index, 2U);

  const basalt::TimestampRange duration_limited =
      basalt::selectTimestampRange(timestamps, 1, 10, 0.2);
  EXPECT_EQ(duration_limited.end_index, 3U);

  const basalt::TimestampRange dataset_limited =
      basalt::selectTimestampRange(timestamps, 1, 0, 10.0);
  EXPECT_EQ(dataset_limited.end_index, timestamps.size());
}

TEST(TimeUtils, ZeroDurationProcessesRemainingFrames) {
  const std::vector<int64_t> timestamps = {100, 200, 300};
  const basalt::TimestampRange range =
      basalt::selectTimestampRange(timestamps, 1, 0, 0.0);

  EXPECT_EQ(range.begin_index, 1U);
  EXPECT_EQ(range.end_index, 3U);
  EXPECT_FALSE(range.duration_limited);
}

TEST(TimeUtils, RejectsInvalidRanges) {
  const std::vector<int64_t> timestamps = {100, 200, 300};
  EXPECT_THROW(basalt::selectTimestampRange(timestamps, 3, 0, 0.0),
               std::out_of_range);
  EXPECT_THROW(basalt::selectTimestampRange(timestamps, 0, 0, -1.0),
               std::invalid_argument);
  EXPECT_THROW(basalt::selectTimestampRange(
                   timestamps, 0, 0, std::numeric_limits<double>::infinity()),
               std::invalid_argument);

  const std::vector<int64_t> near_limit = {std::numeric_limits<int64_t>::max() -
                                           1};
  EXPECT_THROW(basalt::selectTimestampRange(near_limit, 0, 0, 1.0),
               std::overflow_error);
}
