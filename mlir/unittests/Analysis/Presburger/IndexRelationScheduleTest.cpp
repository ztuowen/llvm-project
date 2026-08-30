//===- IndexRelationScheduleTest.cpp --------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/Presburger/IndexRelationSchedule.h"
#include "Parser.h"
#include <gtest/gtest.h>

using namespace mlir;
using namespace presburger;

static PresburgerRelation relation(StringRef text, unsigned numDomain) {
  return parsePresburgerRelationFromPresburgerSet({text}, numDomain);
}

static SmallVector<int64_t> getStaticShapeExtents(const DenseShape &shape) {
  SmallVector<int64_t> extents;
  for (const DenseAxisBounds &axis : shape.axes) {
    EXPECT_TRUE(axis.lowerInclusive.isConstant());
    EXPECT_TRUE(axis.upperExclusive.isConstant());
    extents.push_back(axis.upperExclusive.constant -
                      axis.lowerInclusive.constant);
  }
  return extents;
}

TEST(IndexRelationScheduleTest, SynthesizesWindowCropAndTemporalSlice) {
  // (t, i) -> (p, k), with i = 8t + 2p + k + 5.
  PresburgerRelation access =
      relation("(t, i, p, k) : (t >= 0, 3 - t >= 0, i >= 0, 99 - i >= 0, "
               "p >= 0, 3 - p >= 0, k >= 0, 2 - k >= 0, "
               "i - 8 * t - 2 * p - k - 5 == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule);
  const TransformationSchedule &schedule = *result.schedule;
  EXPECT_TRUE(verifyIndexRelationSchedule(schedule));
  EXPECT_FALSE(schedule.crop);
  ASSERT_TRUE(schedule.temporalSlice);
  ASSERT_EQ(schedule.temporalSlice->origins.size(), 2u);
  EXPECT_EQ(schedule.temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({4}));
  EXPECT_EQ(schedule.temporalSlice->origins[1].coefficients,
            SmallVector<int64_t>({0}));
  EXPECT_EQ(schedule.temporalSlice->origins[0].constant, 0);
  EXPECT_EQ(schedule.temporalSlice->origins[1].constant, 5);
  ASSERT_TRUE(schedule.window);
  EXPECT_EQ(schedule.window->outputToInput[0], SmallVector<int64_t>({2, 1}));
  ASSERT_EQ(schedule.localInputCarrier.shape.axes.size(), 1u);
  EXPECT_EQ(schedule.localInputCarrier.shape.axes[0].upperExclusive.constant,
            9);
  EXPECT_FALSE(
      schedule.localInputCarrier.axesMayContainUnobservedElements.any());
  EXPECT_EQ(schedule.proofStages.size(), 4u);
  EXPECT_EQ(schedule.cost.getOperationCount(), 2u);
}

TEST(IndexRelationScheduleTest, KeepsNonintegralConstantCrop) {
  // The temporal origin 2*t factors through the stride-2 window, but the
  // constant offset 1 does not.
  PresburgerRelation access =
      relation("(t, i, p) : (t >= 0, 1 - t >= 0, i >= 0, 5 - i >= 0, "
               "p >= 0, 1 - p >= 0, i - 2 * t - 2 * p - 1 == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->temporalSlice);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({1}));
  ASSERT_TRUE(result.schedule->crop);
  EXPECT_EQ(result.schedule->crop->offsets, SmallVector<int64_t>({1}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, KeepsCropVectorWhenOnlyOneAxisIsIntegral) {
  // The dynamic origin [2*t, 3*t] factors through diag(2, 3). Although the
  // second constant offset is individually representable, the complete crop
  // vector [1, 3] is not, so neither component is moved into the slice.
  PresburgerRelation access =
      relation("(t, x, y, p, q) : (t >= 0, 1 - t >= 0, x >= 0, 7 - x >= 0, "
               "y >= 0, 10 - y >= 0, p >= 0, 1 - p >= 0, "
               "q >= 0, 1 - q >= 0, x - 2 * t - 2 * p - 1 == 0, "
               "y - 3 * t - 3 * q - 3 == 0)",
               3);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->temporalSlice);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].constant, 0);
  EXPECT_EQ(result.schedule->temporalSlice->origins[1].constant, 0);
  ASSERT_TRUE(result.schedule->crop);
  EXPECT_EQ(result.schedule->crop->offsets, SmallVector<int64_t>({1, 3}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, FoldsConstantLogicalLowerBoundIntoCrop) {
  PresburgerRelation access =
      relation("(i, o) : (i >= 0, 15 - i >= 0, o - 5 >= 0, 7 - o >= 0, "
               "i - o - 2 == 0)",
               1);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->crop);
  EXPECT_EQ(result.schedule->crop->offsets, SmallVector<int64_t>({7}));
  EXPECT_FALSE(result.schedule->temporalSlice);
  EXPECT_EQ(result.schedule->localOutputShape.axes[0].upperExclusive.constant,
            3);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, KeepsSymbolicLogicalLowerBoundAsSlice) {
  PresburgerRelation access =
      relation("(i, o)[S] : (S >= 0, 10 - S >= 0, i >= 0, 15 - i >= 0, "
               "o - S >= 0, S + 3 - o >= 0, i - o == 0)",
               1);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_FALSE(result.schedule->crop);
  ASSERT_TRUE(result.schedule->temporalSlice);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_EQ(result.schedule->localOutputShape.axes[0].upperExclusive.constant,
            4);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, SynthesizesTranspose) {
  PresburgerRelation access =
      relation("(i, j, x, y) : (i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "x >= 0, 2 - x >= 0, y >= 0, 1 - y >= 0, "
               "i - y == 0, j - x == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->transpose);
  EXPECT_EQ(result.schedule->transpose->resultToSource,
            SmallVector<unsigned>({1, 0}));
  EXPECT_FALSE(result.schedule->window);
  EXPECT_EQ(result.schedule->cost.getOperationCount(), 1u);
}

TEST(IndexRelationScheduleTest, WindowAbsorbsRedundantTranspose) {
  PresburgerRelation access =
      relation("(x, y, i, j) : (x >= 0, 4 - x >= 0, y >= 0, 1 - y >= 0, "
               "i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "x - 2 * j == 0, y - i == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->window);
  EXPECT_FALSE(result.schedule->transpose);
  EXPECT_EQ(result.schedule->window->outputToInput[0],
            SmallVector<int64_t>({0, 2}));
  EXPECT_EQ(result.schedule->window->outputToInput[1],
            SmallVector<int64_t>({1, 0}));
  EXPECT_EQ(result.schedule->cost.getOperationCount(), 1u);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, SynthesizesStaticReshape) {
  PresburgerRelation access =
      relation("(i, j, o) : (i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "o >= 0, 5 - o >= 0, 3 * i + j - o == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->sourceShape),
      SmallVector<int64_t>({2, 3}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->resultShape),
      SmallVector<int64_t>({6}));
  EXPECT_EQ(result.schedule->basisTransition->resultToSource.getNumDomainVars(),
            1u);
  EXPECT_EQ(result.schedule->proofStages.size(), 3u);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));

  auto impact = analyzeReductionAxisImpact(*result.schedule, {0});
  ASSERT_TRUE(impact);
  EXPECT_EQ(impact->reductionOnlyCarrierAxes, SmallVector<unsigned>({0}));
}

TEST(IndexRelationScheduleTest, FactorsLogicalBasisBeforeTranspose) {
  // Flat o is first reshaped to [2, 3], then transposed to physical [3, 2]:
  //   j = o floordiv 3, i = o mod 3.
  // Neither a direct affine map from o to (i, j) nor a single row-major
  // source reshape can represent this relation.
  PresburgerRelation access =
      relation("(i, j, o) : (i >= 0, 2 - i >= 0, j >= 0, 1 - j >= 0, "
               "o >= 0, 5 - o >= 0, 3 * j + i - o == 0)",
               2);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->outputBasisTransition);
  EXPECT_EQ(getStaticShapeExtents(
                result.schedule->outputBasisTransition->resultShape),
            SmallVector<int64_t>({6}));
  EXPECT_EQ(getStaticShapeExtents(
                result.schedule->outputBasisTransition->sourceShape),
            SmallVector<int64_t>({2, 3}));
  ASSERT_TRUE(result.schedule->transpose);
  EXPECT_EQ(result.schedule->transpose->resultToSource,
            SmallVector<unsigned>({1, 0}));
  EXPECT_EQ(result.schedule->decomposedOutputShape.axes.size(), 2u);
  EXPECT_TRUE(result.schedule->provenOptimalWithinBudget);
  EXPECT_EQ(result.schedule->cost.getOperationCount(), 2u);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));

  auto impact = analyzeReductionAxisImpact(*result.schedule, {0, 1});
  ASSERT_TRUE(impact);
  EXPECT_EQ(impact->reductionOnlyCarrierAxes, SmallVector<unsigned>({0, 1}));
}

TEST(IndexRelationScheduleTest, EliminatesRedundantSourceBasis) {
  // o -> reshape [2, 3] -> transpose [3, 2] -> reshape [6] -> i.
  // With q = o floordiv 3, i = 2 * (o mod 3) + q = 2*o - 5*q.
  PresburgerRelation access =
      relation("(i, o) : (i >= 0, 5 - i >= 0, o >= 0, 5 - o >= 0, "
               "i - 2 * o + 5 * (o floordiv 3) == 0)",
               1);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->outputBasisTransition);
  EXPECT_FALSE(result.schedule->basisTransition);
  ASSERT_TRUE(result.schedule->window);
  EXPECT_EQ(getStaticShapeExtents(
                result.schedule->outputBasisTransition->sourceShape),
            SmallVector<int64_t>({2, 3}));
  EXPECT_EQ(result.schedule->window->outputToInput[0],
            SmallVector<int64_t>({1, 2}));
  EXPECT_EQ(result.schedule->cost.getOperationCount(), 2u);
  EXPECT_TRUE(result.schedule->provenOptimalWithinBudget);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, SynthesizesFullBasisSandwich) {
  // o -> reshape [2, 3] -> z = a0 + 2*a1 -> reshape z to physical [2, 3].
  // Neither source coordinates nor z are affine in the original flat o.
  PresburgerRelation access =
      relation("(i, j, o) : (i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "o >= 0, 5 - o >= 0, "
               "3 * i + j - 2 * o + 5 * (o floordiv 3) == 0)",
               2);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->outputBasisTransition);
  ASSERT_TRUE(result.schedule->window);
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_EQ(getStaticShapeExtents(
                result.schedule->outputBasisTransition->sourceShape),
            SmallVector<int64_t>({2, 3}));
  EXPECT_EQ(result.schedule->window->outputToInput[0],
            SmallVector<int64_t>({1, 2}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->resultShape),
      SmallVector<int64_t>({6}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->sourceShape),
      SmallVector<int64_t>({2, 3}));
  EXPECT_EQ(result.schedule->cost.getOperationCount(), 3u);
  EXPECT_TRUE(result.schedule->provenOptimalWithinBudget);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));

  auto impact = analyzeReductionAxisImpact(*result.schedule, {0, 1});
  ASSERT_TRUE(impact);
  EXPECT_EQ(impact->reductionOnlyCarrierAxes, SmallVector<unsigned>({0}));
}

TEST(IndexRelationScheduleTest, StaticReshapeIgnoresConstraintScaling) {
  PresburgerRelation access =
      relation("(i, j, o) : (2 * i >= 0, 2 - 2 * i >= 0, "
               "2 * j >= 0, 4 - 2 * j >= 0, 2 * o >= 0, 10 - 2 * o >= 0, "
               "6 * i + 2 * j - 2 * o == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->sourceShape),
      SmallVector<int64_t>({2, 3}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->resultShape),
      SmallVector<int64_t>({6}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, StaticReshapeUsesArbitraryPrecisionVolume) {
  // Both shapes have volume 16e18, exceeding signed int64, while every emitted
  // tensor extent and address coefficient still fits in int64.
  IntegerRelation integerRelation(
      PresburgerSpace::getRelationSpace(/*numDomain=*/2, /*numRange=*/2));
  auto addBounds = [&](unsigned variable, int64_t extent) {
    SmallVector<DynamicAPInt, 8> lower(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
    lower[variable] = 1;
    integerRelation.addInequality(lower);
    SmallVector<DynamicAPInt, 8> upper(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
    upper[variable] = -1;
    upper.back() = DynamicAPInt(extent - 1);
    integerRelation.addInequality(upper);
  };
  addBounds(0, 8000000000LL);
  addBounds(1, 2000000000LL);
  addBounds(2, 4000000000LL);
  addBounds(3, 4000000000LL);
  SmallVector<DynamicAPInt, 8> address(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
  address[0] = DynamicAPInt(2000000000LL);
  address[1] = 1;
  address[2] = DynamicAPInt(-4000000000LL);
  address[3] = -1;
  integerRelation.addEquality(address);
  PresburgerRelation access(integerRelation);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->sourceShape),
      SmallVector<int64_t>({8000000000LL, 2000000000LL}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->resultShape),
      SmallVector<int64_t>({4000000000LL, 4000000000LL}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, NormalizesArbitraryPrecisionEquality) {
  IntegerRelation integerRelation(
      PresburgerSpace::getRelationSpace(/*numDomain=*/2, /*numRange=*/1));
  auto addBounds = [&](unsigned variable, int64_t extent) {
    SmallVector<DynamicAPInt, 8> lower(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
    lower[variable] = 1;
    integerRelation.addInequality(lower);
    SmallVector<DynamicAPInt, 8> upper(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
    upper[variable] = -1;
    upper.back() = DynamicAPInt(extent - 1);
    integerRelation.addInequality(upper);
  };
  addBounds(0, 2);
  addBounds(1, 3);
  addBounds(2, 6);
  DynamicAPInt scale = DynamicAPInt(4000000000LL) * 4000000000LL;
  SmallVector<DynamicAPInt, 8> address(integerRelation.getNumCols(),
                                       DynamicAPInt(0));
  address[0] = scale * 3;
  address[1] = scale;
  address[2] = -scale;
  integerRelation.addEquality(address);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(
      PresburgerRelation(integerRelation), /*numTileVariables=*/0);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, HoistsReshapeOutsideTemporalWindow) {
  // Flatten [2, 4] outside the tile, then access z = 2t + 2p + k + 1.
  // The constant is absorbed into the temporal slice rather than emitted as a
  // separate crop.
  PresburgerRelation access =
      relation("(t, i, j, p, k) : (t >= 0, 1 - t >= 0, i >= 0, 1 - i >= 0, "
               "j >= 0, 3 - j >= 0, p >= 0, 1 - p >= 0, "
               "k >= 0, 1 - k >= 0, "
               "4 * i + j - 2 * t - 2 * p - k - 1 == 0)",
               3);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->sourceShape),
      SmallVector<int64_t>({2, 4}));
  EXPECT_EQ(
      getStaticShapeExtents(result.schedule->basisTransition->resultShape),
      SmallVector<int64_t>({8}));
  ASSERT_TRUE(result.schedule->temporalSlice);
  ASSERT_EQ(result.schedule->temporalSlice->origins.size(), 2u);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_EQ(result.schedule->temporalSlice->origins[1].coefficients,
            SmallVector<int64_t>({0}));
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].constant, 0);
  EXPECT_EQ(result.schedule->temporalSlice->origins[1].constant, 1);
  EXPECT_FALSE(result.schedule->crop);
  ASSERT_TRUE(result.schedule->window);
  EXPECT_EQ(result.schedule->window->outputToInput[0],
            SmallVector<int64_t>({2, 1}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
  EXPECT_EQ(result.schedule->proofStages.size(), 5u);

  // Reduction impact is structural and per-tile. It remains available even
  // though this window covers only half of the flattened physical source.
  auto impact = analyzeReductionAxisImpact(*result.schedule, {0, 1});
  ASSERT_TRUE(impact);
  EXPECT_EQ(impact->contributions.size(), 2u);
  EXPECT_EQ(impact->reductionOnlyCarrierAxes, SmallVector<unsigned>({0}));
}

TEST(IndexRelationScheduleTest, ReductionImpactPreservesMixedStridedPartial) {
  // Each t visits a strided i contribution mixed with the retained j axis:
  //   x = 4*t + 2*i + j.
  // Reducing i produces per-tile partials, but carrier axis x is not a
  // reduction-only axis because j also contributes to it.
  PresburgerRelation access =
      relation("(t, x, i, j) : (t >= 0, 2 - t >= 0, x >= 0, 15 - x >= 0, "
               "i >= 0, 1 - i >= 0, j >= 0, 1 - j >= 0, "
               "x - 4 * t - 2 * i - j == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  auto impact = analyzeReductionAxisImpact(*result.schedule, {0});
  ASSERT_TRUE(impact);
  ASSERT_EQ(impact->contributions.size(), 1u);
  EXPECT_EQ(impact->contributions[0].outputAxis, 0u);
  EXPECT_EQ(impact->contributions[0].carrierAxis, 0u);
  EXPECT_EQ(impact->contributions[0].coefficient, 2);
  EXPECT_TRUE(impact->reductionOnlyCarrierAxes.empty());
}

TEST(IndexRelationScheduleTest, FlattenedWindowUsesCanonicalEqualityLattice) {
  PresburgerRelation access =
      relation("(t, i, j, p, k) : (2 * t >= 0, 2 - 2 * t >= 0, "
               "2 * i >= 0, 2 - 2 * i >= 0, 2 * j >= 0, 6 - 2 * j >= 0, "
               "2 * p >= 0, 2 - 2 * p >= 0, 2 * k >= 0, 2 - 2 * k >= 0, "
               "8 * i + 2 * j - 4 * t - 4 * p - 2 * k == 0)",
               3);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  ASSERT_TRUE(result.schedule->window);
  EXPECT_EQ(result.schedule->window->outputToInput[0],
            SmallVector<int64_t>({2, 1}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, PreservesDynamicAtomicShape) {
  PresburgerRelation access =
      relation("(i, o)[N] : (N - 1 >= 0, i >= 0, N - 1 - i >= 0, "
               "o >= 0, N - 1 - o >= 0, i - o == 0)",
               1);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  const ScheduleAffineExpr &extent =
      result.schedule->localOutputShape.axes[0].upperExclusive;
  EXPECT_EQ(extent.constant, 0);
  EXPECT_EQ(extent.coefficients, SmallVector<int64_t>({1}));
  ASSERT_EQ(result.schedule->localInputCarrier.axesMayContainUnobservedElements
                .size(),
            1u);
  EXPECT_FALSE(
      result.schedule->localInputCarrier.axesMayContainUnobservedElements.test(
          0));
}

TEST(IndexRelationScheduleTest, FactorsStaticBlockAfterDynamicAxis) {
  // The N axis is already decomposed and remains atomic. Only the explicit
  // static block [2, 3] is flattened to 6.
  PresburgerRelation access =
      relation("(b, i, j, ob, k)[N] : (N - 1 >= 0, b >= 0, N - 1 - b >= 0, "
               "i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "ob >= 0, N - 1 - ob >= 0, k >= 0, 5 - k >= 0, "
               "b - ob == 0, 3 * i + j - k == 0)",
               3);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  const BasisTransitionStep &basis = *result.schedule->basisTransition;
  ASSERT_EQ(basis.sourceShape.axes.size(), 3u);
  ASSERT_EQ(basis.resultShape.axes.size(), 2u);
  EXPECT_EQ(basis.sourceShape.axes[0].upperExclusive.coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_EQ(basis.resultShape.axes[0].upperExclusive.coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_EQ(basis.sourceShape.axes[1].upperExclusive.constant, 2);
  EXPECT_EQ(basis.sourceShape.axes[2].upperExclusive.constant, 3);
  EXPECT_EQ(basis.resultShape.axes[1].upperExclusive.constant, 6);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, FactorsBlocksAcrossMultipleDynamicBarriers) {
  // Preprocessing exposed [M, 6, N, 7]. The synthesizer may refactor 6 while
  // carrying both M and N identically; it does not inspect M or N for radices.
  PresburgerRelation access =
      relation("(bm, i, j, bn, q, om, k, on, r)[M, N] : ("
               "M - 1 >= 0, N - 1 >= 0, "
               "bm >= 0, M - 1 - bm >= 0, i >= 0, 1 - i >= 0, "
               "j >= 0, 2 - j >= 0, bn >= 0, N - 1 - bn >= 0, "
               "q >= 0, 6 - q >= 0, om >= 0, M - 1 - om >= 0, "
               "k >= 0, 5 - k >= 0, on >= 0, N - 1 - on >= 0, "
               "r >= 0, 6 - r >= 0, bm - om == 0, 3 * i + j - k == 0, "
               "bn - on == 0, q - r == 0)",
               5);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->basisTransition);
  const BasisTransitionStep &basis = *result.schedule->basisTransition;
  EXPECT_EQ(basis.sourceShape.axes.size(), 5u);
  EXPECT_EQ(basis.resultShape.axes.size(), 4u);
  EXPECT_EQ(basis.sourceShape.axes[0].upperExclusive.coefficients,
            SmallVector<int64_t>({1, 0}));
  EXPECT_EQ(basis.sourceShape.axes[3].upperExclusive.coefficients,
            SmallVector<int64_t>({0, 1}));
  EXPECT_EQ(basis.resultShape.axes[0].upperExclusive.coefficients,
            SmallVector<int64_t>({1, 0}));
  EXPECT_EQ(basis.resultShape.axes[2].upperExclusive.coefficients,
            SmallVector<int64_t>({0, 1}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, DoesNotInferRadixInsideDynamicExtent) {
  // A preprocessing pass must expose [N, 6]. The affine extent 6*N remains
  // atomic here, so this relation is outside the synthesis grammar.
  PresburgerRelation access =
      relation("(b, i, j, o)[N] : (N - 1 >= 0, b >= 0, N - 1 - b >= 0, "
               "i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "o >= 0, 6 * N - 1 - o >= 0, 6 * b + 3 * i + j - o == 0)",
               3);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  EXPECT_FALSE(result);
  EXPECT_EQ(result.status, ScheduleSynthesisStatus::UnsupportedDynamicRadix);
  EXPECT_NE(result.diagnostic.find("relation"), std::string::npos);
}

TEST(IndexRelationScheduleTest, PreservesTileDependentRaggedShape) {
  PresburgerRelation access =
      relation("(t, i, o) : (t >= 0, 3 - t >= 0, o >= 0, 3 - t - o >= 0, "
               "i >= 0, 3 - i >= 0, i - t - o == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  const ScheduleAffineExpr &extent =
      result.schedule->localOutputShape.axes[0].upperExclusive;
  EXPECT_EQ(extent.constant, 4);
  EXPECT_EQ(extent.coefficients, SmallVector<int64_t>({-1}));
  ASSERT_TRUE(result.schedule->temporalSlice);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({1}));
}

TEST(IndexRelationScheduleTest, HoistsOnlyTileIndependentPhysicalBasis) {
  // The logical b/ob access is ragged, but the union of physical indices over
  // all tiles has fixed shape [3, 2, 3]. The relation-only API may therefore
  // reshape the trailing physical [2, 3] block outside the tile loop. It must
  // not reshape the tile-dependent logical shape.
  PresburgerRelation access =
      relation("(t, b, i, j, ob, k) : (t >= 0, 2 - t >= 0, b >= 0, "
               "2 - t - b >= 0, i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "ob >= 0, 2 - t - ob >= 0, k >= 0, 5 - k >= 0, "
               "b - ob == 0, 3 * i + j - k == 0)",
               4);
  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_FALSE(result.schedule->outputBasisTransition);
  ASSERT_TRUE(result.schedule->basisTransition);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, DenseCarrierCanContainInternalHoles) {
  PresburgerRelation access =
      relation("(i, p, k) : (i >= 0, 6 - i >= 0, p >= 0, 1 - p >= 0, "
               "k >= 0, 1 - k >= 0, i - 4 * p - 2 * k == 0)",
               1);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_TRUE(result.schedule->localInputCarrier
                  .axesMayContainUnobservedElements.any());
  EXPECT_EQ(
      result.schedule->localInputCarrier.shape.axes[0].upperExclusive.constant,
      7);
}

TEST(IndexRelationScheduleTest, IdentifiesHoledCarrierAxesIndividually) {
  // x densely covers [0, 4), while y reaches only {0, 2} inside [0, 3). The
  // high-stride s contribution is inert because s has extent one.
  PresburgerRelation access =
      relation("(x, y, p, k, s, j) : (x >= 0, 3 - x >= 0, y >= 0, 2 - y >= 0, "
               "p >= 0, 1 - p >= 0, k >= 0, 1 - k >= 0, "
               "s >= 0, -s >= 0, j >= 0, 1 - j >= 0, "
               "x - 2 * p - k - 5 * s == 0, y - 2 * j == 0)",
               2);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  const DenseCarrier &carrier = result.schedule->localInputCarrier;
  ASSERT_EQ(carrier.axesMayContainUnobservedElements.size(), 2u);
  EXPECT_FALSE(carrier.axesMayContainUnobservedElements.test(0));
  EXPECT_TRUE(carrier.axesMayContainUnobservedElements.test(1));

  auto denseReduction = analyzeReductionAxisImpact(*result.schedule, {0, 1, 2});
  ASSERT_TRUE(denseReduction);
  EXPECT_EQ(denseReduction->reductionOnlyCarrierAxes,
            SmallVector<unsigned>({0}));
  auto holedReduction = analyzeReductionAxisImpact(*result.schedule, {3});
  ASSERT_TRUE(holedReduction);
  EXPECT_EQ(holedReduction->reductionOnlyCarrierAxes,
            SmallVector<unsigned>({1}));
}

TEST(IndexRelationScheduleTest, RejectsNonDenseLogicalDomain) {
  PresburgerRelation access =
      relation("(i, x, y) : (i >= 0, 7 - i >= 0, x >= 0, 2 - x >= 0, "
               "y >= 0, 2 - y >= 0, y - x >= 0, i - x - y == 0)",
               1);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  EXPECT_FALSE(result);
  EXPECT_EQ(result.status,
            ScheduleSynthesisStatus::NotRepresentableWithinGrammar);
}

TEST(IndexRelationScheduleTest, UsesExactProjectedLogicalDomain) {
  // A relation alone does not preserve which redundant constraints came from
  // a caller-declared iteration box. The exact semantic domain is o in [0, 3).
  PresburgerRelation access = relation(
      "(i, o) : (i >= 0, 2 - i >= 0, o >= 0, 3 - o >= 0, i - o == 0)", 1);
  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_EQ(result.schedule->localOutputShape.axes[0].upperExclusive.constant,
            3);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, DerivesImpliedPhysicalBounds) {
  PresburgerRelation access =
      relation("(i, o) : (o >= 0, 3 - o >= 0, i - o == 0)", 1);
  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_EQ(
      result.schedule->localInputCarrier.shape.axes[0].upperExclusive.constant,
      4);
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, RejectsPiecewiseAndReportsBudgets) {
  PresburgerRelation piecewise = parsePresburgerRelationFromPresburgerSet(
      {"(i, o) : (i == 0, o == 0)", "(i, o) : (i == 1, o == 1)"}, 1);
  EXPECT_EQ(synthesizeIndexRelationSchedule(piecewise, 0).status,
            ScheduleSynthesisStatus::UnsupportedPiecewiseRelation);

  PresburgerRelation identity =
      relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 3 - o >= 0, "
               "i - o == 0)",
               1);
  ScheduleSynthesisOptions noSearch;
  noSearch.maxSpatialCandidates = 0;
  EXPECT_EQ(synthesizeIndexRelationSchedule(identity, 0, noSearch).status,
            ScheduleSynthesisStatus::SearchBudgetExceeded);

  ScheduleSynthesisOptions noProof;
  noProof.maxExactProofs = 0;
  EXPECT_EQ(synthesizeIndexRelationSchedule(identity, 0, noProof).status,
            ScheduleSynthesisStatus::ProofBudgetExceeded);
}

TEST(IndexRelationScheduleTest, ReturnsSoundBestWhenOptimalSearchIsTruncated) {
  PresburgerRelation access =
      relation("(i, j, x, y) : (i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
               "x >= 0, 2 - x >= 0, y >= 0, 1 - y >= 0, "
               "i - y == 0, j - x == 0)",
               2);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;
  options.maxSpatialCandidates = 1;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 0, options);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_TRUE(result.schedule->transpose);
  EXPECT_FALSE(result.schedule->provenOptimalWithinBudget);
  EXPECT_FALSE(result.diagnostic.empty());
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, CanonicalizesEqualityLatticeWithHNF) {
  PresburgerRelation access =
      relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 3 - o >= 0, "
               "2 * i - 2 * o == 0)",
               1);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
  EXPECT_FALSE(result.schedule->basisTransition);
  EXPECT_FALSE(result.schedule->window);
}

TEST(IndexRelationScheduleTest, DoesNotOverclaimNonIntegralFactorization) {
  // i = t + 2*p cannot move t into an integer slice of logical p. The SNF
  // image test rejects it instead of silently rounding a slice origin.
  PresburgerRelation access =
      relation("(t, i, p) : (t >= 0, 1 - t >= 0, i >= 0, 9 - i >= 0, "
               "p >= 0, 3 - p >= 0, i - t - 2 * p == 0)",
               2);
  ScheduleSynthesisOptions options;
  options.searchMode = ScheduleSearchMode::CompleteBounded;

  ScheduleSynthesisResult result =
      synthesizeIndexRelationSchedule(access, 1, options);
  EXPECT_FALSE(result);
  EXPECT_EQ(result.status, ScheduleSynthesisStatus::NoCandidateFound);
  EXPECT_NE(result.diagnostic.find("inconclusive"), std::string::npos);
}

TEST(IndexRelationScheduleTest, SmithNormalFormFindsMultiAxisSlice) {
  // No single logical coordinate produces the physical origin [2*t, 3*t].
  // SNF solves diag(2, 3) * delta = [2, 3] as delta = [1, 1].
  PresburgerRelation access =
      relation("(t, x, y, p, q) : (t >= 0, 1 - t >= 0, "
               "x >= 0, 4 - x >= 0, y >= 0, 6 - y >= 0, "
               "p >= 0, 1 - p >= 0, q >= 0, 1 - q >= 0, "
               "x - 2 * t - 2 * p == 0, y - 3 * t - 3 * q == 0)",
               3);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 1);
  ASSERT_TRUE(result) << result.diagnostic;
  ASSERT_TRUE(result.schedule->temporalSlice);
  ASSERT_EQ(result.schedule->temporalSlice->origins.size(), 2u);
  EXPECT_EQ(result.schedule->temporalSlice->origins[0].coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_EQ(result.schedule->temporalSlice->origins[1].coefficients,
            SmallVector<int64_t>({1}));
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, NormalizesDivisionLocals) {
  PresburgerRelation access =
      relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 3 - o >= 0, "
               "i - o == 0, (i floordiv 2) >= 0)",
               1);
  ASSERT_GT(access.getDisjunct(0).getNumLocalVars(), 0u);

  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;
  EXPECT_TRUE(result.schedule->normalizedAccess.hasOnlyDivLocals());
  EXPECT_TRUE(verifyIndexRelationSchedule(*result.schedule));
}

TEST(IndexRelationScheduleTest, VerifierRejectsMalformedSchedule) {
  PresburgerRelation access =
      relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 3 - o >= 0, "
               "i - o == 0)",
               1);
  ScheduleSynthesisResult result = synthesizeIndexRelationSchedule(access, 0);
  ASSERT_TRUE(result) << result.diagnostic;

  TransformationSchedule wrongRank = *result.schedule;
  wrongRank.numTileVariables = 1;
  EXPECT_FALSE(verifyIndexRelationSchedule(wrongRank));

  TransformationSchedule incompatibleStage = *result.schedule;
  IntegerRelation scalar(PresburgerSpace::getRelationSpace(0, 0));
  incompatibleStage.proofStages.back().relation = PresburgerRelation(scalar);
  EXPECT_FALSE(verifyIndexRelationSchedule(incompatibleStage));
}

TEST(IndexRelationScheduleTest, IsInvariantAcrossRelationSimplification) {
  auto expectSameShape = [](const DenseShape &lhs, const DenseShape &rhs) {
    ASSERT_EQ(lhs.axes.size(), rhs.axes.size());
    for (auto [left, right] : llvm::zip(lhs.axes, rhs.axes)) {
      EXPECT_EQ(left.lowerInclusive, right.lowerInclusive);
      EXPECT_EQ(left.upperExclusive, right.upperExclusive);
    }
  };
  auto check = [&](StringRef name, PresburgerRelation access, unsigned numTiles,
                   const ScheduleSynthesisOptions &options) {
    SCOPED_TRACE(name);
    PresburgerRelation simplified = access.simplify();
    ASSERT_TRUE(access.isEqual(simplified));
    ScheduleSynthesisResult original =
        synthesizeIndexRelationSchedule(access, numTiles, options);
    ScheduleSynthesisResult canonical =
        synthesizeIndexRelationSchedule(simplified, numTiles, options);
    ASSERT_EQ(original.status, canonical.status)
        << original.diagnostic << " versus " << canonical.diagnostic;
    ASSERT_TRUE(original) << original.diagnostic;
    ASSERT_TRUE(canonical) << canonical.diagnostic;
    EXPECT_TRUE(original.schedule->normalizedAccess.isEqual(
        canonical.schedule->normalizedAccess));
    expectSameShape(original.schedule->localOutputShape,
                    canonical.schedule->localOutputShape);
    expectSameShape(original.schedule->decomposedOutputShape,
                    canonical.schedule->decomposedOutputShape);
    expectSameShape(original.schedule->localInputCarrier.shape,
                    canonical.schedule->localInputCarrier.shape);
    EXPECT_EQ(
        original.schedule->localInputCarrier.axesMayContainUnobservedElements,
        canonical.schedule->localInputCarrier.axesMayContainUnobservedElements);
    ASSERT_EQ(original.schedule->crop.has_value(),
              canonical.schedule->crop.has_value());
    if (original.schedule->crop)
      EXPECT_EQ(original.schedule->crop->offsets,
                canonical.schedule->crop->offsets);
    ASSERT_EQ(original.schedule->window.has_value(),
              canonical.schedule->window.has_value());
    if (original.schedule->window)
      EXPECT_EQ(original.schedule->window->outputToInput,
                canonical.schedule->window->outputToInput);
    ASSERT_EQ(original.schedule->transpose.has_value(),
              canonical.schedule->transpose.has_value());
    if (original.schedule->transpose)
      EXPECT_EQ(original.schedule->transpose->resultToSource,
                canonical.schedule->transpose->resultToSource);
    ASSERT_EQ(original.schedule->temporalSlice.has_value(),
              canonical.schedule->temporalSlice.has_value());
    if (original.schedule->temporalSlice)
      EXPECT_EQ(original.schedule->temporalSlice->origins,
                canonical.schedule->temporalSlice->origins);
    ASSERT_EQ(original.schedule->outputBasisTransition.has_value(),
              canonical.schedule->outputBasisTransition.has_value());
    if (original.schedule->outputBasisTransition) {
      expectSameShape(original.schedule->outputBasisTransition->sourceShape,
                      canonical.schedule->outputBasisTransition->sourceShape);
      expectSameShape(original.schedule->outputBasisTransition->resultShape,
                      canonical.schedule->outputBasisTransition->resultShape);
      EXPECT_TRUE(
          original.schedule->outputBasisTransition->resultToSource.isEqual(
              canonical.schedule->outputBasisTransition->resultToSource));
    }
    ASSERT_EQ(original.schedule->basisTransition.has_value(),
              canonical.schedule->basisTransition.has_value());
    if (original.schedule->basisTransition) {
      expectSameShape(original.schedule->basisTransition->sourceShape,
                      canonical.schedule->basisTransition->sourceShape);
      expectSameShape(original.schedule->basisTransition->resultShape,
                      canonical.schedule->basisTransition->resultShape);
      EXPECT_TRUE(original.schedule->basisTransition->resultToSource.isEqual(
          canonical.schedule->basisTransition->resultToSource));
    }
    ASSERT_EQ(original.schedule->decomposition.axes.size(),
              canonical.schedule->decomposition.axes.size());
    for (auto [left, right] :
         llvm::zip(original.schedule->decomposition.axes,
                   canonical.schedule->decomposition.axes)) {
      EXPECT_EQ(left.outputAxis, right.outputAxis);
      EXPECT_EQ(left.carrierAxis, right.carrierAxis);
      EXPECT_EQ(left.coefficient, right.coefficient);
    }
    EXPECT_EQ(original.schedule->cost.getOperationCount(),
              canonical.schedule->cost.getOperationCount());
    EXPECT_EQ(original.schedule->cost.transposes,
              canonical.schedule->cost.transposes);
    EXPECT_EQ(original.schedule->cost.basisTransitions,
              canonical.schedule->cost.basisTransitions);
    EXPECT_EQ(original.schedule->provenOptimalWithinBudget,
              canonical.schedule->provenOptimalWithinBudget);
  };

  ScheduleSynthesisOptions heuristic;
  check("identity",
        relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 3 - o >= 0, "
                 "i - o == 0)",
                 1),
        0, heuristic);
  check("loose logical bound",
        relation("(i, o) : (i >= 0, 7 - i >= 0, o >= 0, 3 - o >= 0, "
                 "i - o == 0)",
                 1),
        0, heuristic);
  check("loose physical bound",
        relation("(i, o) : (i >= 0, 3 - i >= 0, o >= 0, 7 - o >= 0, "
                 "i - o == 0)",
                 1),
        0, heuristic);
  check("window",
        relation("(t, i, p, k) : (t >= 0, 3 - t >= 0, i >= 0, "
                 "99 - i >= 0, p >= 0, 3 - p >= 0, k >= 0, 2 - k >= 0, "
                 "i - 8 * t - 2 * p - k - 5 == 0)",
                 2),
        1, heuristic);
  check("transpose",
        relation("(i, j, x, y) : (i >= 0, 1 - i >= 0, j >= 0, "
                 "2 - j >= 0, x >= 0, 2 - x >= 0, y >= 0, 1 - y >= 0, "
                 "i - y == 0, j - x == 0)",
                 2),
        0, heuristic);
  check("holes",
        relation("(i, p, k) : (i >= 0, 6 - i >= 0, p >= 0, 1 - p >= 0, "
                 "k >= 0, 1 - k >= 0, i - 4 * p - 2 * k == 0)",
                 1),
        0, heuristic);

  ScheduleSynthesisOptions complete;
  complete.searchMode = ScheduleSearchMode::CompleteBounded;
  check("basis sandwich",
        relation("(i, j, o) : (i >= 0, 1 - i >= 0, j >= 0, 2 - j >= 0, "
                 "o >= 0, 5 - o >= 0, "
                 "3 * i + j - 2 * o + 5 * (o floordiv 3) == 0)",
                 2),
        0, complete);
}
