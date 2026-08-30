//===- IndexRelationSchedule.cpp - Synthesize local tensor views ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/Presburger/IndexRelationSchedule.h"
#include "mlir/Analysis/Presburger/Matrix.h"
#include "mlir/Analysis/Presburger/PWMAFunction.h"
#include "mlir/Analysis/Presburger/Simplex.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <numeric>

using namespace mlir;
using namespace presburger;

namespace {

struct SynthesisState {
  const ScheduleSynthesisOptions &options;
  unsigned candidates = 0;
  unsigned proofs = 0;
  ScheduleSynthesisStatus budgetStatus = ScheduleSynthesisStatus::Success;
  bool sawImplicitPadding = false;

  bool beginCandidate() {
    if (candidates >= options.maxSpatialCandidates) {
      budgetStatus = ScheduleSynthesisStatus::SearchBudgetExceeded;
      return false;
    }
    ++candidates;
    return true;
  }

  std::optional<bool> proveEqual(const PresburgerRelation &lhs,
                                 const PresburgerRelation &rhs) {
    if (proofs >= options.maxExactProofs) {
      budgetStatus = ScheduleSynthesisStatus::ProofBudgetExceeded;
      return std::nullopt;
    }
    ++proofs;
    return lhs.isEqual(rhs);
  }
};

struct ExtractedBounds {
  DenseAxisBounds bounds;
  unsigned lowerRow;
  unsigned upperRow;
};

static bool checkedAdd(int64_t lhs, int64_t rhs, int64_t &result) {
  return !llvm::AddOverflow(lhs, rhs, result);
}

static bool checkedMul(int64_t lhs, int64_t rhs, int64_t &result) {
  return !llvm::MulOverflow(lhs, rhs, result);
}

static bool checkedNegate(int64_t value, int64_t &result) {
  return checkedMul(value, -1, result);
}

static bool checkedSub(int64_t lhs, int64_t rhs, int64_t &result) {
  int64_t negated;
  return checkedNegate(rhs, negated) && checkedAdd(lhs, negated, result);
}

static bool hasSupportedCoefficients(const IntegerRelation &relation) {
  const DynamicAPInt min(std::numeric_limits<int64_t>::min());
  const DynamicAPInt max(std::numeric_limits<int64_t>::max());
  auto supported = [&](ArrayRef<DynamicAPInt> row) {
    return llvm::all_of(row, [&](const DynamicAPInt &value) {
      // INT64_MIN is representable, but cannot be sign-normalized safely.
      return value > min && value <= max;
    });
  };
  for (unsigned row = 0; row < relation.getNumInequalities(); ++row)
    if (!supported(relation.getInequality(row)))
      return false;
  for (unsigned row = 0; row < relation.getNumEqualities(); ++row)
    if (!supported(relation.getEquality(row)))
      return false;
  return true;
}

static bool hasAnyNonZero(ArrayRef<int64_t> row, unsigned begin, unsigned end) {
  return llvm::any_of(row.slice(begin, end - begin),
                      [](int64_t value) { return value != 0; });
}

/// Convert A : (tile, input) -> output to F : (tile, output) -> input.
static PresburgerRelation reorientAccess(const PresburgerRelation &access,
                                         unsigned numTileVariables) {
  unsigned oldDomain = access.getNumDomainVars();
  unsigned numInputs = oldDomain - numTileVariables;
  unsigned numOutputs = access.getNumRangeVars();
  unsigned numSymbols = access.getNumSymbolVars();
  const IntegerRelation &source = access.getDisjunct(0);
  unsigned numLocals = source.getNumLocalVars();
  PresburgerSpace newSpace = PresburgerSpace::getRelationSpace(
      numTileVariables + numOutputs, numInputs, numSymbols, numLocals);
  IntegerRelation result(newSpace);

  auto remapRow = [&](ArrayRef<DynamicAPInt> oldRow) {
    SmallVector<DynamicAPInt, 16> row(newSpace.getNumVars() + 1,
                                      DynamicAPInt(0));
    for (unsigned i = 0; i < numTileVariables; ++i)
      row[i] = oldRow[i];
    for (unsigned i = 0; i < numInputs; ++i)
      row[numTileVariables + numOutputs + i] = oldRow[numTileVariables + i];
    for (unsigned i = 0; i < numOutputs; ++i)
      row[numTileVariables + i] = oldRow[oldDomain + i];
    for (unsigned i = 0; i < numSymbols; ++i)
      row[numTileVariables + numOutputs + numInputs + i] =
          oldRow[oldDomain + numOutputs + i];
    for (unsigned i = 0; i < numLocals; ++i)
      row[numTileVariables + numOutputs + numInputs + numSymbols + i] =
          oldRow[oldDomain + numOutputs + numSymbols + i];
    row.back() = oldRow.back();
    return row;
  };

  for (unsigned i = 0; i < source.getNumInequalities(); ++i)
    result.addInequality(remapRow(source.getInequality(i)));
  for (unsigned i = 0; i < source.getNumEqualities(); ++i)
    result.addEquality(remapRow(source.getEquality(i)));
  return PresburgerRelation(result);
}

/// Canonicalize the row lattice of equalities. Column HNF on the transpose is
/// row HNF on the original matrix: H^T = U^T A for unimodular U.
static std::optional<SmallVector<SmallVector<int64_t, 16>, 8>>
getCanonicalEqualityRows(const IntegerRelation &relation) {
  if (relation.getNumEqualities() == 0)
    return SmallVector<SmallVector<int64_t, 16>, 8>{};
  IntMatrix equalities(relation.getNumEqualities(), relation.getNumCols());
  for (unsigned row = 0; row < relation.getNumEqualities(); ++row)
    for (unsigned column = 0; column < relation.getNumCols(); ++column)
      equalities(row, column) = relation.atEq(row, column);
  for (unsigned row = 0; row < equalities.getNumRows(); ++row)
    equalities.normalizeRow(row);
  IntMatrix transpose(equalities.transpose());
  auto [columnHNF, transform] = transpose.computeHermiteNormalForm();
  (void)transform;
  IntMatrix rowHNF = columnHNF.transpose();
  SmallVector<SmallVector<int64_t, 16>, 8> rows;
  for (unsigned row = 0; row < rowHNF.getNumRows(); ++row) {
    SmallVector<int64_t, 16> values;
    bool nonzero = false;
    for (unsigned column = 0; column < rowHNF.getNumColumns(); ++column) {
      const DynamicAPInt &value = rowHNF(row, column);
      if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
          value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
        return std::nullopt;
      values.push_back(int64fromDynamicAPInt(value));
      nonzero |= value != 0;
    }
    if (nonzero)
      rows.push_back(std::move(values));
  }
  return rows;
}

struct SemanticDenseDomain {
  SmallVector<DenseAxisBounds, 4> bounds;
  PresburgerSet context;

  SemanticDenseDomain(SmallVector<DenseAxisBounds, 4> bounds,
                      const PresburgerSet &context)
      : bounds(std::move(bounds)), context(context) {}
};

static bool rowHasOnlyContextVariables(ArrayRef<int64_t> row,
                                       unsigned numTileVariables,
                                       unsigned numOutputVariables,
                                       unsigned numInputVariables) {
  unsigned outputBegin = numTileVariables;
  unsigned inputBegin = outputBegin + numOutputVariables;
  return !hasAnyNonZero(row, outputBegin, inputBegin + numInputVariables);
}

static bool hasLogicalOutputCoupling(const IntegerRelation &relation,
                                     unsigned numTiles, unsigned numOutputs,
                                     unsigned numInputs) {
  unsigned inputBegin = numTiles + numOutputs;
  for (unsigned r = 0; r < relation.getNumInequalities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getInequality64(r);
    unsigned outputUses =
        llvm::count_if(ArrayRef<int64_t>(row).slice(numTiles, numOutputs),
                       [](int64_t coefficient) { return coefficient != 0; });
    if (outputUses > 1)
      return true;
  }
  for (unsigned r = 0; r < relation.getNumEqualities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getEquality64(r);
    bool usesOutput = hasAnyNonZero(row, numTiles, inputBegin);
    bool usesInput = hasAnyNonZero(row, inputBegin, inputBegin + numInputs);
    if (usesOutput && !usesInput)
      return true;
  }
  return false;
}

/// Extract a single explicit affine lower and upper bound.  `target` is an
/// absolute variable position.  All non-context dimensions other than target
/// must have zero coefficient.
static std::optional<ExtractedBounds>
extractBounds(const IntegerRelation &relation, unsigned target,
              unsigned numTileVariables, unsigned numOutputVariables,
              unsigned numInputVariables) {
  unsigned symbolBegin =
      numTileVariables + numOutputVariables + numInputVariables;
  unsigned numSymbols = relation.getNumSymbolVars();
  std::optional<ScheduleAffineExpr> lower;
  std::optional<ScheduleAffineExpr> upper;
  unsigned lowerRow = 0;
  unsigned upperRow = 0;

  for (unsigned r = 0; r < relation.getNumInequalities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getInequality64(r);
    if (row[target] != 1 && row[target] != -1)
      continue;
    bool valid = true;
    for (unsigned c = numTileVariables; c < symbolBegin; ++c)
      if (c != target && row[c] != 0) {
        valid = false;
        break;
      }
    for (unsigned c = symbolBegin + numSymbols; c + 1 < row.size(); ++c)
      if (row[c] != 0) {
        valid = false;
        break;
      }
    if (!valid)
      continue;

    ScheduleAffineExpr expr;
    expr.coefficients.resize(numTileVariables + numSymbols, 0);
    if (row[target] == 1) {
      for (unsigned i = 0; i < numTileVariables; ++i)
        if (!checkedNegate(row[i], expr.coefficients[i]))
          return std::nullopt;
      for (unsigned i = 0; i < numSymbols; ++i)
        if (!checkedNegate(row[symbolBegin + i],
                           expr.coefficients[numTileVariables + i]))
          return std::nullopt;
      if (!checkedNegate(row.back(), expr.constant))
        return std::nullopt;
      if (lower && !(*lower == expr))
        return std::nullopt;
      lower = expr;
      lowerRow = r;
    } else {
      for (unsigned i = 0; i < numTileVariables; ++i)
        expr.coefficients[i] = row[i];
      for (unsigned i = 0; i < numSymbols; ++i)
        expr.coefficients[numTileVariables + i] = row[symbolBegin + i];
      if (!checkedAdd(row.back(), 1, expr.constant))
        return std::nullopt;
      if (upper && !(*upper == expr))
        return std::nullopt;
      upper = expr;
      upperRow = r;
    }
  }

  if (!lower || !upper)
    return std::nullopt;
  return ExtractedBounds{{*lower, *upper}, lowerRow, upperRow};
}

static std::optional<ScheduleAffineExpr>
extractSingleAffineOptimum(const SymbolicLexOpt &optimum,
                           PresburgerSet &domain) {
  if (!optimum.unboundedDomain.isIntegerEmpty() ||
      optimum.lexopt.getNumPieces() == 0)
    return std::nullopt;
  std::optional<ScheduleAffineExpr> commonExpression;
  std::optional<PresburgerSet> unionDomain;
  for (const PWMAFunction::Piece &piece : optimum.lexopt.getAllPieces()) {
    if (piece.output.getNumOutputs() != 1)
      return std::nullopt;
    ArrayRef<DynamicAPInt> row = piece.output.getOutputExpr(0);
    unsigned numContext =
        piece.output.getNumDomainVars() + piece.output.getNumSymbolVars();
    unsigned numDivs = piece.output.getNumDivs();
    if (row.size() != numContext + numDivs + 1 ||
        llvm::any_of(row.slice(numContext, numDivs),
                     [](const DynamicAPInt &value) { return value != 0; }))
      return std::nullopt;
    ScheduleAffineExpr expression;
    expression.coefficients.reserve(numContext);
    for (const DynamicAPInt &value : row.take_front(numContext)) {
      if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
          value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
        return std::nullopt;
      expression.coefficients.push_back(int64fromDynamicAPInt(value));
    }
    if (row.back() <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
        row.back() > DynamicAPInt(std::numeric_limits<int64_t>::max()))
      return std::nullopt;
    expression.constant = int64fromDynamicAPInt(row.back());
    if (commonExpression && !(*commonExpression == expression))
      return std::nullopt;
    commonExpression = std::move(expression);
    if (!unionDomain)
      unionDomain = piece.domain;
    else
      unionDomain->unionInPlace(piece.domain);
  }
  domain = *unionDomain;
  return commonExpression;
}

static std::optional<int64_t>
extractConstantOptimum(const IntegerRelation &relation, bool maximum) {
  IntegerRelation optimized = relation;
  if (maximum) {
    unsigned rangeBegin = optimized.getNumDomainVars();
    for (unsigned column = rangeBegin;
         column < rangeBegin + optimized.getNumRangeVars(); ++column) {
      for (unsigned row = 0; row < optimized.getNumEqualities(); ++row)
        optimized.atEq(row, column) = -optimized.atEq(row, column);
      for (unsigned row = 0; row < optimized.getNumInequalities(); ++row)
        optimized.atIneq(row, column) = -optimized.atIneq(row, column);
    }
  }
  auto optimum = optimized.findIntegerLexMin();
  if (!optimum.isBounded() || optimum->empty())
    return std::nullopt;
  DynamicAPInt value = optimum->front();
  if (maximum)
    value = -value;
  if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
      value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
    return std::nullopt;
  return int64fromDynamicAPInt(value);
}

static IntegerRelation liftContextToBox(const IntegerRelation &context,
                                        ArrayRef<DenseAxisBounds> bounds,
                                        unsigned numTiles,
                                        unsigned numSymbols) {
  unsigned numOutputs = bounds.size();
  unsigned numLocals = context.getNumLocalVars();
  PresburgerSpace boxSpace = PresburgerSpace::getSetSpace(
      numTiles + numOutputs, numSymbols, numLocals);
  IntegerRelation box(boxSpace);
  auto liftRow = [&](ArrayRef<DynamicAPInt> source) {
    SmallVector<DynamicAPInt, 16> row(boxSpace.getNumVars() + 1,
                                      DynamicAPInt(0));
    for (unsigned tile = 0; tile < numTiles; ++tile)
      row[tile] = source[tile];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      row[numTiles + numOutputs + symbol] = source[numTiles + symbol];
    for (unsigned local = 0; local < numLocals; ++local)
      row[numTiles + numOutputs + numSymbols + local] =
          source[numTiles + numSymbols + local];
    row.back() = source.back();
    return row;
  };
  for (unsigned row = 0; row < context.getNumInequalities(); ++row)
    box.addInequality(liftRow(context.getInequality(row)));
  for (unsigned row = 0; row < context.getNumEqualities(); ++row)
    box.addEquality(liftRow(context.getEquality(row)));

  for (unsigned output = 0; output < numOutputs; ++output) {
    SmallVector<int64_t, 16> lower(boxSpace.getNumVars() + 1, 0);
    lower[numTiles + output] = 1;
    for (unsigned tile = 0; tile < numTiles; ++tile)
      lower[tile] = -bounds[output].lowerInclusive.coefficients[tile];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      lower[numTiles + numOutputs + symbol] =
          -bounds[output].lowerInclusive.coefficients[numTiles + symbol];
    lower.back() = -bounds[output].lowerInclusive.constant;
    box.addInequality(lower);

    SmallVector<int64_t, 16> upper(boxSpace.getNumVars() + 1, 0);
    upper[numTiles + output] = -1;
    for (unsigned tile = 0; tile < numTiles; ++tile)
      upper[tile] = bounds[output].upperExclusive.coefficients[tile];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      upper[numTiles + numOutputs + symbol] =
          bounds[output].upperExclusive.coefficients[numTiles + symbol];
    upper.back() = bounds[output].upperExclusive.constant - 1;
    box.addInequality(upper);
  }
  return box;
}

/// Derive coordinate-wise symbolic extrema, require each to be one affine
/// piece, reconstruct their Cartesian product, and prove it is the exact
/// logical domain. This replaces dependence on syntactically explicit bounds.
static std::optional<SemanticDenseDomain>
deriveSemanticDenseDomain(const PresburgerRelation &normalized,
                          unsigned numTiles) {
  PresburgerSet domain = normalized.getDomainSet();
  if (domain.getNumDisjuncts() != 1)
    return std::nullopt;
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numSymbols = normalized.getNumSymbolVars();
  SmallVector<DenseAxisBounds, 4> bounds;
  std::optional<PresburgerSet> commonContext;

  for (unsigned output = 0; output < numOutputs; ++output) {
    IntegerRelation axisRelation = domain.getDisjunct(0);
    axisRelation.convertVarKind(VarKind::SetDim, 0, numTiles, VarKind::Domain,
                                0);
    axisRelation.convertToLocal(VarKind::Range, output + 1, numOutputs);
    axisRelation.convertToLocal(VarKind::Range, 0, output);

    if (numTiles == 0 && numSymbols == 0) {
      std::optional<int64_t> lower =
          extractConstantOptimum(axisRelation, /*maximum=*/false);
      std::optional<int64_t> upper =
          extractConstantOptimum(axisRelation, /*maximum=*/true);
      if (!lower || !upper || !checkedAdd(*upper, 1, *upper))
        return std::nullopt;
      ScheduleAffineExpr lowerExpr, upperExpr;
      lowerExpr.constant = *lower;
      upperExpr.constant = *upper;
      bounds.push_back({lowerExpr, upperExpr});
      PresburgerSet universe = PresburgerSet::getUniverse(
          PresburgerSpace::getSetSpace(/*numDims=*/0, /*numSymbols=*/0));
      if (commonContext && !commonContext->isEqual(universe))
        return std::nullopt;
      commonContext = universe;
      continue;
    }

    SymbolicLexOpt minimum = axisRelation.findSymbolicIntegerLexMin();
    PresburgerSet minimumDomain = PresburgerSet::getEmpty(
        PresburgerSpace::getSetSpace(numTiles, numSymbols));
    PresburgerSet maximumDomain = PresburgerSet::getEmpty(
        PresburgerSpace::getSetSpace(numTiles, numSymbols));
    std::optional<ScheduleAffineExpr> lower =
        extractSingleAffineOptimum(minimum, minimumDomain);
    std::optional<ScheduleAffineExpr> upper;
    if (axisRelation.getNumLocalVars() == 0) {
      SymbolicLexOpt maximum = axisRelation.findSymbolicIntegerLexMax();
      upper = extractSingleAffineOptimum(maximum, maximumDomain);
    } else {
      IntegerRelation negatedAxisRelation = axisRelation;
      unsigned rangeColumn = negatedAxisRelation.getNumDomainVars();
      for (unsigned row = 0; row < negatedAxisRelation.getNumEqualities();
           ++row)
        negatedAxisRelation.atEq(row, rangeColumn) =
            -negatedAxisRelation.atEq(row, rangeColumn);
      for (unsigned row = 0; row < negatedAxisRelation.getNumInequalities();
           ++row)
        negatedAxisRelation.atIneq(row, rangeColumn) =
            -negatedAxisRelation.atIneq(row, rangeColumn);
      SymbolicLexOpt negatedMaximum =
          negatedAxisRelation.findSymbolicIntegerLexMin();
      upper = extractSingleAffineOptimum(negatedMaximum, maximumDomain);
      if (upper) {
        for (int64_t &coefficient : upper->coefficients)
          if (!checkedNegate(coefficient, coefficient))
            return std::nullopt;
        if (!checkedNegate(upper->constant, upper->constant))
          return std::nullopt;
      }
    }
    if (!lower || !upper || !minimumDomain.isEqual(maximumDomain))
      return std::nullopt;
    if (commonContext && !commonContext->isEqual(minimumDomain))
      return std::nullopt;
    commonContext = minimumDomain;
    if (!checkedAdd(upper->constant, 1, upper->constant))
      return std::nullopt;
    bounds.push_back({*lower, *upper});
  }

  if (!commonContext) {
    // Rank-zero output: its context is the exact projected domain.
    commonContext = domain;
  }
  if (commonContext->getNumDisjuncts() != 1)
    return std::nullopt;
  IntegerRelation box = liftContextToBox(commonContext->getDisjunct(0), bounds,
                                         numTiles, numSymbols);
  PresburgerSet boxSet{PresburgerRelation(box)};
  if (!domain.isEqual(boxSet))
    return std::nullopt;
  return SemanticDenseDomain(std::move(bounds), *commonContext);
}

/// Drop constraints that mention a physical input. The remaining relation is
/// the caller-declared logical iteration domain, before source feasibility can
/// clip it. A difference from the actual projected domain is implicit padding.
static PresburgerSet
getDeclaredLogicalDomain(const PresburgerRelation &normalized) {
  const IntegerRelation &source = normalized.getDisjunct(0);
  unsigned domainRank = normalized.getNumDomainVars();
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  unsigned numLocals = source.getNumLocalVars();
  PresburgerSpace setSpace =
      PresburgerSpace::getSetSpace(domainRank, numSymbols, numLocals);
  IntegerRelation result(setSpace);
  unsigned inputBegin = domainRank;
  unsigned sourceSymbolBegin = inputBegin + numInputs;
  unsigned resultSymbolBegin = domainRank;
  auto copyIfInputIndependent = [&](ArrayRef<DynamicAPInt> sourceRow,
                                    bool equality) {
    if (llvm::any_of(sourceRow.slice(inputBegin, numInputs),
                     [](const DynamicAPInt &value) { return value != 0; }))
      return;
    SmallVector<DynamicAPInt, 16> row(setSpace.getNumVars() + 1,
                                      DynamicAPInt(0));
    for (unsigned domain = 0; domain < domainRank; ++domain)
      row[domain] = sourceRow[domain];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      row[resultSymbolBegin + symbol] = sourceRow[sourceSymbolBegin + symbol];
    for (unsigned local = 0; local < numLocals; ++local)
      row[resultSymbolBegin + numSymbols + local] =
          sourceRow[sourceSymbolBegin + numSymbols + local];
    row.back() = sourceRow.back();
    if (equality)
      result.addEquality(row);
    else
      result.addInequality(row);
  };
  for (unsigned row = 0; row < source.getNumInequalities(); ++row)
    copyIfInputIndependent(source.getInequality(row), /*equality=*/false);
  for (unsigned row = 0; row < source.getNumEqualities(); ++row)
    copyIfInputIndependent(source.getEquality(row), /*equality=*/true);
  return PresburgerSet(PresburgerRelation(result));
}

static std::optional<ScheduleAffineExpr>
subtract(const ScheduleAffineExpr &lhs, const ScheduleAffineExpr &rhs) {
  ScheduleAffineExpr result;
  result.coefficients.resize(lhs.coefficients.size());
  for (unsigned i = 0; i < lhs.coefficients.size(); ++i)
    if (!checkedSub(lhs.coefficients[i], rhs.coefficients[i],
                    result.coefficients[i]))
      return std::nullopt;
  if (!checkedSub(lhs.constant, rhs.constant, result.constant))
    return std::nullopt;
  return result;
}

static bool addScaled(ScheduleAffineExpr &target,
                      const ScheduleAffineExpr &source, int64_t scale) {
  for (auto [dst, src] : llvm::zip(target.coefficients, source.coefficients)) {
    int64_t product;
    if (!checkedMul(src, scale, product) || !checkedAdd(dst, product, dst))
      return false;
  }
  int64_t product;
  return checkedMul(source.constant, scale, product) &&
         checkedAdd(target.constant, product, target.constant);
}

static DenseAxisBounds zeroBasedBounds(const ScheduleAffineExpr &extent) {
  ScheduleAffineExpr zero;
  zero.coefficients.resize(extent.coefficients.size(), 0);
  return {zero, extent};
}

static bool isIdentityPermutation(ArrayRef<unsigned> permutation) {
  return llvm::all_of(llvm::enumerate(permutation),
                      [](auto pair) { return pair.index() == pair.value(); });
}

static bool staticExtent(const DenseAxisBounds &bounds, int64_t &extent,
                         int64_t &lower) {
  if (!bounds.lowerInclusive.isConstant() ||
      !bounds.upperExclusive.isConstant())
    return false;
  lower = bounds.lowerInclusive.constant;
  return checkedSub(bounds.upperExclusive.constant, lower, extent) &&
         extent > 0;
}

static bool isDenseOneDimensionalImage(ArrayRef<int64_t> coefficients,
                                       ArrayRef<DenseAxisBounds> bounds) {
  SmallVector<std::pair<int64_t, int64_t>, 4> axes;
  for (auto [coefficient, bound] : llvm::zip(coefficients, bounds)) {
    if (coefficient == 0)
      continue;
    int64_t extent, lower;
    if (!staticExtent(bound, extent, lower))
      return false;
    axes.emplace_back(coefficient, extent);
  }
  llvm::sort(axes);
  int64_t reachable = 0;
  for (auto [coefficient, extent] : axes) {
    if (coefficient > reachable + 1)
      return false;
    int64_t contribution;
    if (!checkedMul(coefficient, extent - 1, contribution) ||
        !checkedAdd(reachable, contribution, reachable))
      return false;
  }
  return true;
}

/// Solve matrix * x = rhs over the integers. A sparse one-coordinate solution
/// is preferred when available; Smith normal form is the complete integer
/// feasibility test and supplies a particular solution otherwise.
static std::optional<SmallVector<int64_t, 4>>
solveIntegerSystem(ArrayRef<SmallVector<int64_t, 4>> matrix,
                   ArrayRef<int64_t> rhs) {
  unsigned rows = matrix.size();
  unsigned columns = rows == 0 ? 0 : matrix.front().size();
  if (rhs.size() != rows || llvm::any_of(matrix, [&](ArrayRef<int64_t> row) {
        return row.size() != columns;
      }))
    return std::nullopt;
  if (llvm::all_of(rhs, [](int64_t value) { return value == 0; }))
    return SmallVector<int64_t, 4>(columns, 0);

  std::optional<SmallVector<int64_t, 4>> sparse;
  std::optional<uint64_t> sparseMagnitude;
  for (unsigned column = 0; column < columns; ++column) {
    std::optional<int64_t> value;
    bool valid = true;
    for (unsigned row = 0; row < rows; ++row) {
      int64_t coefficient = matrix[row][column];
      if (coefficient == 0) {
        valid &= rhs[row] == 0;
        continue;
      }
      if (rhs[row] % coefficient != 0) {
        valid = false;
        break;
      }
      int64_t candidate = rhs[row] / coefficient;
      if (value && *value != candidate) {
        valid = false;
        break;
      }
      value = candidate;
    }
    if (!valid || !value)
      continue;
    SmallVector<int64_t, 4> solution(columns, 0);
    solution[column] = *value;
    uint64_t magnitude = *value < 0 ? static_cast<uint64_t>(-*value)
                                    : static_cast<uint64_t>(*value);
    if (!sparseMagnitude || magnitude < *sparseMagnitude) {
      sparse = std::move(solution);
      sparseMagnitude = magnitude;
    }
  }
  if (sparse)
    return sparse;

  IntMatrix coefficients(rows, columns);
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned column = 0; column < columns; ++column)
      coefficients(row, column) = matrix[row][column];
  auto [u, diagonal, v] = coefficients.computeSmithNormalForm();
  SmallVector<DynamicAPInt, 4> transformedRhs(rows, DynamicAPInt(0));
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned k = 0; k < rows; ++k)
      transformedRhs[row] += u(row, k) * rhs[k];

  SmallVector<DynamicAPInt, 4> y(columns, DynamicAPInt(0));
  unsigned diagonalSize = std::min(rows, columns);
  for (unsigned index = 0; index < diagonalSize; ++index) {
    if (diagonal(index, index) == 0) {
      if (transformedRhs[index] != 0)
        return std::nullopt;
      continue;
    }
    if (transformedRhs[index] % diagonal(index, index) != 0)
      return std::nullopt;
    y[index] = transformedRhs[index] / diagonal(index, index);
  }
  for (unsigned row = diagonalSize; row < rows; ++row)
    if (transformedRhs[row] != 0)
      return std::nullopt;

  SmallVector<int64_t, 4> solution(columns, 0);
  for (unsigned row = 0; row < columns; ++row) {
    DynamicAPInt value(0);
    for (unsigned column = 0; column < columns; ++column)
      value += v(row, column) * y[column];
    if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
        value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
      return std::nullopt;
    solution[row] = int64fromDynamicAPInt(value);
  }
  return solution;
}

static PresburgerRelation
buildNormalizeOutputStage(const PresburgerRelation &normalized,
                          ArrayRef<DenseAxisBounds> bounds, unsigned numTiles) {
  PresburgerSet domain = normalized.getDomainSet();
  IntegerRelation stage = domain.getDisjunct(0);
  unsigned domainRank = normalized.getNumDomainVars();
  unsigned numOutputs = domainRank - numTiles;
  unsigned numSymbols = normalized.getNumSymbolVars();
  stage.convertVarKind(VarKind::SetDim, 0, domainRank, VarKind::Domain, 0);
  stage.appendVar(VarKind::Range, domainRank);
  unsigned rangeBegin = domainRank;
  unsigned symbolBegin = 2 * domainRank;
  for (unsigned tile = 0; tile < numTiles; ++tile) {
    SmallVector<int64_t, 16> equality(stage.getNumCols(), 0);
    equality[rangeBegin + tile] = 1;
    equality[tile] = -1;
    stage.addEquality(equality);
  }
  for (unsigned output = 0; output < numOutputs; ++output) {
    SmallVector<int64_t, 16> equality(stage.getNumCols(), 0);
    equality[rangeBegin + numTiles + output] = 1;
    equality[numTiles + output] = -1;
    for (unsigned tile = 0; tile < numTiles; ++tile)
      equality[tile] = bounds[output].lowerInclusive.coefficients[tile];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      equality[symbolBegin + symbol] =
          bounds[output].lowerInclusive.coefficients[numTiles + symbol];
    equality.back() = bounds[output].lowerInclusive.constant;
    stage.addEquality(equality);
  }
  return PresburgerRelation(stage);
}

static PresburgerRelation
buildTemporalSliceStage(ArrayRef<ScheduleAffineExpr> offsets, unsigned numTiles,
                        unsigned numSymbols) {
  unsigned numOutputs = offsets.size();
  PresburgerSpace space = PresburgerSpace::getRelationSpace(
      numTiles + numOutputs, numOutputs, numSymbols);
  IntegerRelation stage(space);
  unsigned rangeBegin = numTiles + numOutputs;
  unsigned symbolBegin = rangeBegin + numOutputs;
  for (unsigned output = 0; output < numOutputs; ++output) {
    SmallVector<int64_t, 16> equality(space.getNumVars() + 1, 0);
    equality[rangeBegin + output] = 1;
    equality[numTiles + output] = -1;
    for (unsigned tile = 0; tile < numTiles; ++tile)
      equality[tile] = -offsets[output].coefficients[tile];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      equality[symbolBegin + symbol] =
          -offsets[output].coefficients[numTiles + symbol];
    equality.back() = -offsets[output].constant;
    stage.addEquality(equality);
  }
  return PresburgerRelation(stage);
}

static PresburgerRelation buildTransposeStage(ArrayRef<unsigned> permutation,
                                              unsigned numSymbols) {
  unsigned rank = permutation.size();
  PresburgerSpace space =
      PresburgerSpace::getRelationSpace(rank, rank, numSymbols);
  IntegerRelation stage(space);
  for (unsigned result = 0; result < rank; ++result) {
    SmallVector<int64_t, 16> equality(space.getNumVars() + 1, 0);
    equality[rank + result] = 1;
    equality[permutation[result]] = -1;
    stage.addEquality(equality);
  }
  return PresburgerRelation(stage);
}

static PresburgerRelation
buildWindowStage(ArrayRef<SmallVector<int64_t, 4>> matrix,
                 unsigned numSymbols) {
  unsigned numInputs = matrix.size();
  unsigned numOutputs = numInputs == 0 ? 0 : matrix.front().size();
  PresburgerSpace space =
      PresburgerSpace::getRelationSpace(numOutputs, numInputs, numSymbols);
  IntegerRelation stage(space);
  for (unsigned input = 0; input < numInputs; ++input) {
    SmallVector<int64_t, 16> equality(space.getNumVars() + 1, 0);
    equality[numOutputs + input] = 1;
    for (unsigned output = 0; output < numOutputs; ++output)
      equality[output] = -matrix[input][output];
    stage.addEquality(equality);
  }
  return PresburgerRelation(stage);
}

static PresburgerRelation buildCropStage(ArrayRef<int64_t> offsets,
                                         unsigned numSymbols) {
  unsigned rank = offsets.size();
  PresburgerSpace space =
      PresburgerSpace::getRelationSpace(rank, rank, numSymbols);
  IntegerRelation stage(space);
  for (unsigned axis = 0; axis < rank; ++axis) {
    SmallVector<int64_t, 16> equality(space.getNumVars() + 1, 0);
    equality[rank + axis] = 1;
    equality[axis] = -1;
    equality.back() = -offsets[axis];
    stage.addEquality(equality);
  }
  return PresburgerRelation(stage);
}

static std::optional<TransformationSchedule>
tryDirectAffine(const PresburgerRelation &normalized, unsigned numTiles,
                SynthesisState &state) {
  if (!state.beginCandidate())
    return std::nullopt;
  const IntegerRelation &relation = normalized.getDisjunct(0);
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  unsigned inputBegin = numTiles + numOutputs;
  unsigned symbolBegin = inputBegin + numInputs;

  std::optional<SemanticDenseDomain> denseDomain =
      deriveSemanticDenseDomain(normalized, numTiles);
  if (!denseDomain)
    return std::nullopt;
  if (!normalized.getDomainSet().isEqual(
          getDeclaredLogicalDomain(normalized))) {
    state.sawImplicitPadding = true;
    return std::nullopt;
  }
  ArrayRef<DenseAxisBounds> outputBounds = denseDomain->bounds;
  std::optional<SmallVector<SmallVector<int64_t, 16>, 8>> canonicalRows =
      getCanonicalEqualityRows(relation);
  if (!canonicalRows)
    return std::nullopt;

  // A dense carrier can box holes in an access footprint, but the physical
  // source itself must still be an explicitly bounded Cartesian domain.
  for (unsigned input = 0; input < numInputs; ++input)
    if (!extractBounds(relation, inputBegin + input, numTiles, numOutputs,
                       numInputs))
      return std::nullopt;
  for (unsigned r = 0; r < relation.getNumInequalities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getInequality64(r);
    unsigned outputUses =
        llvm::count_if(ArrayRef<int64_t>(row).slice(numTiles, numOutputs),
                       [](int64_t coefficient) { return coefficient != 0; });
    unsigned inputUses =
        llvm::count_if(ArrayRef<int64_t>(row).slice(inputBegin, numInputs),
                       [](int64_t coefficient) { return coefficient != 0; });
    if (inputUses > 1 || (inputUses != 0 && outputUses != 0))
      return std::nullopt;
  }

  SmallVector<ScheduleAffineExpr, 4> origins(numInputs);
  SmallVector<SmallVector<int64_t, 4>, 4> matrix(
      numInputs, SmallVector<int64_t, 4>(numOutputs, 0));
  for (unsigned input = 0; input < numInputs; ++input) {
    bool found = false;
    for (ArrayRef<int64_t> row : *canonicalRows) {
      int64_t pivot = row[inputBegin + input];
      if (pivot != 1 && pivot != -1)
        continue;
      bool otherInput = false;
      for (unsigned i = 0; i < numInputs; ++i)
        otherInput |= i != input && row[inputBegin + i] != 0;
      if (otherInput)
        continue;
      if (hasAnyNonZero(row, symbolBegin + numSymbols,
                        symbolBegin + numSymbols + relation.getNumLocalVars()))
        continue;

      ScheduleAffineExpr origin;
      origin.coefficients.resize(numTiles + numSymbols, 0);
      for (unsigned i = 0; i < numTiles; ++i)
        origin.coefficients[i] = -row[i] / pivot;
      for (unsigned i = 0; i < numSymbols; ++i)
        origin.coefficients[numTiles + i] = -row[symbolBegin + i] / pivot;
      origin.constant = -row.back() / pivot;
      for (unsigned i = 0; i < numOutputs; ++i) {
        int64_t coefficient = -row[numTiles + i] / pivot;
        if (coefficient < 0 || static_cast<uint64_t>(coefficient) >
                                   state.options.maxParameterMagnitude)
          return std::nullopt;
        matrix[input][i] = coefficient;
      }
      if (llvm::count_if(matrix[input], [](int64_t coefficient) {
            return coefficient != 0;
          }) > state.options.maxWindowRank)
        return std::nullopt;
      origins[input] = std::move(origin);
      found = true;
      break;
    }
    if (!found)
      return std::nullopt;
  }

  // Broadcast is outside the v1 view grammar.
  for (unsigned output = 0; output < numOutputs; ++output) {
    unsigned users = 0;
    for (unsigned input = 0; input < numInputs; ++input)
      users += matrix[input][output] != 0;
    if (users != 1)
      return std::nullopt;
  }

  // Factor every dynamic physical origin through the logical-to-input matrix.
  // This is exactly the condition for moving tile/symbol dependence into a
  // temporal slice in logical coordinates. SNF proves integer solvability.
  SmallVector<ScheduleAffineExpr, 4> temporalOrigins(numOutputs);
  for (unsigned output = 0; output < numOutputs; ++output) {
    temporalOrigins[output] = outputBounds[output].lowerInclusive;
    temporalOrigins[output].constant = 0;
  }
  for (unsigned context = 0; context < numTiles + numSymbols; ++context) {
    SmallVector<int64_t, 4> rhs(numInputs);
    for (unsigned input = 0; input < numInputs; ++input)
      rhs[input] = origins[input].coefficients[context];
    std::optional<SmallVector<int64_t, 4>> delta =
        solveIntegerSystem(matrix, rhs);
    if (!delta)
      return std::nullopt;
    for (unsigned output = 0; output < numOutputs; ++output)
      if (!checkedAdd(temporalOrigins[output].coefficients[context],
                      (*delta)[output],
                      temporalOrigins[output].coefficients[context]) ||
          temporalOrigins[output].coefficients[context] ==
              std::numeric_limits<int64_t>::min())
        return std::nullopt;
  }

  CropStep crop;
  crop.offsets.resize(numInputs);
  for (unsigned input = 0; input < numInputs; ++input) {
    crop.offsets[input] = origins[input].constant;
    for (unsigned output = 0; output < numOutputs; ++output) {
      int64_t contribution;
      if (!checkedMul(matrix[input][output],
                      outputBounds[output].lowerInclusive.constant,
                      contribution) ||
          !checkedAdd(crop.offsets[input], contribution, crop.offsets[input]))
        return std::nullopt;
    }
    if (crop.offsets[input] == std::numeric_limits<int64_t>::min())
      return std::nullopt;
  }

  SmallVector<unsigned, 4> groupedAxes;
  for (unsigned input = 0; input < numInputs; ++input)
    for (unsigned output = 0; output < numOutputs; ++output)
      if (matrix[input][output] != 0)
        groupedAxes.push_back(output);
  bool hasWindow = false;
  for (unsigned input = 0; input < numInputs; ++input) {
    unsigned contributions = llvm::count_if(
        matrix[input], [](int64_t coefficient) { return coefficient != 0; });
    hasWindow |= contributions != 1;
    hasWindow |= llvm::any_of(matrix[input], [](int64_t coefficient) {
      return coefficient != 0 && coefficient != 1;
    });
  }
  // A generalized window already carries an arbitrary axis matrix, so adding
  // a transpose would increase abstract operation count. A pure permutation,
  // however, is represented by Transpose rather than disguising it as Window.
  bool hasTranspose = !hasWindow && !isIdentityPermutation(groupedAxes);
  SmallVector<SmallVector<int64_t, 4>, 4> groupedMatrix = matrix;
  if (hasTranspose)
    for (unsigned input = 0; input < numInputs; ++input)
      for (unsigned result = 0; result < numOutputs; ++result)
        groupedMatrix[input][result] = matrix[input][groupedAxes[result]];

  SmallVector<SchedulePrimitive, 6> proofStages;
  auto appendStage = [&](SchedulePrimitiveKind kind,
                         const PresburgerRelation &relation) {
    proofStages.emplace_back(kind, relation);
  };
  PresburgerRelation normalizeStage =
      buildNormalizeOutputStage(normalized, outputBounds, numTiles);
  appendStage(SchedulePrimitiveKind::NormalizeOutput, normalizeStage);
  PresburgerRelation reconstructed = normalizeStage;
  PresburgerRelation temporalStage =
      buildTemporalSliceStage(temporalOrigins, numTiles, numSymbols);
  reconstructed.compose(temporalStage);
  appendStage(SchedulePrimitiveKind::TemporalSlice, temporalStage);
  if (hasTranspose) {
    PresburgerRelation transposeStage =
        buildTransposeStage(groupedAxes, numSymbols);
    reconstructed.compose(transposeStage);
    appendStage(SchedulePrimitiveKind::Transpose, transposeStage);
  }
  PresburgerRelation windowStage = buildWindowStage(groupedMatrix, numSymbols);
  reconstructed.compose(windowStage);
  appendStage(SchedulePrimitiveKind::Window, windowStage);
  PresburgerRelation cropStage = buildCropStage(crop.offsets, numSymbols);
  reconstructed.compose(cropStage);
  appendStage(SchedulePrimitiveKind::Crop, cropStage);

  std::optional<bool> equal = state.proveEqual(normalized, reconstructed);
  if (!equal || !*equal)
    return std::nullopt;

  TransformationSchedule schedule(numTiles, normalized, reconstructed);
  schedule.proofStages = std::move(proofStages);
  SmallVector<DenseAxisBounds, 4> localBounds;
  localBounds.reserve(numOutputs);
  for (const DenseAxisBounds &bounds : outputBounds) {
    std::optional<ScheduleAffineExpr> extent =
        subtract(bounds.upperExclusive, bounds.lowerInclusive);
    if (!extent)
      return std::nullopt;
    schedule.localOutputShape.axes.push_back(zeroBasedBounds(*extent));
    localBounds.push_back(zeroBasedBounds(*extent));
  }

  bool hasCrop =
      llvm::any_of(crop.offsets, [](int64_t offset) { return offset != 0; });
  bool hasSlice =
      llvm::any_of(temporalOrigins, [](const ScheduleAffineExpr &e) {
        return !e.isConstant() || e.constant != 0;
      });
  if (hasCrop)
    schedule.crop = std::move(crop);
  if (hasSlice)
    schedule.temporalSlice = TemporalSliceStep{temporalOrigins};

  if (hasWindow)
    schedule.window = WindowStep{groupedMatrix};

  if (hasTranspose)
    schedule.transpose = TransposeStep{groupedAxes};

  schedule.localInputCarrier.shape.axes.reserve(numInputs);
  for (unsigned input = 0; input < numInputs; ++input) {
    ScheduleAffineExpr extent;
    extent.coefficients.resize(numTiles + numSymbols, 0);
    extent.constant = 1;
    for (unsigned output = 0; output < numOutputs; ++output) {
      std::optional<ScheduleAffineExpr> contribution =
          subtract(localBounds[output].upperExclusive,
                   localBounds[output].lowerInclusive);
      if (!contribution ||
          !checkedAdd(contribution->constant, -1, contribution->constant) ||
          !addScaled(extent, *contribution, matrix[input][output]))
        return std::nullopt;
      if (matrix[input][output] != 0)
        schedule.decomposition.axes.push_back(
            {output, input, matrix[input][output]});
    }
    schedule.localInputCarrier.shape.axes.push_back(zeroBasedBounds(extent));
    schedule.localInputCarrier.mayContainUnobservedElements |=
        !isDenseOneDimensionalImage(matrix[input], localBounds);
  }
  return schedule;
}

static std::optional<TransformationSchedule>
tryStaticReshape(const PresburgerRelation &normalized, unsigned numTiles,
                 SynthesisState &state, bool &sawDynamicShape) {
  if (!state.beginCandidate())
    return std::nullopt;
  const IntegerRelation &relation = normalized.getDisjunct(0);
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned inputBegin = numTiles + numOutputs;

  SmallVector<ExtractedBounds, 4> outputBounds;
  SmallVector<ExtractedBounds, 4> inputBounds;
  SmallVector<int64_t, 4> outputExtents, inputExtents;
  SmallVector<int64_t, 4> outputLowers, inputLowers;
  for (unsigned i = 0; i < numOutputs; ++i) {
    auto bound =
        extractBounds(relation, numTiles + i, numTiles, numOutputs, numInputs);
    if (!bound)
      return std::nullopt;
    int64_t extent, lower;
    if (!staticExtent(bound->bounds, extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    outputBounds.push_back(*bound);
    outputExtents.push_back(extent);
    outputLowers.push_back(lower);
  }
  for (unsigned i = 0; i < numInputs; ++i) {
    auto bound = extractBounds(relation, inputBegin + i, numTiles, numOutputs,
                               numInputs);
    if (!bound)
      return std::nullopt;
    int64_t extent, lower;
    if (!staticExtent(bound->bounds, extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    inputBounds.push_back(*bound);
    inputExtents.push_back(extent);
    inputLowers.push_back(lower);
  }

  int64_t inputVolume = 1, outputVolume = 1;
  for (int64_t extent : inputExtents)
    if (!checkedMul(inputVolume, extent, inputVolume))
      return std::nullopt;
  for (int64_t extent : outputExtents)
    if (!checkedMul(outputVolume, extent, outputVolume))
      return std::nullopt;
  if (inputVolume != outputVolume)
    return std::nullopt;

  SmallVector<int64_t, 4> inputStrides(numInputs, 1);
  SmallVector<int64_t, 4> outputStrides(numOutputs, 1);
  for (unsigned i = numInputs; i-- > 1;)
    if (!checkedMul(inputStrides[i], inputExtents[i], inputStrides[i - 1]))
      return std::nullopt;
  for (unsigned i = numOutputs; i-- > 1;)
    if (!checkedMul(outputStrides[i], outputExtents[i], outputStrides[i - 1]))
      return std::nullopt;

  PresburgerSpace space = normalized.getSpace();
  IntegerRelation candidate(space);
  IntegerRelation unclippedCandidate(space);
  for (unsigned r = 0; r < relation.getNumInequalities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getInequality64(r);
    if (rowHasOnlyContextVariables(row, numTiles, numOutputs, numInputs)) {
      candidate.addInequality(row);
      unclippedCandidate.addInequality(row);
    }
  }
  for (const ExtractedBounds &bound : outputBounds) {
    candidate.addInequality(relation.getInequality64(bound.lowerRow));
    candidate.addInequality(relation.getInequality64(bound.upperRow));
    unclippedCandidate.addInequality(relation.getInequality64(bound.lowerRow));
    unclippedCandidate.addInequality(relation.getInequality64(bound.upperRow));
  }
  for (const ExtractedBounds &bound : inputBounds) {
    candidate.addInequality(relation.getInequality64(bound.lowerRow));
    candidate.addInequality(relation.getInequality64(bound.upperRow));
  }
  for (unsigned r = 0; r < relation.getNumEqualities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getEquality64(r);
    if (rowHasOnlyContextVariables(row, numTiles, numOutputs, numInputs)) {
      candidate.addEquality(row);
      unclippedCandidate.addEquality(row);
    }
  }
  SmallVector<int64_t, 16> address(space.getNumVars() + 1, 0);
  for (unsigned i = 0; i < numInputs; ++i) {
    address[inputBegin + i] = inputStrides[i];
    int64_t term;
    if (!checkedMul(inputLowers[i], inputStrides[i], term) ||
        !checkedSub(address.back(), term, address.back()))
      return std::nullopt;
  }
  for (unsigned i = 0; i < numOutputs; ++i) {
    address[numTiles + i] = -outputStrides[i];
    int64_t term;
    if (!checkedMul(outputLowers[i], outputStrides[i], term) ||
        !checkedAdd(address.back(), term, address.back()))
      return std::nullopt;
  }
  candidate.addEquality(address);
  unclippedCandidate.addEquality(address);
  PresburgerRelation reconstructed(candidate);
  PresburgerRelation unclipped(unclippedCandidate);
  if (!normalized.getDomainSet().isEqual(unclipped.getDomainSet())) {
    state.sawImplicitPadding |=
        !hasLogicalOutputCoupling(relation, numTiles, numOutputs, numInputs);
    return std::nullopt;
  }
  std::optional<bool> equal = state.proveEqual(normalized, reconstructed);
  if (!equal || !*equal)
    return std::nullopt;
  TransformationSchedule schedule(numTiles, normalized, reconstructed);
  for (int64_t extent : outputExtents) {
    ScheduleAffineExpr expr;
    expr.coefficients.resize(numTiles + normalized.getNumSymbolVars(), 0);
    expr.constant = extent;
    schedule.localOutputShape.axes.push_back(zeroBasedBounds(expr));
  }
  for (int64_t extent : inputExtents) {
    ScheduleAffineExpr expr;
    expr.coefficients.resize(numTiles + normalized.getNumSymbolVars(), 0);
    expr.constant = extent;
    schedule.localInputCarrier.shape.axes.push_back(zeroBasedBounds(expr));
  }
  schedule.basisTransition.emplace(inputExtents, outputExtents, reconstructed);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::BasisTransition,
                                    reconstructed);
  return schedule;
}

/// Recognize a static source reshape to one row-major axis followed by an
/// affine window and temporal slice.  This is the canonical mixed schedule for
/// relations that cannot express each physical input coordinate affinely
/// without quotient/remainder operations.
static std::optional<TransformationSchedule>
tryLinearizedAffine(const PresburgerRelation &normalized, unsigned numTiles,
                    SynthesisState &state, bool &sawDynamicShape) {
  if (!state.beginCandidate())
    return std::nullopt;
  const IntegerRelation &relation = normalized.getDisjunct(0);
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  if (numInputs == 0 || numOutputs == 0)
    return std::nullopt;
  unsigned inputBegin = numTiles + numOutputs;
  unsigned symbolBegin = inputBegin + numInputs;

  SmallVector<ExtractedBounds, 4> outputBounds;
  for (unsigned output = 0; output < numOutputs; ++output) {
    auto bound = extractBounds(relation, numTiles + output, numTiles,
                               numOutputs, numInputs);
    if (!bound)
      return std::nullopt;
    outputBounds.push_back(*bound);
  }

  SmallVector<ExtractedBounds, 4> inputBounds;
  SmallVector<int64_t, 4> inputExtents, inputLowers;
  for (unsigned input = 0; input < numInputs; ++input) {
    auto bound = extractBounds(relation, inputBegin + input, numTiles,
                               numOutputs, numInputs);
    if (!bound)
      return std::nullopt;
    int64_t extent, lower;
    if (!staticExtent(bound->bounds, extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    inputBounds.push_back(*bound);
    inputExtents.push_back(extent);
    inputLowers.push_back(lower);
  }

  int64_t inputVolume = 1;
  for (int64_t extent : inputExtents)
    if (!checkedMul(inputVolume, extent, inputVolume))
      return std::nullopt;
  SmallVector<int64_t, 4> inputStrides(numInputs, 1);
  for (unsigned input = numInputs; input-- > 1;)
    if (!checkedMul(inputStrides[input], inputExtents[input],
                    inputStrides[input - 1]))
      return std::nullopt;

  ScheduleAffineExpr origin;
  origin.coefficients.resize(numTiles + numSymbols, 0);
  SmallVector<int64_t, 4> outputCoefficients(numOutputs, 0);
  bool foundAddress = false;
  for (unsigned r = 0; r < relation.getNumEqualities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getEquality64(r);
    int64_t sign = row[inputBegin] == inputStrides[0]    ? 1
                   : row[inputBegin] == -inputStrides[0] ? -1
                                                         : 0;
    if (sign == 0)
      continue;
    bool expectedInput = true;
    for (unsigned input = 0; input < numInputs; ++input)
      expectedInput &= row[inputBegin + input] == sign * inputStrides[input];
    if (!expectedInput)
      continue;

    for (unsigned tile = 0; tile < numTiles; ++tile)
      origin.coefficients[tile] = -row[tile] / sign;
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      origin.coefficients[numTiles + symbol] =
          -row[symbolBegin + symbol] / sign;
    origin.constant = -row.back() / sign;
    for (unsigned input = 0; input < numInputs; ++input) {
      int64_t lowerOffset;
      if (!checkedMul(inputLowers[input], inputStrides[input], lowerOffset) ||
          !checkedSub(origin.constant, lowerOffset, origin.constant))
        return std::nullopt;
    }
    for (unsigned output = 0; output < numOutputs; ++output) {
      int64_t coefficient = -row[numTiles + output] / sign;
      if (coefficient <= 0 || static_cast<uint64_t>(coefficient) >
                                  state.options.maxParameterMagnitude)
        return std::nullopt;
      outputCoefficients[output] = coefficient;
    }
    foundAddress = true;
    break;
  }
  if (!foundAddress || numOutputs > state.options.maxWindowRank)
    return std::nullopt;

  PresburgerSpace space = normalized.getSpace();
  IntegerRelation candidate(space);
  IntegerRelation unclippedCandidate(space);
  for (unsigned r = 0; r < relation.getNumInequalities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getInequality64(r);
    if (rowHasOnlyContextVariables(row, numTiles, numOutputs, numInputs)) {
      candidate.addInequality(row);
      unclippedCandidate.addInequality(row);
    }
  }
  for (const ExtractedBounds &bound : outputBounds) {
    candidate.addInequality(relation.getInequality64(bound.lowerRow));
    candidate.addInequality(relation.getInequality64(bound.upperRow));
    unclippedCandidate.addInequality(relation.getInequality64(bound.lowerRow));
    unclippedCandidate.addInequality(relation.getInequality64(bound.upperRow));
  }
  for (const ExtractedBounds &bound : inputBounds) {
    candidate.addInequality(relation.getInequality64(bound.lowerRow));
    candidate.addInequality(relation.getInequality64(bound.upperRow));
  }
  for (unsigned r = 0; r < relation.getNumEqualities(); ++r) {
    SmallVector<int64_t, 16> row = relation.getEquality64(r);
    if (rowHasOnlyContextVariables(row, numTiles, numOutputs, numInputs)) {
      candidate.addEquality(row);
      unclippedCandidate.addEquality(row);
    }
  }
  SmallVector<int64_t, 16> address(space.getNumVars() + 1, 0);
  for (unsigned input = 0; input < numInputs; ++input)
    address[inputBegin + input] = inputStrides[input];
  for (unsigned tile = 0; tile < numTiles; ++tile)
    address[tile] = -origin.coefficients[tile];
  for (unsigned output = 0; output < numOutputs; ++output)
    address[numTiles + output] = -outputCoefficients[output];
  for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
    address[symbolBegin + symbol] = -origin.coefficients[numTiles + symbol];
  int64_t physicalLowerOffset = 0;
  for (unsigned input = 0; input < numInputs; ++input) {
    int64_t term;
    if (!checkedMul(inputLowers[input], inputStrides[input], term) ||
        !checkedAdd(physicalLowerOffset, term, physicalLowerOffset))
      return std::nullopt;
  }
  int64_t negatedOrigin, negatedPhysicalLower;
  if (!checkedNegate(origin.constant, negatedOrigin) ||
      !checkedNegate(physicalLowerOffset, negatedPhysicalLower) ||
      !checkedAdd(negatedOrigin, negatedPhysicalLower, address.back()))
    return std::nullopt;
  candidate.addEquality(address);
  unclippedCandidate.addEquality(address);
  PresburgerRelation reconstructed(candidate);
  PresburgerRelation unclipped(unclippedCandidate);
  if (!normalized.getDomainSet().isEqual(unclipped.getDomainSet())) {
    state.sawImplicitPadding |=
        !hasLogicalOutputCoupling(relation, numTiles, numOutputs, numInputs);
    return std::nullopt;
  }

  TransformationSchedule schedule(numTiles, normalized, reconstructed);
  SmallVector<DenseAxisBounds, 4> localBounds;
  for (const ExtractedBounds &bound : outputBounds) {
    std::optional<ScheduleAffineExpr> extent =
        subtract(bound.bounds.upperExclusive, bound.bounds.lowerInclusive);
    if (!extent)
      return std::nullopt;
    localBounds.push_back(zeroBasedBounds(*extent));
    schedule.localOutputShape.axes.push_back(zeroBasedBounds(*extent));
  }
  // The basis transition itself is tile independent: z is a zero-based
  // row-major coordinate over the physical source.
  PresburgerSpace basisSpace =
      PresburgerSpace::getRelationSpace(1, numInputs, numSymbols);
  IntegerRelation basisRelation(basisSpace);
  SmallVector<int64_t, 16> row(basisSpace.getNumVars() + 1, 0);
  row[0] = 1;
  basisRelation.addInequality(row);
  row.assign(basisSpace.getNumVars() + 1, 0);
  row[0] = -1;
  row.back() = inputVolume - 1;
  basisRelation.addInequality(row);
  for (unsigned input = 0; input < numInputs; ++input) {
    row.assign(basisSpace.getNumVars() + 1, 0);
    row[1 + input] = 1;
    row.back() = -inputLowers[input];
    basisRelation.addInequality(row);
    row.assign(basisSpace.getNumVars() + 1, 0);
    row[1 + input] = -1;
    if (!checkedAdd(inputLowers[input], inputExtents[input], row.back()) ||
        !checkedAdd(row.back(), -1, row.back()))
      return std::nullopt;
    basisRelation.addInequality(row);
  }
  row.assign(basisSpace.getNumVars() + 1, 0);
  row[0] = -1;
  for (unsigned input = 0; input < numInputs; ++input) {
    row[1 + input] = inputStrides[input];
    int64_t term;
    if (!checkedMul(inputLowers[input], inputStrides[input], term) ||
        !checkedSub(row.back(), term, row.back()))
      return std::nullopt;
  }
  basisRelation.addEquality(row);
  PresburgerRelation basis(basisRelation);
  schedule.basisTransition.emplace(inputExtents,
                                   ArrayRef<int64_t>(&inputVolume, 1), basis);

  SmallVector<SmallVector<int64_t, 4>, 4> windowMatrix{outputCoefficients};
  SmallVector<ScheduleAffineExpr, 4> temporalOrigins(numOutputs);
  for (unsigned output = 0; output < numOutputs; ++output) {
    temporalOrigins[output] = outputBounds[output].bounds.lowerInclusive;
    temporalOrigins[output].constant = 0;
  }
  for (unsigned context = 0; context < numTiles + numSymbols; ++context) {
    SmallVector<int64_t, 1> rhs{origin.coefficients[context]};
    std::optional<SmallVector<int64_t, 4>> delta =
        solveIntegerSystem(windowMatrix, rhs);
    if (!delta)
      return std::nullopt;
    for (unsigned output = 0; output < numOutputs; ++output)
      if (!checkedAdd(temporalOrigins[output].coefficients[context],
                      (*delta)[output],
                      temporalOrigins[output].coefficients[context]) ||
          temporalOrigins[output].coefficients[context] ==
              std::numeric_limits<int64_t>::min())
        return std::nullopt;
  }

  int64_t cropOffset = origin.constant;
  for (unsigned output = 0; output < numOutputs; ++output) {
    int64_t contribution;
    if (!checkedMul(outputCoefficients[output],
                    outputBounds[output].bounds.lowerInclusive.constant,
                    contribution) ||
        !checkedAdd(cropOffset, contribution, cropOffset))
      return std::nullopt;
  }
  if (cropOffset == std::numeric_limits<int64_t>::min())
    return std::nullopt;

  SmallVector<DenseAxisBounds, 4> denseOutputBounds;
  for (const ExtractedBounds &bound : outputBounds)
    denseOutputBounds.push_back(bound.bounds);
  PresburgerRelation normalizeStage =
      buildNormalizeOutputStage(normalized, denseOutputBounds, numTiles);
  PresburgerRelation factorized = normalizeStage;
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::NormalizeOutput,
                                    normalizeStage);
  PresburgerRelation temporalStage =
      buildTemporalSliceStage(temporalOrigins, numTiles, numSymbols);
  factorized.compose(temporalStage);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::TemporalSlice,
                                    temporalStage);
  PresburgerRelation windowStage = buildWindowStage(windowMatrix, numSymbols);
  factorized.compose(windowStage);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::Window, windowStage);
  PresburgerRelation cropStage = buildCropStage({cropOffset}, numSymbols);
  factorized.compose(cropStage);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::Crop, cropStage);
  factorized.compose(basis);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::BasisTransition,
                                    basis);
  std::optional<bool> equal = state.proveEqual(normalized, factorized);
  if (!equal || !*equal)
    return std::nullopt;
  schedule.reconstructedAccess = factorized;

  CropStep crop;
  crop.offsets.push_back(cropOffset);
  if (cropOffset != 0)
    schedule.crop = crop;
  if (llvm::any_of(temporalOrigins, [](const ScheduleAffineExpr &expression) {
        return !expression.isConstant() || expression.constant != 0;
      }))
    schedule.temporalSlice = TemporalSliceStep{temporalOrigins};
  if (numOutputs != 1 || outputCoefficients[0] != 1)
    schedule.window = WindowStep{{outputCoefficients}};

  ScheduleAffineExpr carrierExtent;
  carrierExtent.coefficients.resize(numTiles + numSymbols, 0);
  carrierExtent.constant = 1;
  for (unsigned output = 0; output < numOutputs; ++output) {
    std::optional<ScheduleAffineExpr> extent = subtract(
        localBounds[output].upperExclusive, localBounds[output].lowerInclusive);
    if (!extent || !checkedAdd(extent->constant, -1, extent->constant) ||
        !addScaled(carrierExtent, *extent, outputCoefficients[output]))
      return std::nullopt;
    schedule.decomposition.axes.push_back(
        {output, 0, outputCoefficients[output]});
  }
  schedule.localInputCarrier.shape.axes.push_back(
      zeroBasedBounds(carrierExtent));
  schedule.localInputCarrier.mayContainUnobservedElements =
      !isDenseOneDimensionalImage(outputCoefficients, localBounds);

  return schedule;
}

static ScheduleSynthesisResult makeFailure(ScheduleSynthesisStatus status,
                                           llvm::StringRef diagnostic,
                                           const SynthesisState &state) {
  return {status, std::nullopt, diagnostic.str(), state.candidates,
          state.proofs};
}

static void finalizeSchedule(TransformationSchedule &schedule) {
  schedule.cost.basisTransitions = schedule.basisTransition.has_value();
  schedule.cost.crops = schedule.crop.has_value();
  schedule.cost.windows = schedule.window.has_value();
  schedule.cost.transposes = schedule.transpose.has_value();
  schedule.cost.temporalSlices = schedule.temporalSlice.has_value();
  // The current search orders canonical forms by a target-independent
  // heuristic, but does not enumerate every factorization/permutation. Never
  // claim an optimality proof merely because complete-bounded failure reporting
  // was requested.
  schedule.provenOptimalWithinBudget = false;
}

} // namespace

bool ScheduleAffineExpr::isConstant() const {
  return llvm::all_of(coefficients,
                      [](int64_t coefficient) { return coefficient == 0; });
}

bool ScheduleAffineExpr::operator==(const ScheduleAffineExpr &other) const {
  return coefficients == other.coefficients && constant == other.constant;
}

unsigned ScheduleCost::getOperationCount() const {
  return basisTransitions + crops + windows + transposes + temporalSlices;
}

BasisTransitionStep::BasisTransitionStep(
    ArrayRef<int64_t> sourceExtents, ArrayRef<int64_t> resultExtents,
    const PresburgerRelation &resultToSource)
    : sourceExtents(sourceExtents.begin(), sourceExtents.end()),
      resultExtents(resultExtents.begin(), resultExtents.end()),
      resultToSource(resultToSource) {}

TransformationSchedule::TransformationSchedule(
    unsigned numTileVariables, const PresburgerRelation &normalizedAccess,
    const PresburgerRelation &reconstructedAccess)
    : numTileVariables(numTileVariables), normalizedAccess(normalizedAccess),
      reconstructedAccess(reconstructedAccess) {}

llvm::StringRef
presburger::stringifyScheduleSynthesisStatus(ScheduleSynthesisStatus status) {
  switch (status) {
  case ScheduleSynthesisStatus::Success:
    return "success";
  case ScheduleSynthesisStatus::InvalidRelation:
    return "invalid relation";
  case ScheduleSynthesisStatus::UnsupportedPiecewiseRelation:
    return "piecewise relation is unsupported";
  case ScheduleSynthesisStatus::UnsupportedLocalDivision:
    return "unresolved local division is unsupported";
  case ScheduleSynthesisStatus::UnsupportedDynamicRadix:
    return "dynamic radix decomposition needs a usable witness";
  case ScheduleSynthesisStatus::UnsupportedImplicitPadding:
    return "implicit padding is unsupported";
  case ScheduleSynthesisStatus::NoCandidateFound:
    return "no candidate found";
  case ScheduleSynthesisStatus::NotRepresentableWithinGrammar:
    return "not representable within the bounded grammar";
  case ScheduleSynthesisStatus::SearchBudgetExceeded:
    return "search budget exceeded";
  case ScheduleSynthesisStatus::ProofBudgetExceeded:
    return "proof budget exceeded";
  }
  llvm_unreachable("unknown synthesis status");
}

ScheduleSynthesisResult presburger::synthesizeIndexRelationSchedule(
    const PresburgerRelation &access, unsigned numTileVariables,
    const ScheduleSynthesisOptions &options) {
  SynthesisState state{options};
  if (access.getNumDisjuncts() == 0)
    return makeFailure(ScheduleSynthesisStatus::InvalidRelation,
                       "the relation is empty", state);
  if (access.getNumDisjuncts() != 1)
    return makeFailure(ScheduleSynthesisStatus::UnsupportedPiecewiseRelation,
                       "the relation must have exactly one disjunct", state);
  if (numTileVariables > access.getNumDomainVars() ||
      access.getNumDomainVars() - numTileVariables > options.maxRank ||
      access.getNumRangeVars() > options.maxRank)
    return makeFailure(ScheduleSynthesisStatus::InvalidRelation,
                       "invalid tile count or rank exceeds maxRank", state);
  // Turn existential variables into explicit floordiv witnesses before
  // canonicalization. This may split a convex input into several disjuncts;
  // v1 deliberately rejects that piecewise result.
  PresburgerRelation divNormalized = access.computeReprWithOnlyDivLocals();
  if (divNormalized.getNumDisjuncts() != 1 || !divNormalized.hasOnlyDivLocals())
    return makeFailure(ScheduleSynthesisStatus::UnsupportedLocalDivision,
                       "local-variable normalization is piecewise or leaves "
                       "a non-division local",
                       state);
  if (!hasSupportedCoefficients(divNormalized.getDisjunct(0)))
    return makeFailure(ScheduleSynthesisStatus::InvalidRelation,
                       "relation coefficients exceed the safe int64 "
                       "normalization range",
                       state);
  PresburgerRelation normalized =
      reorientAccess(divNormalized, numTileVariables);
  if (auto schedule = tryDirectAffine(normalized, numTileVariables, state)) {
    finalizeSchedule(*schedule);
    return {ScheduleSynthesisStatus::Success, std::move(schedule), "",
            state.candidates, state.proofs};
  }
  if (state.budgetStatus != ScheduleSynthesisStatus::Success)
    return makeFailure(state.budgetStatus,
                       stringifyScheduleSynthesisStatus(state.budgetStatus),
                       state);

  bool sawDynamicShape = false;
  if (auto schedule = tryStaticReshape(normalized, numTileVariables, state,
                                       sawDynamicShape)) {
    finalizeSchedule(*schedule);
    return {ScheduleSynthesisStatus::Success, std::move(schedule), "",
            state.candidates, state.proofs};
  }
  if (state.budgetStatus != ScheduleSynthesisStatus::Success)
    return makeFailure(state.budgetStatus,
                       stringifyScheduleSynthesisStatus(state.budgetStatus),
                       state);

  if (auto schedule = tryLinearizedAffine(normalized, numTileVariables, state,
                                          sawDynamicShape)) {
    finalizeSchedule(*schedule);
    return {ScheduleSynthesisStatus::Success, std::move(schedule), "",
            state.candidates, state.proofs};
  }
  if (state.budgetStatus != ScheduleSynthesisStatus::Success)
    return makeFailure(state.budgetStatus,
                       stringifyScheduleSynthesisStatus(state.budgetStatus),
                       state);
  if (state.sawImplicitPadding)
    return makeFailure(ScheduleSynthesisStatus::UnsupportedImplicitPadding,
                       "the dense logical box reaches outside the source "
                       "domain",
                       state);
  if (sawDynamicShape)
    return makeFailure(ScheduleSynthesisStatus::UnsupportedDynamicRadix,
                       "dynamic reshape is not explicitly decomposed into "
                       "constant-radix relation dimensions",
                       state);

  ScheduleSynthesisStatus status =
      options.searchMode == ScheduleSearchMode::CompleteBounded
          ? ScheduleSynthesisStatus::NotRepresentableWithinGrammar
          : ScheduleSynthesisStatus::NoCandidateFound;
  return makeFailure(status, stringifyScheduleSynthesisStatus(status), state);
}

bool presburger::verifyIndexRelationSchedule(
    const TransformationSchedule &schedule) {
  if (schedule.proofStages.empty())
    return false;
  PresburgerRelation composed = schedule.proofStages.front().relation;
  for (const SchedulePrimitive &stage :
       ArrayRef<SchedulePrimitive>(schedule.proofStages).drop_front())
    composed.compose(stage.relation);
  return composed.isEqual(schedule.reconstructedAccess) &&
         composed.isEqual(schedule.normalizedAccess);
}

std::optional<ReductionAxisImpact>
presburger::analyzeReductionAxisImpact(const TransformationSchedule &schedule,
                                       ArrayRef<unsigned> reductionOutputAxes) {
  unsigned outputRank = schedule.localOutputShape.axes.size();
  llvm::SmallBitVector isReduction(outputRank);
  for (unsigned axis : reductionOutputAxes) {
    if (axis >= outputRank || isReduction.test(axis))
      return std::nullopt;
    isReduction.set(axis);
  }

  ReductionAxisImpact result;
  if (!schedule.basisTransition) {
    llvm::SmallBitVector touchedInputs(
        schedule.localInputCarrier.shape.axes.size());
    llvm::SmallBitVector hasNonReductionContribution(touchedInputs.size());
    for (const AxisLineage &lineage : schedule.decomposition.axes) {
      if (isReduction.test(lineage.outputAxis)) {
        result.contributions.push_back(lineage);
        touchedInputs.set(lineage.carrierAxis);
      } else {
        hasNonReductionContribution.set(lineage.carrierAxis);
      }
    }
    for (int axis = touchedInputs.find_first(); axis >= 0;
         axis = touchedInputs.find_next(axis))
      if (!hasNonReductionContribution.test(axis))
        result.fullyReducedSourceAxes.push_back(axis);
    return result;
  }

  if (schedule.window) {
    bool carrierFullyReduced = true;
    for (const AxisLineage &lineage : schedule.decomposition.axes) {
      if (isReduction.test(lineage.outputAxis))
        result.contributions.push_back(lineage);
      else
        carrierFullyReduced = false;
    }
    if (carrierFullyReduced)
      for (unsigned axis = 0;
           axis < schedule.basisTransition->sourceExtents.size(); ++axis)
        result.fullyReducedSourceAxes.push_back(axis);
    return result;
  }

  // A row-major reshape maps an aligned result suffix to a source suffix.
  unsigned firstReduction = outputRank;
  for (int axis = isReduction.find_first(); axis >= 0;
       axis = isReduction.find_next(axis))
    firstReduction = std::min(firstReduction, static_cast<unsigned>(axis));
  if (firstReduction == outputRank)
    return result;
  for (unsigned axis = firstReduction; axis < outputRank; ++axis)
    if (!isReduction.test(axis))
      return std::nullopt;

  int64_t reductionVolume = 1;
  for (unsigned axis = firstReduction; axis < outputRank; ++axis)
    if (!checkedMul(reductionVolume,
                    schedule.basisTransition->resultExtents[axis],
                    reductionVolume))
      return std::nullopt;
  int64_t sourceSuffixVolume = 1;
  for (unsigned axis = schedule.basisTransition->sourceExtents.size();
       axis-- > 0;) {
    if (!checkedMul(sourceSuffixVolume,
                    schedule.basisTransition->sourceExtents[axis],
                    sourceSuffixVolume) ||
        sourceSuffixVolume > reductionVolume)
      return std::nullopt;
    result.fullyReducedSourceAxes.push_back(axis);
    if (sourceSuffixVolume == reductionVolume) {
      std::reverse(result.fullyReducedSourceAxes.begin(),
                   result.fullyReducedSourceAxes.end());
      return result;
    }
  }
  return std::nullopt;
}
