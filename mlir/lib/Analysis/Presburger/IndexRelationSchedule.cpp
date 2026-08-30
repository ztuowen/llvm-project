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
#include "mlir/Analysis/Presburger/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>

using namespace mlir;
using namespace presburger;

namespace {

static bool haveSameCanonicalConstraints(const PresburgerRelation &lhs,
                                         const PresburgerRelation &rhs);

struct SynthesisState {
  const ScheduleSynthesisOptions &options;
  unsigned candidates = 0;
  unsigned proofs = 0;
  ScheduleSynthesisStatus budgetStatus = ScheduleSynthesisStatus::Success;
  bool sawTileDependentBasis = false;
  bool searchWasInconclusive = false;

  bool hasCandidateBudget() {
    if (candidates < options.maxSpatialCandidates)
      return true;
    budgetStatus = ScheduleSynthesisStatus::SearchBudgetExceeded;
    return false;
  }

  bool beginCandidate() {
    if (!hasCandidateBudget())
      return false;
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
    if (lhs.isObviouslyEqual(rhs) || haveSameCanonicalConstraints(lhs, rhs))
      return true;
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

static bool fitsSignedInt64(ArrayRef<DynamicAPInt> values) {
  const DynamicAPInt min(std::numeric_limits<int64_t>::min());
  const DynamicAPInt max(std::numeric_limits<int64_t>::max());
  return llvm::all_of(values, [&](const DynamicAPInt &value) {
    // INT64_MIN is representable, but cannot be sign-normalized safely by the
    // descriptor discovery code.
    return value > min && value <= max;
  });
}

static bool hasAnyNonZero(ArrayRef<int64_t> row, unsigned begin, unsigned end) {
  return llvm::any_of(row.slice(begin, end - begin),
                      [](int64_t value) { return value != 0; });
}

static bool hasAnyNonZero(ArrayRef<DynamicAPInt> row, unsigned begin,
                          unsigned end) {
  return llvm::any_of(row.slice(begin, end - begin),
                      [](const DynamicAPInt &value) { return value != 0; });
}

/// Convert A : (tile, input) -> output to F : (tile, output) -> input.
static PresburgerRelation reorientAccess(const PresburgerRelation &access,
                                         unsigned numTileVariables) {
  unsigned numInputs = access.getNumDomainVars() - numTileVariables;
  unsigned numOutputs = access.getNumRangeVars();
  PresburgerRelation result = access;
  result.convertVarKind(VarKind::Domain, numTileVariables, numInputs,
                        VarKind::Range, 0);
  result.convertVarKind(VarKind::Range, numInputs, numOutputs, VarKind::Domain,
                        numTileVariables);
  return result;
}

using APIntRow = SmallVector<DynamicAPInt, 16>;

/// Canonicalize the row lattice of equalities. Column HNF on the transpose is
/// row HNF on the original matrix: H^T = U^T A for unimodular U.
static SmallVector<APIntRow, 8>
getCanonicalEqualityRows(const IntegerRelation &relation) {
  if (relation.getNumEqualities() == 0)
    return {};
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
  SmallVector<APIntRow, 8> rows;
  for (unsigned row = 0; row < rowHNF.getNumRows(); ++row) {
    APIntRow values;
    bool nonzero = false;
    for (unsigned column = 0; column < rowHNF.getNumColumns(); ++column) {
      const DynamicAPInt &value = rowHNF(row, column);
      values.push_back(value);
      nonzero |= value != 0;
    }
    if (nonzero)
      rows.push_back(std::move(values));
  }
  return rows;
}

/// HNF provides representation-independent lattice rows but can make a sparse
/// access equation denser. Keep normalized source rows as additional discovery
/// candidates; exact relation equality remains the acceptance criterion.
static SmallVector<APIntRow, 8>
getEqualityCandidateRowsAP(const IntegerRelation &relation) {
  SmallVector<APIntRow, 8> rows = getCanonicalEqualityRows(relation);
  for (unsigned row = 0; row < relation.getNumEqualities(); ++row) {
    APIntRow source(relation.getEquality(row));
    DynamicAPInt divisor = gcdRange(source);
    if (divisor > 1)
      for (DynamicAPInt &value : source)
        value /= divisor;
    if (!llvm::is_contained(rows, source))
      rows.push_back(std::move(source));
  }
  return rows;
}

/// Narrow only candidate rows that can contribute to an int64_t schedule
/// descriptor. Arbitrary-precision rows remain available to recognizers whose
/// results do not materialize their coefficients.
static SmallVector<SmallVector<int64_t, 16>, 8>
getEqualityCandidateRows(const IntegerRelation &relation) {
  SmallVector<SmallVector<int64_t, 16>, 8> result;
  for (const APIntRow &row : getEqualityCandidateRowsAP(relation)) {
    if (!fitsSignedInt64(row))
      continue;
    SmallVector<int64_t, 16> narrowed;
    llvm::transform(
        row, std::back_inserter(narrowed),
        [](const DynamicAPInt &value) { return int64fromDynamicAPInt(value); });
    result.push_back(std::move(narrowed));
  }
  return result;
}

/// Canonicalize individual constraints without changing their integer point
/// set. In particular, gcd tightening turns 2*x - 2 >= 0 into x - 1 >= 0,
/// making explicit physical bounds independent of harmless row scaling.
static IntegerRelation
canonicalizeConstraintRows(const IntegerRelation &relation) {
  IntegerRelation canonical(relation.getSpace());
  for (unsigned row = 0; row < relation.getNumInequalities(); ++row) {
    SmallVector<DynamicAPInt, 16> values(relation.getInequality(row));
    DynamicAPInt divisor = gcdRange(ArrayRef(values).drop_back());
    if (divisor > 1) {
      for (DynamicAPInt &value : MutableArrayRef(values).drop_back())
        value /= divisor;
      values.back() = floorDiv(values.back(), divisor);
    }
    canonical.addInequality(values);
  }
  for (unsigned row = 0; row < relation.getNumEqualities(); ++row) {
    SmallVector<DynamicAPInt, 16> values(relation.getEquality(row));
    DynamicAPInt divisor = gcdRange(values);
    if (divisor > 1)
      for (DynamicAPInt &value : values)
        value /= divisor;
    canonical.addEquality(values);
  }
  return canonical;
}

static bool haveSameCanonicalConstraints(const PresburgerRelation &lhs,
                                         const PresburgerRelation &rhs) {
  if (!lhs.getSpace().isCompatible(rhs.getSpace()) ||
      lhs.getNumDisjuncts() != 1 || rhs.getNumDisjuncts() != 1)
    return false;
  IntegerRelation lhsCanonical = canonicalizeConstraintRows(lhs.getDisjunct(0));
  IntegerRelation rhsCanonical = canonicalizeConstraintRows(rhs.getDisjunct(0));
  if (lhsCanonical.getNumLocalVars() != rhsCanonical.getNumLocalVars() ||
      lhsCanonical.getNumEqualities() != rhsCanonical.getNumEqualities() ||
      lhsCanonical.getNumInequalities() != rhsCanonical.getNumInequalities())
    return false;

  using Row = SmallVector<DynamicAPInt, 16>;
  auto canonicalRows = [](const IntegerRelation &relation, bool equalities) {
    SmallVector<Row, 8> rows;
    unsigned count = equalities ? relation.getNumEqualities()
                                : relation.getNumInequalities();
    for (unsigned row = 0; row < count; ++row) {
      Row values(equalities ? relation.getEquality(row)
                            : relation.getInequality(row));
      if (equalities) {
        auto first = llvm::find_if(
            values, [](const DynamicAPInt &value) { return value != 0; });
        if (first != values.end() && *first < 0)
          for (DynamicAPInt &value : values)
            value = -value;
      }
      rows.push_back(std::move(values));
    }
    llvm::sort(rows, [](const Row &a, const Row &b) {
      return std::lexicographical_compare(a.begin(), a.end(), b.begin(),
                                          b.end());
    });
    return rows;
  };
  return canonicalRows(lhsCanonical, /*equalities=*/true) ==
             canonicalRows(rhsCanonical, /*equalities=*/true) &&
         canonicalRows(lhsCanonical, /*equalities=*/false) ==
             canonicalRows(rhsCanonical, /*equalities=*/false);
}

struct SemanticDenseDomain {
  SmallVector<DenseAxisBounds, 4> bounds;
  PresburgerSet context;
  bool cartesianProductProvenExact;

  SemanticDenseDomain(SmallVector<DenseAxisBounds, 4> bounds,
                      const PresburgerSet &context,
                      bool cartesianProductProvenExact)
      : bounds(std::move(bounds)), context(context),
        cartesianProductProvenExact(cartesianProductProvenExact) {}
};

struct SemanticAffineAccess {
  SmallVector<ScheduleAffineExpr, 4> origins;
  SmallVector<SmallVector<int64_t, 4>, 4> matrix;
};

struct KnownStaticCenterBounds {
  ArrayRef<int64_t> outputExtents;
  ArrayRef<int64_t> inputExtents;
  ArrayRef<int64_t> inputLowers;
};

static bool staticExtent(const DenseAxisBounds &bounds, int64_t &extent,
                         int64_t &lower);

static bool affineExpressionsAgreeOnDomain(const ScheduleAffineExpr &lhs,
                                           const ScheduleAffineExpr &rhs,
                                           const PresburgerSet &domain) {
  if (lhs.coefficients.size() != rhs.coefficients.size() ||
      lhs.coefficients.size() !=
          domain.getNumRangeVars() + domain.getNumSymbolVars())
    return false;
  for (const IntegerRelation &disjunct : domain.getAllDisjuncts()) {
    for (bool negate : {false, true}) {
      IntegerRelation difference = disjunct;
      SmallVector<DynamicAPInt, 16> row(difference.getNumCols(),
                                        DynamicAPInt(0));
      for (unsigned context = 0; context < lhs.coefficients.size(); ++context) {
        DynamicAPInt coefficient =
            DynamicAPInt(lhs.coefficients[context]) - rhs.coefficients[context];
        row[context] = negate ? -coefficient : coefficient;
      }
      DynamicAPInt constant = DynamicAPInt(lhs.constant) - rhs.constant;
      row.back() = (negate ? -constant : constant) - 1;
      difference.addInequality(row);
      if (!difference.isIntegerEmpty())
        return false;
    }
  }
  return true;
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
    SmallVector<DynamicAPInt, 16> normalizedRow(relation.getInequality(r));
    DynamicAPInt divisor = gcdRange(ArrayRef(normalizedRow).drop_back());
    if (divisor > 1) {
      for (DynamicAPInt &value : MutableArrayRef(normalizedRow).drop_back())
        value /= divisor;
      normalizedRow.back() = floorDiv(normalizedRow.back(), divisor);
    }
    if (!fitsSignedInt64(normalizedRow))
      continue;
    SmallVector<int64_t, 16> row;
    llvm::transform(
        normalizedRow, std::back_inserter(row),
        [](const DynamicAPInt &value) { return int64fromDynamicAPInt(value); });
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
  SmallVector<ScheduleAffineExpr, 4> pieceExpressions;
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
    pieceExpressions.push_back(std::move(expression));
    if (!unionDomain)
      unionDomain = piece.domain;
    else
      unionDomain->unionInPlace(piece.domain);
  }
  domain = unionDomain->coalesce();
  for (const ScheduleAffineExpr &candidate : pieceExpressions) {
    bool agreesEverywhere = true;
    for (auto [piece, expression] :
         llvm::zip(optimum.lexopt.getAllPieces(), pieceExpressions))
      agreesEverywhere &=
          affineExpressionsAgreeOnDomain(candidate, expression, piece.domain);
    if (agreesEverywhere)
      return candidate;
  }
  return std::nullopt;
}

/// Recover a single affine functional access semantically. This is the
/// fallback for relations where bounds plus a linearized-address equality
/// imply coordinate equalities that are absent from the syntactic equality
/// lattice after composition.
static std::optional<SemanticAffineAccess>
extractSemanticAffineAccess(const PresburgerRelation &relation,
                            unsigned numTiles) {
  SymbolicLexOpt optimum = relation.findSymbolicIntegerLexMin();
  if (!optimum.unboundedDomain.isIntegerEmpty() ||
      optimum.lexopt.getNumPieces() == 0)
    return std::nullopt;
  unsigned domainRank = relation.getNumDomainVars();
  unsigned numOutputs = domainRank - numTiles;
  unsigned numInputs = relation.getNumRangeVars();
  unsigned numSymbols = relation.getNumSymbolVars();
  std::optional<SemanticAffineAccess> common;
  std::optional<PresburgerSet> coveredDomain;

  for (const PWMAFunction::Piece &piece : optimum.lexopt.getAllPieces()) {
    if (piece.output.getNumOutputs() != numInputs)
      return std::nullopt;
    unsigned numDivs = piece.output.getNumDivs();
    SemanticAffineAccess candidate;
    candidate.origins.resize(numInputs);
    candidate.matrix.assign(numInputs, SmallVector<int64_t, 4>(numOutputs, 0));
    for (unsigned input = 0; input < numInputs; ++input) {
      ArrayRef<DynamicAPInt> row = piece.output.getOutputExpr(input);
      if (row.size() != domainRank + numSymbols + numDivs + 1 ||
          llvm::any_of(row.slice(domainRank + numSymbols, numDivs),
                       [](const DynamicAPInt &value) { return value != 0; }))
        return std::nullopt;
      ScheduleAffineExpr &origin = candidate.origins[input];
      origin.coefficients.resize(numTiles + numSymbols, 0);
      auto narrow = [](const DynamicAPInt &value, int64_t &result) -> bool {
        if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
            value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
          return false;
        result = int64fromDynamicAPInt(value);
        return true;
      };
      for (unsigned tile = 0; tile < numTiles; ++tile)
        if (!narrow(row[tile], origin.coefficients[tile]))
          return std::nullopt;
      for (unsigned output = 0; output < numOutputs; ++output)
        if (!narrow(row[numTiles + output], candidate.matrix[input][output]))
          return std::nullopt;
      for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
        if (!narrow(row[domainRank + symbol],
                    origin.coefficients[numTiles + symbol]))
          return std::nullopt;
      if (!narrow(row.back(), origin.constant))
        return std::nullopt;
    }
    if (common && (common->origins != candidate.origins ||
                   common->matrix != candidate.matrix))
      return std::nullopt;
    common = std::move(candidate);
    if (!coveredDomain)
      coveredDomain = piece.domain;
    else
      coveredDomain->unionInPlace(piece.domain);
  }
  if (!coveredDomain ||
      !coveredDomain->coalesce().isEqual(relation.getDomainSet()))
    return std::nullopt;
  return common;
}

static std::optional<SemanticAffineAccess>
extractAddressPermutation(const IntegerRelation &relation,
                          ArrayRef<DenseAxisBounds> outputBounds,
                          ArrayRef<DenseAxisBounds> inputBounds,
                          unsigned numTiles, unsigned numSymbols) {
  unsigned numOutputs = outputBounds.size();
  unsigned numInputs = inputBounds.size();
  if (numOutputs != numInputs)
    return std::nullopt;
  SmallVector<int64_t, 4> outputExtents;
  SmallVector<DynamicAPInt, 4> outputStrides(numOutputs, DynamicAPInt(1));
  SmallVector<int64_t, 4> inputExtents, inputLowers;
  for (const DenseAxisBounds &bounds : outputBounds) {
    int64_t extent, lower;
    if (!staticExtent(bounds, extent, lower) || lower != 0)
      return std::nullopt;
    outputExtents.push_back(extent);
  }
  for (const DenseAxisBounds &bounds : inputBounds) {
    int64_t extent, lower;
    if (!staticExtent(bounds, extent, lower))
      return std::nullopt;
    inputExtents.push_back(extent);
    inputLowers.push_back(lower);
  }
  for (unsigned output = numOutputs; output-- > 1;)
    outputStrides[output - 1] = outputStrides[output] * outputExtents[output];

  unsigned inputBegin = numTiles + numOutputs;
  unsigned symbolBegin = inputBegin + numInputs;
  SmallVector<APIntRow, 8> rows = getEqualityCandidateRowsAP(relation);
  for (ArrayRef<DynamicAPInt> row : rows) {
    if (hasAnyNonZero(row, 0, numTiles) ||
        hasAnyNonZero(row, symbolBegin,
                      symbolBegin + numSymbols + relation.getNumLocalVars()))
      continue;
    int sign = 0;
    if (row[0 + numTiles] == -outputStrides[0])
      sign = 1;
    else if (row[0 + numTiles] == outputStrides[0])
      sign = -1;
    if (sign == 0)
      continue;
    bool expectedOutput = true;
    for (unsigned output = 0; output < numOutputs; ++output)
      expectedOutput &= row[numTiles + output] == -sign * outputStrides[output];
    if (!expectedOutput)
      continue;

    llvm::SmallBitVector usedOutputs(numOutputs);
    SemanticAffineAccess result;
    result.origins.resize(numInputs);
    result.matrix.assign(numInputs, SmallVector<int64_t, 4>(numOutputs, 0));
    bool matched = true;
    for (unsigned input = 0; input < numInputs; ++input) {
      DynamicAPInt coefficient = row[inputBegin + input] * sign;
      unsigned match = numOutputs;
      for (unsigned output = 0; output < numOutputs; ++output)
        if (!usedOutputs.test(output) && outputStrides[output] == coefficient &&
            outputExtents[output] == inputExtents[input]) {
          match = output;
          break;
        }
      if (match == numOutputs) {
        matched = false;
        break;
      }
      usedOutputs.set(match);
      result.matrix[input][match] = 1;
      result.origins[input].coefficients.resize(numTiles + numSymbols, 0);
      result.origins[input].constant = inputLowers[input];
    }
    if (matched)
      return result;
  }
  return std::nullopt;
}

/// Interpolate a static affine access from the origin and unit points. Samples
/// only propose a candidate; exact relation equality remains the acceptance
/// test, so nonlinear or non-functional relations cannot pass accidentally.
static std::optional<SemanticAffineAccess>
extractSampledStaticAffineAccess(const PresburgerRelation &relation,
                                 ArrayRef<DenseAxisBounds> outputBounds,
                                 unsigned numTiles) {
  if (numTiles != 0 || relation.getNumSymbolVars() != 0)
    return std::nullopt;
  unsigned numOutputs = relation.getNumDomainVars();
  unsigned numInputs = relation.getNumRangeVars();
  SmallVector<int64_t, 4> outputExtents;
  for (const DenseAxisBounds &bounds : outputBounds) {
    int64_t extent, lower;
    if (!staticExtent(bounds, extent, lower) || lower != 0)
      return std::nullopt;
    outputExtents.push_back(extent);
  }

  auto sample =
      [&](ArrayRef<int64_t> point) -> std::optional<SmallVector<int64_t, 4>> {
    IntegerRelation fixed = relation.getDisjunct(0);
    for (unsigned output = 0; output < numOutputs; ++output) {
      SmallVector<int64_t, 16> equality(fixed.getNumCols(), 0);
      equality[output] = 1;
      equality.back() = -point[output];
      fixed.addEquality(equality);
    }
    auto optimum = fixed.findIntegerLexMin();
    if (!optimum.isBounded() || optimum->size() != numOutputs + numInputs)
      return std::nullopt;
    SmallVector<int64_t, 4> values;
    for (const DynamicAPInt &value :
         ArrayRef<DynamicAPInt>(*optimum).drop_front(numOutputs)) {
      if (value <= DynamicAPInt(std::numeric_limits<int64_t>::min()) ||
          value > DynamicAPInt(std::numeric_limits<int64_t>::max()))
        return std::nullopt;
      values.push_back(int64fromDynamicAPInt(value));
    }
    return values;
  };

  SmallVector<int64_t, 4> point(numOutputs, 0);
  std::optional<SmallVector<int64_t, 4>> origin = sample(point);
  if (!origin)
    return std::nullopt;
  SemanticAffineAccess result;
  result.origins.resize(numInputs);
  result.matrix.assign(numInputs, SmallVector<int64_t, 4>(numOutputs, 0));
  for (unsigned input = 0; input < numInputs; ++input)
    result.origins[input].constant = (*origin)[input];
  for (unsigned output = 0; output < numOutputs; ++output) {
    if (outputExtents[output] == 1)
      continue;
    point[output] = 1;
    std::optional<SmallVector<int64_t, 4>> neighbor = sample(point);
    point[output] = 0;
    if (!neighbor)
      return std::nullopt;
    for (unsigned input = 0; input < numInputs; ++input)
      if (!checkedSub((*neighbor)[input], (*origin)[input],
                      result.matrix[input][output]))
        return std::nullopt;
  }
  return result;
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

static bool proveProposedCoordinateExtrema(const PresburgerSet &domain,
                                           ArrayRef<DenseAxisBounds> bounds,
                                           unsigned numTiles);

/// Derive coordinate-wise symbolic extrema, require each to be one affine
/// function semantically across all optimizer pieces, and optionally prove
/// their Cartesian product is the exact domain. This replaces dependence on
/// syntactically explicit bounds.
static std::optional<SemanticDenseDomain>
deriveSemanticDenseDomain(const PresburgerSet &domain, unsigned numTiles,
                          bool requireExactCartesianProduct = true) {
  if (domain.getNumDisjuncts() != 1)
    return std::nullopt;
  unsigned numOutputs = domain.getNumRangeVars() - numTiles;
  unsigned numSymbols = domain.getNumSymbolVars();
  SmallVector<DenseAxisBounds, 4> bounds;
  IntegerRelation contextRelation = domain.getDisjunct(0);
  contextRelation.convertToLocal(VarKind::Range, numTiles,
                                 numTiles + numOutputs);
  PresburgerSet exactContext{PresburgerRelation(contextRelation)};

  // Explicit rows may cheaply propose a box, but semantic endpoint proofs must
  // establish its coordinate extrema. If the proposal is loose, fall through
  // to symbolic integer optimization.
  if (requireExactCartesianProduct) {
    bool explicitBox = true;
    for (unsigned output = 0; output < numOutputs; ++output) {
      std::optional<ExtractedBounds> extracted = extractBounds(
          domain.getDisjunct(0), numTiles + output, numTiles, numOutputs,
          /*numInputs=*/0);
      if (!extracted) {
        explicitBox = false;
        break;
      }
      bounds.push_back(extracted->bounds);
    }
    if (explicitBox && proveProposedCoordinateExtrema(domain, bounds, numTiles))
      return SemanticDenseDomain(std::move(bounds), exactContext,
                                 /*cartesianProductProvenExact=*/false);
    bounds.clear();
  }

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
    if (!exactContext.isEqual(minimumDomain))
      return std::nullopt;
    if (!checkedAdd(upper->constant, 1, upper->constant))
      return std::nullopt;
    bounds.push_back({*lower, *upper});
  }

  if (requireExactCartesianProduct) {
    IntegerRelation box = liftContextToBox(exactContext.getDisjunct(0), bounds,
                                           numTiles, numSymbols);
    PresburgerSet boxSet{PresburgerRelation(box)};
    if (!domain.isEqual(boxSet))
      return std::nullopt;
  }
  bool cartesianProductProvenExact = requireExactCartesianProduct;
  return SemanticDenseDomain(std::move(bounds), exactContext,
                             cartesianProductProvenExact);
}

static std::optional<bool>
proveDenseBoundsExact(const PresburgerSet &domain,
                      const SemanticDenseDomain &denseDomain, unsigned numTiles,
                      SynthesisState &state) {
  if (denseDomain.cartesianProductProvenExact)
    return true;
  if (denseDomain.context.getNumDisjuncts() != 1)
    return false;
  IntegerRelation box =
      liftContextToBox(denseDomain.context.getDisjunct(0), denseDomain.bounds,
                       numTiles, domain.getNumSymbolVars());
  return state.proveEqual(domain, PresburgerRelation(box));
}

/// Project tile variables and logical outputs while retaining symbols as
/// context and physical input coordinates as set dimensions. The resulting
/// global shape can back a basis transition hoisted outside the tile loop, and
/// its extrema are invariant under constraint-system simplification.
static PresburgerSet
getPhysicalIndexDomain(const PresburgerRelation &normalized) {
  IntegerRelation projected = normalized.getDisjunct(0);
  projected.convertToLocal(VarKind::Domain, 0, normalized.getNumDomainVars());
  return PresburgerSet(PresburgerRelation(projected));
}

/// Prove that both endpoints proposed by explicit bound constraints are
/// attained for every point in the exact context. The explicit constraints
/// themselves prove containment. This semantic endpoint certificate proves
/// coordinate-wise extrema, but the set may still have holes or coupling.
static bool proveProposedCoordinateExtrema(const PresburgerSet &domain,
                                           ArrayRef<DenseAxisBounds> bounds,
                                           unsigned numTiles) {
  unsigned numCoordinates = domain.getNumRangeVars() - numTiles;
  unsigned numSymbols = domain.getNumSymbolVars();
  if (bounds.size() != numCoordinates || domain.getNumDisjuncts() != 1)
    return false;

  IntegerRelation context = domain.getDisjunct(0);
  context.convertToLocal(VarKind::Range, numTiles, numTiles + numCoordinates);
  PresburgerSet exactContext{PresburgerRelation(context)};

  auto endpointIsAttained = [&](unsigned coordinate,
                                const ScheduleAffineExpr &endpoint,
                                bool upperExclusive) {
    IntegerRelation boundary = domain.getDisjunct(0);
    SmallVector<DynamicAPInt, 16> equality(boundary.getNumCols(),
                                           DynamicAPInt(0));
    equality[numTiles + coordinate] = 1;
    for (unsigned tile = 0; tile < numTiles; ++tile)
      equality[tile] = -DynamicAPInt(endpoint.coefficients[tile]);
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      equality[numTiles + numCoordinates + symbol] =
          -DynamicAPInt(endpoint.coefficients[numTiles + symbol]);
    equality.back() = -DynamicAPInt(endpoint.constant);
    if (upperExclusive)
      equality.back() += 1;
    boundary.addEquality(equality);
    boundary.convertToLocal(VarKind::Range, numTiles,
                            numTiles + numCoordinates);
    if (numTiles + numSymbols == 0)
      return !PresburgerSet(PresburgerRelation(boundary)).isIntegerEmpty();
    return PresburgerSet(PresburgerRelation(boundary)).isEqual(exactContext);
  };

  for (unsigned coordinate = 0; coordinate < numCoordinates; ++coordinate)
    if (!endpointIsAttained(coordinate, bounds[coordinate].lowerInclusive,
                            /*upperExclusive=*/false) ||
        !endpointIsAttained(coordinate, bounds[coordinate].upperExclusive,
                            /*upperExclusive=*/true))
      return false;
  return true;
}

static std::optional<SemanticDenseDomain>
deriveSemanticPhysicalBounds(const PresburgerRelation &normalized,
                             unsigned numTiles) {
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  // Let explicit constant rows propose cheap bounds for very large static
  // tensors. Accept them only after proving the coordinate extrema
  // semantically; otherwise fall through to symbolic integer optimization.
  {
    IntegerRelation relation =
        canonicalizeConstraintRows(normalized.getDisjunct(0));
    unsigned inputBegin = numTiles + numOutputs;
    SmallVector<DenseAxisBounds, 4> bounds;
    bool foundAllBounds = true;
    for (unsigned input = 0; input < numInputs && foundAllBounds; ++input) {
      std::optional<ExtractedBounds> extracted = extractBounds(
          relation, inputBegin + input, numTiles, numOutputs, numInputs);
      int64_t extent, lower;
      if (!extracted || !staticExtent(extracted->bounds, extent, lower)) {
        foundAllBounds = false;
        break;
      }
      bounds.push_back(extracted->bounds);
    }
    if (foundAllBounds && bounds.size() == numInputs) {
      PresburgerSet physicalDomain = getPhysicalIndexDomain(normalized);
      SmallVector<DenseAxisBounds, 4> symbolOnlyBounds = bounds;
      for (DenseAxisBounds &axis : symbolOnlyBounds) {
        axis.lowerInclusive.coefficients.erase(
            axis.lowerInclusive.coefficients.begin(),
            axis.lowerInclusive.coefficients.begin() + numTiles);
        axis.upperExclusive.coefficients.erase(
            axis.upperExclusive.coefficients.begin(),
            axis.upperExclusive.coefficients.begin() + numTiles);
      }
      if (proveProposedCoordinateExtrema(physicalDomain, symbolOnlyBounds,
                                         /*numTiles=*/0)) {
        IntegerRelation context = physicalDomain.getDisjunct(0);
        context.convertToLocal(VarKind::Range, 0, numInputs);
        return SemanticDenseDomain(std::move(bounds),
                                   PresburgerSet(PresburgerRelation(context)),
                                   /*cartesianProductProvenExact=*/false);
      }
    }
  }
  std::optional<SemanticDenseDomain> semantic = deriveSemanticDenseDomain(
      getPhysicalIndexDomain(normalized), /*numTiles=*/0,
      /*requireExactCartesianProduct=*/false);
  if (!semantic)
    return std::nullopt;
  for (DenseAxisBounds &axis : semantic->bounds) {
    axis.lowerInclusive.coefficients.insert(
        axis.lowerInclusive.coefficients.begin(), numTiles, 0);
    axis.upperExclusive.coefficients.insert(
        axis.upperExclusive.coefficients.begin(), numTiles, 0);
  }
  return semantic;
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
  if (coefficients.size() != bounds.size())
    return false;
  SmallVector<std::pair<int64_t, int64_t>, 4> axes;
  unsigned activeAxes = 0;
  int64_t soleCoefficient = 0;
  bool hasDynamicExtent = false;
  for (auto [coefficient, bound] : llvm::zip(coefficients, bounds)) {
    if (coefficient == 0)
      continue;
    int64_t extent, lower;
    if (!staticExtent(bound, extent, lower)) {
      hasDynamicExtent = true;
      ++activeAxes;
      soleCoefficient = coefficient;
      continue;
    }
    // A singleton coordinate is always zero after output normalization and
    // contributes neither footprint width nor gaps, regardless of its weight.
    if (extent == 1)
      continue;
    ++activeAxes;
    soleCoefficient = coefficient;
    axes.emplace_back(coefficient, extent);
  }
  if (activeAxes == 0)
    return true;
  // A unit-stride image of one nonempty logical axis is dense for every
  // runtime extent, so no symbolic extent comparison is needed.
  if (activeAxes == 1 && soleCoefficient == 1)
    return true;
  if (hasDynamicExtent)
    return false;

  llvm::sort(axes);
  DynamicAPInt reachable(0);
  for (auto [coefficient, extent] : axes) {
    if (DynamicAPInt(coefficient) > reachable + 1)
      return false;
    reachable += DynamicAPInt(coefficient) * (extent - 1);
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

/// Eliminate a separate crop when its complete constant offset can be moved
/// through the window matrix into a temporal slice that already exists. This
/// never introduces a temporal operation merely to replace a crop operation.
static void absorbCropIntoExistingTemporalSlice(
    ArrayRef<SmallVector<int64_t, 4>> matrix,
    MutableArrayRef<ScheduleAffineExpr> temporalOrigins,
    MutableArrayRef<int64_t> cropOffsets) {
  bool hasTemporalSlice =
      llvm::any_of(temporalOrigins, [](const ScheduleAffineExpr &origin) {
        return !origin.isConstant() || origin.constant != 0;
      });
  if (!hasTemporalSlice ||
      llvm::all_of(cropOffsets, [](int64_t offset) { return offset == 0; }))
    return;

  std::optional<SmallVector<int64_t, 4>> delta =
      solveIntegerSystem(matrix, cropOffsets);
  if (!delta || delta->size() != temporalOrigins.size())
    return;
  SmallVector<ScheduleAffineExpr, 4> adjusted(temporalOrigins);
  for (unsigned output = 0; output < adjusted.size(); ++output)
    if (!checkedAdd(adjusted[output].constant, (*delta)[output],
                    adjusted[output].constant) ||
        adjusted[output].constant == std::numeric_limits<int64_t>::min())
      return;
  llvm::copy(adjusted, temporalOrigins.begin());
  llvm::fill(cropOffsets, 0);
}

static PresburgerRelation
buildNormalizeOutputStage(const PresburgerRelation &normalized,
                          ArrayRef<DenseAxisBounds> bounds, unsigned numTiles,
                          bool preserveExactDomain = false) {
  PresburgerSet domain = normalized.getDomainSet();
  unsigned domainRank = normalized.getNumDomainVars();
  unsigned numOutputs = domainRank - numTiles;
  unsigned numSymbols = normalized.getNumSymbolVars();
  IntegerRelation stage = domain.getDisjunct(0);
  if (!preserveExactDomain) {
    IntegerRelation context = stage;
    context.convertToLocal(VarKind::Range, numTiles, domainRank);
    stage = liftContextToBox(context, bounds, numTiles, numSymbols);
  }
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

/// Add an identity prefix to both sides of a relation. This is used to carry
/// tile variables through a tile-independent basis transition.
static PresburgerRelation
liftWithIdentityPrefix(const PresburgerRelation &relation, unsigned prefix) {
  const IntegerRelation &source = relation.getDisjunct(0);
  unsigned oldDomain = relation.getNumDomainVars();
  unsigned oldRange = relation.getNumRangeVars();
  unsigned numSymbols = relation.getNumSymbolVars();
  unsigned numLocals = source.getNumLocalVars();
  PresburgerSpace space = PresburgerSpace::getRelationSpace(
      prefix + oldDomain, prefix + oldRange, numSymbols, numLocals);
  IntegerRelation lifted(space);
  unsigned newRangeBegin = prefix + oldDomain;
  unsigned oldSymbolBegin = oldDomain + oldRange;
  unsigned newSymbolBegin = newRangeBegin + prefix + oldRange;

  auto liftRow = [&](ArrayRef<DynamicAPInt> oldRow) {
    SmallVector<DynamicAPInt, 16> row(space.getNumVars() + 1, DynamicAPInt(0));
    for (unsigned domain = 0; domain < oldDomain; ++domain)
      row[prefix + domain] = oldRow[domain];
    for (unsigned range = 0; range < oldRange; ++range)
      row[newRangeBegin + prefix + range] = oldRow[oldDomain + range];
    for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
      row[newSymbolBegin + symbol] = oldRow[oldSymbolBegin + symbol];
    for (unsigned local = 0; local < numLocals; ++local)
      row[newSymbolBegin + numSymbols + local] =
          oldRow[oldSymbolBegin + numSymbols + local];
    row.back() = oldRow.back();
    return row;
  };
  for (unsigned row = 0; row < source.getNumInequalities(); ++row)
    lifted.addInequality(liftRow(source.getInequality(row)));
  for (unsigned row = 0; row < source.getNumEqualities(); ++row)
    lifted.addEquality(liftRow(source.getEquality(row)));
  for (unsigned i = 0; i < prefix; ++i) {
    SmallVector<int64_t, 16> equality(space.getNumVars() + 1, 0);
    equality[i] = -1;
    equality[newRangeBegin + i] = 1;
    lifted.addEquality(equality);
  }
  return PresburgerRelation(lifted);
}

static void enumerateFactorizationsRec(
    DynamicAPInt remaining, unsigned targetRank, unsigned maxFactor,
    unsigned maxResults, SmallVectorImpl<int64_t> &prefix,
    SmallVectorImpl<SmallVector<int64_t, 4>> &result, bool &complete) {
  if (result.size() >= maxResults) {
    complete = false;
    return;
  }
  if (prefix.size() == targetRank) {
    if (remaining == 1)
      result.emplace_back(prefix.begin(), prefix.end());
    return;
  }
  if (remaining == 1)
    return;
  uint64_t limit = maxFactor;
  if (remaining <= static_cast<int64_t>(maxFactor))
    limit = static_cast<uint64_t>(static_cast<int64_t>(remaining));
  for (uint64_t factor = 2; factor <= limit; ++factor) {
    int64_t signedFactor = static_cast<int64_t>(factor);
    if (remaining % signedFactor != 0)
      continue;
    prefix.push_back(signedFactor);
    enumerateFactorizationsRec(remaining / signedFactor, targetRank, maxFactor,
                               maxResults, prefix, result, complete);
    prefix.pop_back();
    if (!complete)
      return;
  }
}

struct FactorizationEnumeration {
  SmallVector<SmallVector<int64_t, 4>, 16> shapes;
  bool complete = true;
};

/// Enumerate the finite v1 radix grammar. Unit axes are omitted because they
/// are semantically inert and can never improve operation or transpose count.
/// The original shape and a flat shape are always included, including when an
/// extent exceeds the intermediate-radix bound.
static FactorizationEnumeration
enumerateFactorizations(ArrayRef<int64_t> original, DynamicAPInt volume,
                        const ScheduleSynthesisOptions &options) {
  FactorizationEnumeration enumeration;
  unsigned maxResults = std::max(2u, options.maxSpatialCandidates);
  auto addUnique = [&](ArrayRef<int64_t> shape) {
    if (!llvm::is_contained(enumeration.shapes, shape))
      enumeration.shapes.emplace_back(shape.begin(), shape.end());
  };
  addUnique(original);
  if (volume <= std::numeric_limits<int64_t>::max()) {
    SmallVector<int64_t, 1> flat{static_cast<int64_t>(volume)};
    addUnique(flat);
  }
  SmallVector<int64_t, 4> prefix;
  SmallVector<SmallVector<int64_t, 4>, 16> factorizations;
  for (unsigned rank = 1; rank <= options.maxRank && enumeration.complete;
       ++rank)
    enumerateFactorizationsRec(volume, rank, options.maxParameterMagnitude,
                               maxResults, prefix, factorizations,
                               enumeration.complete);
  for (ArrayRef<int64_t> shape : factorizations)
    addUnique(shape);
  return enumeration;
}

struct BlockedBasisCandidate {
  DenseShape shape;
  /// Positive entries are static extents; zero denotes an atomic dynamic axis.
  SmallVector<int64_t, 4> extentKinds;
  bool identity = false;
};

struct BlockedBasisEnumeration {
  SmallVector<BlockedBasisCandidate, 16> shapes;
  bool complete = true;
};

struct BlockedBasisPart {
  SmallVector<DenseShape, 8> alternatives;
  SmallVector<SmallVector<int64_t, 4>, 8> alternativeKinds;
};

static std::optional<ScheduleAffineExpr>
getZeroBasedExtent(const DenseAxisBounds &bounds) {
  return subtract(bounds.upperExclusive, bounds.lowerInclusive);
}

static DenseAxisBounds staticZeroBasedBounds(int64_t extent,
                                             unsigned numContext) {
  ScheduleAffineExpr expression;
  expression.coefficients.resize(numContext, 0);
  expression.constant = extent;
  return zeroBasedBounds(expression);
}

static void enumerateBlockedBasisProduct(
    ArrayRef<BlockedBasisPart> parts, unsigned partIndex,
    const ScheduleSynthesisOptions &options, BlockedBasisCandidate &prefix,
    BlockedBasisEnumeration &result) {
  if (result.shapes.size() >= std::max(2u, options.maxSpatialCandidates)) {
    result.complete = false;
    return;
  }
  if (partIndex == parts.size()) {
    if (prefix.shape.axes.size() <= options.maxRank)
      result.shapes.push_back(prefix);
    return;
  }
  const BlockedBasisPart &part = parts[partIndex];
  for (auto [shape, kinds] :
       llvm::zip(part.alternatives, part.alternativeKinds)) {
    unsigned oldRank = prefix.shape.axes.size();
    prefix.shape.axes.append(shape.axes);
    prefix.extentKinds.append(kinds);
    enumerateBlockedBasisProduct(parts, partIndex + 1, options, prefix, result);
    prefix.extentKinds.resize(oldRank);
    prefix.shape.axes.resize(oldRank);
    if (!result.complete)
      return;
  }
}

/// Enumerate factorings of contiguous static blocks. Dynamic axes are copied
/// unchanged and split the shape into independent blocks. In particular this
/// may transform `[N, 6]` into `[N, 2, 3]`, but never discovers `[N, 6]` from
/// an extent written as `6*N`.
static std::optional<BlockedBasisEnumeration>
enumerateBlockedBases(ArrayRef<DenseAxisBounds> bounds,
                      const ScheduleSynthesisOptions &options) {
  unsigned numContext =
      bounds.empty() ? 0 : bounds.front().lowerInclusive.coefficients.size();
  SmallVector<BlockedBasisPart, 4> parts;
  bool factorizationComplete = true;
  for (unsigned axis = 0; axis < bounds.size();) {
    std::optional<ScheduleAffineExpr> extent = getZeroBasedExtent(bounds[axis]);
    if (!extent)
      return std::nullopt;
    if (!extent->isConstant()) {
      BlockedBasisPart part;
      DenseShape shape;
      shape.axes.push_back(zeroBasedBounds(*extent));
      part.alternatives.push_back(std::move(shape));
      part.alternativeKinds.push_back({0});
      parts.push_back(std::move(part));
      ++axis;
      continue;
    }

    SmallVector<int64_t, 4> original;
    DynamicAPInt volume(1);
    do {
      if (extent->constant <= 0)
        return std::nullopt;
      volume *= extent->constant;
      original.push_back(extent->constant);
      ++axis;
      if (axis == bounds.size())
        break;
      extent = getZeroBasedExtent(bounds[axis]);
      if (!extent)
        return std::nullopt;
    } while (extent->isConstant());

    FactorizationEnumeration factors =
        enumerateFactorizations(original, volume, options);
    factorizationComplete &= factors.complete;
    BlockedBasisPart part;
    for (ArrayRef<int64_t> factorization : factors.shapes) {
      DenseShape shape;
      for (int64_t factor : factorization)
        shape.axes.push_back(staticZeroBasedBounds(factor, numContext));
      part.alternatives.push_back(std::move(shape));
      part.alternativeKinds.emplace_back(factorization.begin(),
                                         factorization.end());
    }
    parts.push_back(std::move(part));
  }

  BlockedBasisEnumeration result;
  BlockedBasisCandidate prefix;
  enumerateBlockedBasisProduct(parts, 0, options, prefix, result);
  if (result.shapes.empty())
    return std::nullopt;
  result.complete &= factorizationComplete;
  result.shapes.front().identity = true;
  return result;
}

static bool addContextExpressionToRow(SmallVectorImpl<DynamicAPInt> &row,
                                      const ScheduleAffineExpr &expression,
                                      const DynamicAPInt &scale,
                                      unsigned symbolBegin, unsigned numTiles,
                                      unsigned numSymbols) {
  if (expression.coefficients.size() != numTiles + numSymbols ||
      llvm::any_of(
          ArrayRef<int64_t>(expression.coefficients).take_front(numTiles),
          [](int64_t coefficient) { return coefficient != 0; }))
    return false;
  for (unsigned symbol = 0; symbol < numSymbols; ++symbol)
    row[symbolBegin + symbol] +=
        scale * expression.coefficients[numTiles + symbol];
  row.back() += scale * expression.constant;
  return true;
}

static SmallVector<DynamicAPInt, 4>
getStaticBlockStrides(ArrayRef<int64_t> extents) {
  assert(!extents.empty() &&
         llvm::all_of(extents, [](int64_t extent) { return extent > 0; }));
  SmallVector<DynamicAPInt, 4> strides(extents.size(), DynamicAPInt(1));
  for (unsigned axis = extents.size(); axis-- > 1;)
    strides[axis - 1] = strides[axis] * extents[axis];
  return strides;
}

static bool addAxisBounds(IntegerRelation &relation, unsigned variable,
                          const DenseAxisBounds &bounds, unsigned symbolBegin,
                          unsigned numTiles, unsigned numSymbols) {
  SmallVector<DynamicAPInt, 16> lower(relation.getNumVars() + 1,
                                      DynamicAPInt(0));
  lower[variable] = 1;
  if (!addContextExpressionToRow(lower, bounds.lowerInclusive, DynamicAPInt(-1),
                                 symbolBegin, numTiles, numSymbols))
    return false;
  relation.addInequality(lower);
  SmallVector<DynamicAPInt, 16> upper(relation.getNumVars() + 1,
                                      DynamicAPInt(0));
  upper[variable] = -1;
  if (!addContextExpressionToRow(upper, bounds.upperExclusive, DynamicAPInt(1),
                                 symbolBegin, numTiles, numSymbols))
    return false;
  upper.back() -= 1;
  relation.addInequality(upper);
  return true;
}

/// Build independent row-major equalities for static blocks and identity
/// equalities for the already-decomposed dynamic axes between them.
static std::optional<PresburgerRelation>
buildBlockedRowMajorBasis(const BlockedBasisCandidate &result,
                          const BlockedBasisCandidate &source,
                          ArrayRef<DenseAxisBounds> sourceCoordinateBounds,
                          unsigned numTiles, unsigned numSymbols) {
  if (sourceCoordinateBounds.size() != source.shape.axes.size())
    return std::nullopt;
  PresburgerSpace space = PresburgerSpace::getRelationSpace(
      result.shape.axes.size(), source.shape.axes.size(), numSymbols);
  IntegerRelation basis(space);
  unsigned sourceBegin = result.shape.axes.size();
  unsigned symbolBegin = sourceBegin + source.shape.axes.size();
  unsigned resultAxis = 0, sourceAxis = 0;

  while (resultAxis < result.extentKinds.size() ||
         sourceAxis < source.extentKinds.size()) {
    if (resultAxis == result.extentKinds.size() ||
        sourceAxis == source.extentKinds.size())
      return std::nullopt;
    bool resultDynamic = result.extentKinds[resultAxis] == 0;
    bool sourceDynamic = source.extentKinds[sourceAxis] == 0;
    if (resultDynamic || sourceDynamic) {
      if (!resultDynamic || !sourceDynamic)
        return std::nullopt;
      SmallVector<DynamicAPInt, 16> equality(space.getNumVars() + 1,
                                             DynamicAPInt(0));
      equality[resultAxis] = -1;
      equality[sourceBegin + sourceAxis] = 1;
      if (!addContextExpressionToRow(
              equality, result.shape.axes[resultAxis].lowerInclusive,
              DynamicAPInt(1), symbolBegin, numTiles, numSymbols) ||
          !addContextExpressionToRow(
              equality, sourceCoordinateBounds[sourceAxis].lowerInclusive,
              DynamicAPInt(-1), symbolBegin, numTiles, numSymbols))
        return std::nullopt;
      basis.addEquality(equality);
      ++resultAxis;
      ++sourceAxis;
      continue;
    }

    unsigned resultEnd = resultAxis;
    while (resultEnd < result.extentKinds.size() &&
           result.extentKinds[resultEnd] != 0)
      ++resultEnd;
    unsigned sourceEnd = sourceAxis;
    while (sourceEnd < source.extentKinds.size() &&
           source.extentKinds[sourceEnd] != 0)
      ++sourceEnd;
    ArrayRef<int64_t> resultExtents =
        ArrayRef<int64_t>(result.extentKinds)
            .slice(resultAxis, resultEnd - resultAxis);
    ArrayRef<int64_t> sourceExtents =
        ArrayRef<int64_t>(source.extentKinds)
            .slice(sourceAxis, sourceEnd - sourceAxis);
    SmallVector<DynamicAPInt, 4> resultStrides =
        getStaticBlockStrides(resultExtents);
    SmallVector<DynamicAPInt, 4> sourceStrides =
        getStaticBlockStrides(sourceExtents);
    DynamicAPInt resultVolume = resultStrides.front() * resultExtents.front();
    DynamicAPInt sourceVolume = sourceStrides.front() * sourceExtents.front();
    if (resultVolume != sourceVolume)
      return std::nullopt;

    SmallVector<DynamicAPInt, 16> address(space.getNumVars() + 1,
                                          DynamicAPInt(0));
    for (unsigned local = 0; local < resultExtents.size(); ++local) {
      unsigned axis = resultAxis + local;
      address[axis] = -resultStrides[local];
      if (!addAxisBounds(basis, axis, result.shape.axes[axis], symbolBegin,
                         numTiles, numSymbols) ||
          !addContextExpressionToRow(
              address, result.shape.axes[axis].lowerInclusive,
              resultStrides[local], symbolBegin, numTiles, numSymbols))
        return std::nullopt;
    }
    for (unsigned local = 0; local < sourceExtents.size(); ++local) {
      unsigned axis = sourceAxis + local;
      address[sourceBegin + axis] = sourceStrides[local];
      if (!addAxisBounds(basis, sourceBegin + axis,
                         sourceCoordinateBounds[axis], symbolBegin, numTiles,
                         numSymbols) ||
          !addContextExpressionToRow(
              address, sourceCoordinateBounds[axis].lowerInclusive,
              -sourceStrides[local], symbolBegin, numTiles, numSymbols))
        return std::nullopt;
    }
    basis.addEquality(address);
    resultAxis = resultEnd;
    sourceAxis = sourceEnd;
  }
  return PresburgerRelation(basis);
}

static std::optional<TransformationSchedule> tryDirectAffine(
    const PresburgerRelation &normalized, unsigned numTiles,
    SynthesisState &state,
    std::optional<KnownStaticCenterBounds> knownBounds = std::nullopt,
    bool candidateAlreadyBegun = false) {
  if (!candidateAlreadyBegun && !state.beginCandidate())
    return std::nullopt;
  IntegerRelation relation =
      canonicalizeConstraintRows(normalized.getDisjunct(0));
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  unsigned inputBegin = numTiles + numOutputs;
  unsigned symbolBegin = inputBegin + numInputs;

  SmallVector<DenseAxisBounds, 4> knownOutputBounds;
  std::optional<SemanticDenseDomain> denseDomain;
  if (knownBounds) {
    if (knownBounds->outputExtents.size() != numOutputs ||
        knownBounds->inputExtents.size() != numInputs ||
        knownBounds->inputLowers.size() != numInputs)
      return std::nullopt;
    for (int64_t extent : knownBounds->outputExtents) {
      ScheduleAffineExpr expression;
      expression.coefficients.resize(numTiles + numSymbols, 0);
      expression.constant = extent;
      knownOutputBounds.push_back(zeroBasedBounds(expression));
    }
  } else {
    denseDomain =
        deriveSemanticDenseDomain(normalized.getDomainSet(), numTiles);
    if (!denseDomain)
      return std::nullopt;
  }
  ArrayRef<DenseAxisBounds> outputBounds =
      knownBounds ? ArrayRef<DenseAxisBounds>(knownOutputBounds)
                  : ArrayRef<DenseAxisBounds>(denseDomain->bounds);
  SmallVector<SmallVector<int64_t, 16>, 8> canonicalRows =
      getEqualityCandidateRows(relation);

  // A dense carrier can box holes in an access footprint, but the physical
  // coordinate bounds are semantic extrema of the exact access relation.
  SmallVector<DenseAxisBounds, 4> physicalBounds;
  if (knownBounds) {
    for (unsigned input = 0; input < numInputs; ++input) {
      ScheduleAffineExpr lower, upper;
      lower.coefficients.resize(numTiles + numSymbols, 0);
      upper.coefficients.resize(numTiles + numSymbols, 0);
      lower.constant = knownBounds->inputLowers[input];
      if (!checkedAdd(lower.constant, knownBounds->inputExtents[input],
                      upper.constant))
        return std::nullopt;
      physicalBounds.push_back({lower, upper});
    }
  } else {
    std::optional<SemanticDenseDomain> physicalDomain =
        deriveSemanticPhysicalBounds(normalized, numTiles);
    if (!physicalDomain || physicalDomain->bounds.size() != numInputs)
      return std::nullopt;
    physicalBounds = std::move(physicalDomain->bounds);
  }

  SmallVector<ScheduleAffineExpr, 4> origins(numInputs);
  SmallVector<SmallVector<int64_t, 4>, 4> matrix(
      numInputs, SmallVector<int64_t, 4>(numOutputs, 0));
  bool foundAllInputs = true;
  for (unsigned input = 0; input < numInputs; ++input) {
    bool found = false;
    for (ArrayRef<int64_t> row : canonicalRows) {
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
    if (!found) {
      foundAllInputs = false;
      break;
    }
  }

  if (!foundAllInputs) {
    std::optional<SemanticAffineAccess> semantic = extractAddressPermutation(
        relation, outputBounds, physicalBounds, numTiles, numSymbols);
    if (!semantic)
      semantic =
          extractSampledStaticAffineAccess(normalized, outputBounds, numTiles);
    // Symbolic lexicographic recovery can be expensive and composed radix
    // relations often express the same affine function through noncanonical
    // div pieces. The basis search has a separate exact permutation
    // enumerator for those centers.
    if (!semantic)
      semantic = extractSemanticAffineAccess(normalized, numTiles);
    if (!semantic)
      return std::nullopt;
    origins = std::move(semantic->origins);
    matrix = std::move(semantic->matrix);
    for (ArrayRef<int64_t> row : matrix) {
      if (llvm::any_of(row,
                       [&](int64_t coefficient) {
                         return coefficient < 0 ||
                                static_cast<uint64_t>(coefficient) >
                                    state.options.maxParameterMagnitude;
                       }) ||
          llvm::count_if(row, [](int64_t coefficient) {
            return coefficient != 0;
          }) > state.options.maxWindowRank)
        return std::nullopt;
    }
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
  absorbCropIntoExistingTemporalSlice(matrix, temporalOrigins, crop.offsets);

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
    schedule.localInputCarrier.axesMayContainUnobservedElements.push_back(
        !isDenseOneDimensionalImage(matrix[input], localBounds));
  }
  return schedule;
}

/// Enumerate pure axis permutations as exact semantic candidates. This avoids
/// depending on a composed relation exposing coordinate equalities
/// syntactically: radix locals and bounded address equalities often obscure an
/// otherwise simple transpose.
static std::optional<TransformationSchedule> tryPurePermutation(
    const PresburgerRelation &normalized, unsigned numTiles,
    SynthesisState &state,
    std::optional<KnownStaticCenterBounds> knownBounds = std::nullopt) {
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  if (numOutputs == 0 || numOutputs != numInputs)
    return std::nullopt;

  SmallVector<DenseAxisBounds, 4> outputBounds;
  SmallVector<int64_t, 4> outputExtents, inputExtents, inputLowers;
  if (knownBounds) {
    if (knownBounds->outputExtents.size() != numOutputs ||
        knownBounds->inputExtents.size() != numInputs ||
        knownBounds->inputLowers.size() != numInputs)
      return std::nullopt;
    outputExtents.assign(knownBounds->outputExtents.begin(),
                         knownBounds->outputExtents.end());
    inputExtents.assign(knownBounds->inputExtents.begin(),
                        knownBounds->inputExtents.end());
    inputLowers.assign(knownBounds->inputLowers.begin(),
                       knownBounds->inputLowers.end());
    for (int64_t extent : outputExtents) {
      ScheduleAffineExpr expression;
      expression.coefficients.resize(numTiles + numSymbols, 0);
      expression.constant = extent;
      outputBounds.push_back(zeroBasedBounds(expression));
    }
  } else {
    std::optional<SemanticDenseDomain> denseDomain =
        deriveSemanticDenseDomain(normalized.getDomainSet(), numTiles);
    if (!denseDomain)
      return std::nullopt;
    outputBounds = denseDomain->bounds;
    for (const DenseAxisBounds &bounds : outputBounds) {
      int64_t extent, lower;
      if (!staticExtent(bounds, extent, lower))
        return std::nullopt;
      outputExtents.push_back(extent);
    }
    std::optional<SemanticDenseDomain> physicalDomain =
        deriveSemanticPhysicalBounds(normalized, numTiles);
    if (!physicalDomain || physicalDomain->bounds.size() != numInputs)
      return std::nullopt;
    for (const DenseAxisBounds &bounds : physicalDomain->bounds) {
      int64_t extent, lower;
      if (!staticExtent(bounds, extent, lower))
        return std::nullopt;
      inputExtents.push_back(extent);
      inputLowers.push_back(lower);
    }
  }

  SmallVector<unsigned, 4> permutation(numOutputs);
  std::iota(permutation.begin(), permutation.end(), 0);
  do {
    bool compatible = true;
    for (unsigned input = 0; input < numInputs; ++input)
      compatible &= inputExtents[input] == outputExtents[permutation[input]];
    if (!compatible)
      continue;
    if (!state.beginCandidate())
      return std::nullopt;

    PresburgerRelation normalizeStage =
        buildNormalizeOutputStage(normalized, outputBounds, numTiles);
    SmallVector<ScheduleAffineExpr, 4> zeroOffsets(numOutputs);
    for (ScheduleAffineExpr &offset : zeroOffsets)
      offset.coefficients.resize(numTiles + numSymbols, 0);
    PresburgerRelation temporalStage =
        buildTemporalSliceStage(zeroOffsets, numTiles, numSymbols);
    PresburgerRelation transposeStage =
        buildTransposeStage(permutation, numSymbols);
    PresburgerRelation cropStage = buildCropStage(inputLowers, numSymbols);
    PresburgerRelation reconstructed = normalizeStage;
    reconstructed.compose(temporalStage);
    reconstructed.compose(transposeStage);
    reconstructed.compose(cropStage);
    std::optional<bool> equal = state.proveEqual(normalized, reconstructed);
    if (!equal)
      return std::nullopt;
    if (!*equal)
      continue;

    TransformationSchedule schedule(numTiles, normalized, reconstructed);
    schedule.proofStages.emplace_back(SchedulePrimitiveKind::NormalizeOutput,
                                      normalizeStage);
    schedule.proofStages.emplace_back(SchedulePrimitiveKind::TemporalSlice,
                                      temporalStage);
    schedule.proofStages.emplace_back(SchedulePrimitiveKind::Transpose,
                                      transposeStage);
    schedule.proofStages.emplace_back(SchedulePrimitiveKind::Crop, cropStage);
    for (int64_t extent : outputExtents) {
      ScheduleAffineExpr expression;
      expression.coefficients.resize(numTiles + numSymbols, 0);
      expression.constant = extent;
      schedule.localOutputShape.axes.push_back(zeroBasedBounds(expression));
    }
    for (int64_t extent : inputExtents) {
      ScheduleAffineExpr expression;
      expression.coefficients.resize(numTiles + numSymbols, 0);
      expression.constant = extent;
      schedule.localInputCarrier.shape.axes.push_back(
          zeroBasedBounds(expression));
    }
    schedule.localInputCarrier.axesMayContainUnobservedElements.resize(
        numInputs);
    if (!isIdentityPermutation(permutation))
      schedule.transpose = TransposeStep{permutation};
    if (llvm::any_of(inputLowers, [](int64_t lower) { return lower != 0; }))
      schedule.crop = CropStep{inputLowers};
    for (unsigned input = 0; input < numInputs; ++input)
      schedule.decomposition.axes.push_back({permutation[input], input, 1});
    return schedule;
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  return std::nullopt;
}

static std::optional<TransformationSchedule>
tryStaticReshape(const PresburgerRelation &normalized, unsigned numTiles,
                 SynthesisState &state, bool &sawDynamicShape) {
  if (!state.beginCandidate())
    return std::nullopt;
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();

  std::optional<SemanticDenseDomain> denseDomain =
      deriveSemanticDenseDomain(normalized.getDomainSet(), numTiles);
  if (!denseDomain)
    return std::nullopt;
  ArrayRef<DenseAxisBounds> outputBounds = denseDomain->bounds;
  SmallVector<int64_t, 4> outputExtents, inputExtents, inputLowers;
  for (unsigned i = 0; i < numOutputs; ++i) {
    int64_t extent, lower;
    if (!staticExtent(outputBounds[i], extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    (void)lower;
    outputExtents.push_back(extent);
  }
  std::optional<SemanticDenseDomain> physicalDomain =
      deriveSemanticPhysicalBounds(normalized, numTiles);
  if (!physicalDomain || physicalDomain->bounds.size() != numInputs)
    return std::nullopt;
  for (const DenseAxisBounds &bounds : physicalDomain->bounds) {
    int64_t extent, lower;
    if (!staticExtent(bounds, extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    inputExtents.push_back(extent);
    inputLowers.push_back(lower);
  }

  DynamicAPInt inputVolume(1), outputVolume(1);
  for (int64_t extent : inputExtents)
    inputVolume *= extent;
  for (int64_t extent : outputExtents)
    outputVolume *= extent;
  if (inputVolume != outputVolume)
    return std::nullopt;

  SmallVector<DynamicAPInt, 4> inputStrides(numInputs, DynamicAPInt(1));
  SmallVector<DynamicAPInt, 4> outputStrides(numOutputs, DynamicAPInt(1));
  for (unsigned i = numInputs; i-- > 1;)
    inputStrides[i - 1] = inputStrides[i] * inputExtents[i];
  for (unsigned i = numOutputs; i-- > 1;)
    outputStrides[i - 1] = outputStrides[i] * outputExtents[i];

  // Build a genuinely tile-independent reshape relation. NormalizeOutput
  // carries the exact tiled logical domain, the zero-offset temporal stage
  // drops tile coordinates, and BasisTransition maps zero-based result
  // coordinates to physical source coordinates.
  PresburgerSpace basisSpace = PresburgerSpace::getRelationSpace(
      numOutputs, numInputs, normalized.getNumSymbolVars());
  IntegerRelation basisRelation(basisSpace);
  unsigned basisInputBegin = numOutputs;
  for (unsigned output = 0; output < numOutputs; ++output) {
    SmallVector<DynamicAPInt, 16> lower(basisSpace.getNumVars() + 1,
                                        DynamicAPInt(0));
    lower[output] = 1;
    basisRelation.addInequality(lower);
    SmallVector<DynamicAPInt, 16> upper(basisSpace.getNumVars() + 1,
                                        DynamicAPInt(0));
    upper[output] = -1;
    upper.back() = DynamicAPInt(outputExtents[output] - 1);
    basisRelation.addInequality(upper);
  }
  for (unsigned input = 0; input < numInputs; ++input) {
    SmallVector<DynamicAPInt, 16> lower(basisSpace.getNumVars() + 1,
                                        DynamicAPInt(0));
    lower[basisInputBegin + input] = 1;
    lower.back() = DynamicAPInt(-inputLowers[input]);
    basisRelation.addInequality(lower);
    SmallVector<DynamicAPInt, 16> upper(basisSpace.getNumVars() + 1,
                                        DynamicAPInt(0));
    upper[basisInputBegin + input] = -1;
    upper.back() = DynamicAPInt(inputLowers[input]) + inputExtents[input] - 1;
    basisRelation.addInequality(upper);
  }
  SmallVector<DynamicAPInt, 16> basisAddress(basisSpace.getNumVars() + 1,
                                             DynamicAPInt(0));
  for (unsigned output = 0; output < numOutputs; ++output)
    basisAddress[output] = -outputStrides[output];
  for (unsigned input = 0; input < numInputs; ++input) {
    basisAddress[basisInputBegin + input] = inputStrides[input];
    basisAddress.back() -= inputStrides[input] * inputLowers[input];
  }
  basisRelation.addEquality(basisAddress);
  PresburgerRelation basis(basisRelation);

  SmallVector<ScheduleAffineExpr, 4> zeroOffsets(numOutputs);
  for (ScheduleAffineExpr &offset : zeroOffsets)
    offset.coefficients.resize(numTiles + normalized.getNumSymbolVars(), 0);
  PresburgerRelation normalizeStage =
      buildNormalizeOutputStage(normalized, outputBounds, numTiles);
  PresburgerRelation temporalStage = buildTemporalSliceStage(
      zeroOffsets, numTiles, normalized.getNumSymbolVars());
  PresburgerRelation factorized = normalizeStage;
  factorized.compose(temporalStage);
  factorized.compose(basis);
  std::optional<bool> equal = state.proveEqual(normalized, factorized);
  if (!equal || !*equal)
    return std::nullopt;
  TransformationSchedule schedule(numTiles, normalized, factorized);
  for (int64_t extent : outputExtents) {
    ScheduleAffineExpr expr;
    expr.coefficients.resize(numTiles + normalized.getNumSymbolVars(), 0);
    expr.constant = extent;
    schedule.localOutputShape.axes.push_back(zeroBasedBounds(expr));
  }
  // The local carrier is the result basis consumed before the physical source
  // reshape, not the post-reshape physical tensor shape.
  for (int64_t extent : outputExtents) {
    ScheduleAffineExpr expr;
    expr.coefficients.resize(numTiles + normalized.getNumSymbolVars(), 0);
    expr.constant = extent;
    schedule.localInputCarrier.shape.axes.push_back(zeroBasedBounds(expr));
  }
  schedule.localInputCarrier.axesMayContainUnobservedElements.resize(
      numOutputs);
  schedule.basisTransition.emplace(inputExtents, outputExtents, basis);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::NormalizeOutput,
                                    normalizeStage);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::TemporalSlice,
                                    temporalStage);
  schedule.proofStages.emplace_back(SchedulePrimitiveKind::BasisTransition,
                                    basis);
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
  IntegerRelation relation =
      canonicalizeConstraintRows(normalized.getDisjunct(0));
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  if (numInputs == 0 || numOutputs == 0)
    return std::nullopt;
  unsigned inputBegin = numTiles + numOutputs;
  unsigned symbolBegin = inputBegin + numInputs;

  std::optional<SemanticDenseDomain> denseDomain =
      deriveSemanticDenseDomain(normalized.getDomainSet(), numTiles);
  if (!denseDomain)
    return std::nullopt;
  ArrayRef<DenseAxisBounds> outputBounds = denseDomain->bounds;

  SmallVector<int64_t, 4> inputExtents, inputLowers;
  std::optional<SemanticDenseDomain> physicalDomain =
      deriveSemanticPhysicalBounds(normalized, numTiles);
  if (!physicalDomain || physicalDomain->bounds.size() != numInputs)
    return std::nullopt;
  for (const DenseAxisBounds &bounds : physicalDomain->bounds) {
    int64_t extent, lower;
    if (!staticExtent(bounds, extent, lower)) {
      sawDynamicShape = true;
      return std::nullopt;
    }
    inputExtents.push_back(extent);
    inputLowers.push_back(lower);
  }

  // The flattened extent and its strides are materialized in the int64_t
  // schedule descriptor. Unlike proof arithmetic, overflow here means that no
  // representable schedule can be returned by the current API.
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
  SmallVector<SmallVector<int64_t, 16>, 8> canonicalRows =
      getEqualityCandidateRows(relation);
  for (ArrayRef<int64_t> row : canonicalRows) {
    if (hasAnyNonZero(row, symbolBegin + numSymbols,
                      symbolBegin + numSymbols + relation.getNumLocalVars()))
      continue;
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

  TransformationSchedule schedule(numTiles, normalized, normalized);
  SmallVector<DenseAxisBounds, 4> localBounds;
  for (const DenseAxisBounds &bound : outputBounds) {
    std::optional<ScheduleAffineExpr> extent =
        subtract(bound.upperExclusive, bound.lowerInclusive);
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
    temporalOrigins[output] = outputBounds[output].lowerInclusive;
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
                    outputBounds[output].lowerInclusive.constant,
                    contribution) ||
        !checkedAdd(cropOffset, contribution, cropOffset))
      return std::nullopt;
  }
  if (cropOffset == std::numeric_limits<int64_t>::min())
    return std::nullopt;
  SmallVector<int64_t, 1> cropOffsets{cropOffset};
  absorbCropIntoExistingTemporalSlice(windowMatrix, temporalOrigins,
                                      cropOffsets);
  cropOffset = cropOffsets.front();

  PresburgerRelation normalizeStage =
      buildNormalizeOutputStage(normalized, outputBounds, numTiles);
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
  schedule.localInputCarrier.axesMayContainUnobservedElements.push_back(
      !isDenseOneDimensionalImage(outputCoefficients, localBounds));

  return schedule;
}

static void populateScheduleCost(TransformationSchedule &schedule) {
  schedule.cost.basisTransitions = schedule.outputBasisTransition.has_value() +
                                   schedule.basisTransition.has_value();
  schedule.cost.crops = schedule.crop.has_value();
  schedule.cost.windows = schedule.window.has_value();
  schedule.cost.transposes = schedule.transpose.has_value();
  schedule.cost.temporalSlices = schedule.temporalSlice.has_value();
}

/// Target-independent v1 ordering: first minimize the number of materialized
/// primitives, then transpose count, then basis changes and generalized
/// windows. Remaining fields make the result deterministic.
static bool isBetterSchedule(const TransformationSchedule &lhs,
                             const TransformationSchedule &rhs) {
  auto key = [](const TransformationSchedule &schedule) {
    return std::tuple(schedule.cost.getOperationCount(),
                      schedule.cost.transposes, schedule.cost.basisTransitions,
                      schedule.cost.windows, schedule.cost.temporalSlices,
                      schedule.cost.crops, schedule.proofStages.size());
  };
  return key(lhs) < key(rhs);
}

static bool shapeDependsOnTiles(const DenseShape &shape, unsigned numTiles) {
  auto expressionDependsOnTiles = [numTiles](const ScheduleAffineExpr &expr) {
    return llvm::any_of(
        ArrayRef<int64_t>(expr.coefficients).take_front(numTiles),
        [](int64_t coefficient) { return coefficient != 0; });
  };
  return llvm::any_of(shape.axes, [&](const DenseAxisBounds &axis) {
    return expressionDependsOnTiles(axis.lowerInclusive) ||
           expressionDependsOnTiles(axis.upperExclusive);
  });
}

/// Exhaust the v1 basis sandwich:
///
///   normalized output -> optional row-major basis -> affine center
///                     -> optional row-major source basis -> physical input
///
/// Consecutive row-major reshapes collapse to one on either side of the affine
/// center, so enumerating one ordered factorization per side covers arbitrary
/// chains whose intervening non-reshape operations have already been folded
/// into the center's transpose/window/crop/slice descriptors.
static std::optional<TransformationSchedule>
tryBasisSandwich(const PresburgerRelation &normalized, unsigned numTiles,
                 SynthesisState &state, bool &sawDynamicShape) {
  unsigned numOutputs = normalized.getNumDomainVars() - numTiles;
  unsigned numInputs = normalized.getNumRangeVars();
  unsigned numSymbols = normalized.getNumSymbolVars();
  if (numOutputs == 0 || numInputs == 0)
    return std::nullopt;

  std::optional<SemanticDenseDomain> denseDomain =
      deriveSemanticDenseDomain(normalized.getDomainSet(), numTiles);
  if (!denseDomain)
    return std::nullopt;

  DenseShape outputShape, inputShape;
  for (const DenseAxisBounds &bounds : denseDomain->bounds) {
    std::optional<ScheduleAffineExpr> extent = getZeroBasedExtent(bounds);
    if (!extent)
      return std::nullopt;
    if (!extent->isConstant())
      sawDynamicShape = true;
    outputShape.axes.push_back(zeroBasedBounds(*extent));
  }
  SmallVector<DenseAxisBounds, 4> physicalInputBounds;
  std::optional<SemanticDenseDomain> physicalDomain =
      deriveSemanticPhysicalBounds(normalized, numTiles);
  if (!physicalDomain || physicalDomain->bounds.size() != numInputs)
    return std::nullopt;
  for (const DenseAxisBounds &bounds : physicalDomain->bounds) {
    std::optional<ScheduleAffineExpr> extent = getZeroBasedExtent(bounds);
    if (!extent)
      return std::nullopt;
    if (!extent->isConstant())
      sawDynamicShape = true;
    inputShape.axes.push_back(zeroBasedBounds(*extent));
    physicalInputBounds.push_back(bounds);
  }

  std::optional<BlockedBasisEnumeration> outputBases =
      enumerateBlockedBases(outputShape.axes, state.options);
  std::optional<BlockedBasisEnumeration> inputBases =
      enumerateBlockedBases(inputShape.axes, state.options);
  if (!outputBases || !inputBases)
    return std::nullopt;
  bool factorizationTruncated = !outputBases->complete || !inputBases->complete;

  PresburgerRelation normalizeStage =
      buildNormalizeOutputStage(normalized, denseDomain->bounds, numTiles,
                                /*preserveExactDomain=*/true);
  PresburgerRelation zeroBasedToPhysical = normalizeStage;
  zeroBasedToPhysical.inverse();
  zeroBasedToPhysical.compose(normalized);

  std::optional<TransformationSchedule> best;
  const BlockedBasisCandidate &originalOutputBasis =
      outputBases->shapes.front();
  const BlockedBasisCandidate &originalInputBasis = inputBases->shapes.front();
  for (const BlockedBasisCandidate &outputBasis : outputBases->shapes) {
    bool outputIdentity = outputBasis.identity;
    bool outputBasisAllowed =
        outputIdentity || (!shapeDependsOnTiles(outputShape, numTiles) &&
                           !shapeDependsOnTiles(outputBasis.shape, numTiles));
    auto inputBasisAllowed = [&](const BlockedBasisCandidate &inputBasis) {
      return inputBasis.identity ||
             (!shapeDependsOnTiles(inputShape, numTiles) &&
              !shapeDependsOnTiles(inputBasis.shape, numTiles));
    };
    bool hasTileDependentPair = llvm::any_of(
        inputBases->shapes, [&](const BlockedBasisCandidate &inputBasis) {
          return !(outputIdentity && inputBasis.identity) &&
                 (!outputBasisAllowed || !inputBasisAllowed(inputBasis));
        });
    bool hasAdmissiblePair =
        outputBasisAllowed &&
        llvm::any_of(inputBases->shapes,
                     [&](const BlockedBasisCandidate &inputBasis) {
                       if (outputIdentity && inputBasis.identity)
                         return false;
                       return inputBasisAllowed(inputBasis);
                     });
    if (!hasAdmissiblePair) {
      state.sawTileDependentBasis |= hasTileDependentPair;
      continue;
    }
    // Avoid constructing the shared output-side relation when no basis-pair
    // candidate can be examined.
    if (!state.hasCandidateBudget())
      return best;
    std::optional<PresburgerRelation> logicalBasis =
        buildBlockedRowMajorBasis(originalOutputBasis, outputBasis,
                                  outputBasis.shape.axes, numTiles, numSymbols);
    if (!logicalBasis)
      continue;
    PresburgerRelation liftedLogicalBasis =
        liftWithIdentityPrefix(*logicalBasis, numTiles);
    PresburgerRelation basisToPhysical = liftedLogicalBasis;
    basisToPhysical.inverse();
    basisToPhysical.compose(zeroBasedToPhysical);

    for (const BlockedBasisCandidate &inputBasis : inputBases->shapes) {
      bool inputIdentity = inputBasis.identity;
      // The direct recognizer already covers the identity/identity pair.
      if (outputIdentity && inputIdentity)
        continue;
      // Basis transitions are outside the tile loop. Tile-ragged shapes may
      // pass through an identity side of the center, but cannot appear in a
      // materialized output- or source-basis descriptor.
      if ((!outputIdentity &&
           (shapeDependsOnTiles(outputShape, numTiles) ||
            shapeDependsOnTiles(outputBasis.shape, numTiles))) ||
          (!inputIdentity && (shapeDependsOnTiles(inputShape, numTiles) ||
                              shapeDependsOnTiles(inputBasis.shape, numTiles))))
        continue;
      // A basis pair is the expensive spatial candidate: charge it before
      // building, composing, or simplifying its center relation. A subsequent
      // permutation fallback enumerates and charges its own hypotheses.
      if (!state.beginCandidate())
        return best;

      std::optional<PresburgerRelation> sourceBasis;
      PresburgerRelation center = basisToPhysical;
      if (!inputIdentity) {
        sourceBasis = buildBlockedRowMajorBasis(inputBasis, originalInputBasis,
                                                physicalInputBounds, numTiles,
                                                numSymbols);
        if (!sourceBasis)
          continue;
        PresburgerRelation physicalToBasis = *sourceBasis;
        physicalToBasis.inverse();
        center.compose(physicalToBasis);
      }
      center = center.simplify().computeReprWithOnlyDivLocals();
      if (center.getNumDisjuncts() != 1 || !center.hasOnlyDivLocals())
        continue;

      std::optional<KnownStaticCenterBounds> centerBounds;
      SmallVector<int64_t, 4> staticOutputExtents, staticInputExtents,
          staticInputLowers;
      bool allStatic = true;
      for (const DenseAxisBounds &bounds : outputBasis.shape.axes) {
        int64_t extent, lower;
        if (!staticExtent(bounds, extent, lower)) {
          allStatic = false;
          break;
        }
        staticOutputExtents.push_back(extent);
      }
      ArrayRef<DenseAxisBounds> centerPhysicalBounds =
          inputIdentity ? ArrayRef<DenseAxisBounds>(physicalInputBounds)
                        : ArrayRef<DenseAxisBounds>(inputBasis.shape.axes);
      if (allStatic)
        for (const DenseAxisBounds &bounds : centerPhysicalBounds) {
          int64_t extent, lower;
          if (!staticExtent(bounds, extent, lower)) {
            allStatic = false;
            break;
          }
          staticInputExtents.push_back(extent);
          staticInputLowers.push_back(lower);
        }
      if (allStatic)
        centerBounds.emplace(KnownStaticCenterBounds{
            staticOutputExtents, staticInputExtents, staticInputLowers});
      std::optional<TransformationSchedule> affine =
          tryDirectAffine(center, numTiles, state, centerBounds,
                          /*candidateAlreadyBegun=*/true);
      if (!affine && state.budgetStatus == ScheduleSynthesisStatus::Success)
        affine = tryPurePermutation(center, numTiles, state, centerBounds);
      if (!affine) {
        if (state.budgetStatus != ScheduleSynthesisStatus::Success)
          return best;
        // Static sampling proposes every affine center when there is no
        // context. With tiles or symbols, failure of the syntactic/SNF path is
        // not a semantic proof that no affine origin exists.
        if (numTiles + numSymbols != 0)
          state.searchWasInconclusive = true;
        continue;
      }

      TransformationSchedule candidate(numTiles, normalized, normalized);
      candidate.localOutputShape = outputShape;
      candidate.decomposedOutputShape = affine->localOutputShape;
      candidate.localInputCarrier = affine->localInputCarrier;
      candidate.crop = affine->crop;
      candidate.window = affine->window;
      candidate.transpose = affine->transpose;
      candidate.temporalSlice = affine->temporalSlice;
      candidate.decomposition = affine->decomposition;
      if (!outputIdentity)
        candidate.outputBasisTransition.emplace(outputBasis.shape, outputShape,
                                                *logicalBasis);
      if (!inputIdentity)
        candidate.basisTransition.emplace(inputShape, inputBasis.shape,
                                          *sourceBasis);

      candidate.proofStages.emplace_back(SchedulePrimitiveKind::NormalizeOutput,
                                         normalizeStage);
      PresburgerRelation reconstructed = normalizeStage;
      if (!outputIdentity) {
        reconstructed.compose(liftedLogicalBasis);
        candidate.proofStages.emplace_back(
            SchedulePrimitiveKind::BasisTransition, liftedLogicalBasis);
      }
      for (const SchedulePrimitive &stage : affine->proofStages) {
        reconstructed.compose(stage.relation);
        candidate.proofStages.push_back(stage);
      }
      if (!inputIdentity) {
        reconstructed.compose(*sourceBasis);
        candidate.proofStages.emplace_back(
            SchedulePrimitiveKind::BasisTransition, *sourceBasis);
      }
      std::optional<bool> equal = state.proveEqual(normalized, reconstructed);
      if (!equal)
        return best;
      if (!*equal)
        continue;
      std::optional<bool> exactBounds = proveDenseBoundsExact(
          normalized.getDomainSet(), *denseDomain, numTiles, state);
      if (!exactBounds)
        return best;
      if (!*exactBounds)
        continue;
      candidate.reconstructedAccess = reconstructed;
      populateScheduleCost(candidate);
      if (!best || isBetterSchedule(candidate, *best))
        best = std::move(candidate);
      if (state.options.searchMode == ScheduleSearchMode::Heuristic)
        return best;
    }
  }
  if (factorizationTruncated &&
      state.budgetStatus == ScheduleSynthesisStatus::Success)
    state.budgetStatus = ScheduleSynthesisStatus::SearchBudgetExceeded;
  return best;
}

static ScheduleSynthesisResult makeFailure(ScheduleSynthesisStatus status,
                                           llvm::StringRef diagnostic,
                                           const SynthesisState &state) {
  return {status, std::nullopt, diagnostic.str(), state.candidates,
          state.proofs};
}

static void finalizeSchedule(TransformationSchedule &schedule) {
  if (schedule.decomposedOutputShape.axes.empty())
    schedule.decomposedOutputShape = schedule.localOutputShape;
  assert(schedule.localInputCarrier.axesMayContainUnobservedElements.size() ==
             schedule.localInputCarrier.shape.axes.size() &&
         "carrier hole metadata must be axis-aligned");
  populateScheduleCost(schedule);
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
    : resultToSource(resultToSource) {
  auto appendStaticAxes = [](ArrayRef<int64_t> extents, DenseShape &shape) {
    for (int64_t extent : extents) {
      ScheduleAffineExpr expression;
      expression.constant = extent;
      shape.axes.push_back(zeroBasedBounds(expression));
    }
  };
  appendStaticAxes(sourceExtents, sourceShape);
  appendStaticAxes(resultExtents, resultShape);
}

BasisTransitionStep::BasisTransitionStep(
    const DenseShape &sourceShape, const DenseShape &resultShape,
    const PresburgerRelation &resultToSource)
    : sourceShape(sourceShape), resultShape(resultShape),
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
    return "dynamic radix decomposition must be exposed in the relation";
  case ScheduleSynthesisStatus::UnsupportedTileDependentBasis:
    return "a basis transition cannot depend on tile variables";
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
  PresburgerRelation normalized =
      reorientAccess(divNormalized, numTileVariables);
  std::optional<TransformationSchedule> best =
      tryDirectAffine(normalized, numTileVariables, state);
  if (best) {
    finalizeSchedule(*best);
    // Zero abstract operations is a global lower bound, independent of basis
    // enumeration, so it is immediately optimal even in complete mode.
    if (best->cost.getOperationCount() == 0) {
      best->provenOptimalWithinBudget = true;
      return {ScheduleSynthesisStatus::Success, std::move(best), "",
              state.candidates, state.proofs};
    }
    if (options.searchMode == ScheduleSearchMode::Heuristic)
      return {ScheduleSynthesisStatus::Success, std::move(best), "",
              state.candidates, state.proofs};
  }
  if (state.budgetStatus != ScheduleSynthesisStatus::Success && !best)
    return makeFailure(state.budgetStatus,
                       stringifyScheduleSynthesisStatus(state.budgetStatus),
                       state);

  bool sawDynamicShape = false;
  auto consider = [&](std::optional<TransformationSchedule> candidate) {
    if (!candidate)
      return;
    finalizeSchedule(*candidate);
    if (!best || isBetterSchedule(*candidate, *best))
      best = std::move(candidate);
  };

  if (state.budgetStatus == ScheduleSynthesisStatus::Success)
    consider(
        tryStaticReshape(normalized, numTileVariables, state, sawDynamicShape));
  if (best && options.searchMode == ScheduleSearchMode::Heuristic)
    return {ScheduleSynthesisStatus::Success, std::move(best), "",
            state.candidates, state.proofs};

  if (state.budgetStatus == ScheduleSynthesisStatus::Success)
    consider(tryLinearizedAffine(normalized, numTileVariables, state,
                                 sawDynamicShape));
  if (best && options.searchMode == ScheduleSearchMode::Heuristic)
    return {ScheduleSynthesisStatus::Success, std::move(best), "",
            state.candidates, state.proofs};

  if (state.budgetStatus == ScheduleSynthesisStatus::Success) {
    std::optional<TransformationSchedule> sandwich =
        tryBasisSandwich(normalized, numTileVariables, state, sawDynamicShape);
    consider(std::move(sandwich));
  }

  if (best) {
    best->provenOptimalWithinBudget =
        options.searchMode == ScheduleSearchMode::CompleteBounded &&
        state.budgetStatus == ScheduleSynthesisStatus::Success &&
        !state.searchWasInconclusive;
    std::string diagnostic;
    if (state.budgetStatus != ScheduleSynthesisStatus::Success)
      diagnostic = ("a sound schedule was found, but " +
                    stringifyScheduleSynthesisStatus(state.budgetStatus) +
                    " prevented an optimality proof")
                       .str();
    else if (state.searchWasInconclusive)
      diagnostic = "a sound schedule was found, but some context-dependent "
                   "basis candidates were inconclusive";
    return {ScheduleSynthesisStatus::Success, std::move(best), diagnostic,
            state.candidates, state.proofs};
  }

  if (state.budgetStatus != ScheduleSynthesisStatus::Success)
    return makeFailure(state.budgetStatus,
                       stringifyScheduleSynthesisStatus(state.budgetStatus),
                       state);
  if (state.sawTileDependentBasis)
    return makeFailure(
        ScheduleSynthesisStatus::UnsupportedTileDependentBasis,
        "the required basis transition depends on tile variables", state);
  if (sawDynamicShape)
    return makeFailure(ScheduleSynthesisStatus::UnsupportedDynamicRadix,
                       "dynamic reshape is not explicitly decomposed into "
                       "constant-radix relation dimensions",
                       state);

  ScheduleSynthesisStatus status =
      options.searchMode == ScheduleSearchMode::CompleteBounded &&
              !state.searchWasInconclusive
          ? ScheduleSynthesisStatus::NotRepresentableWithinGrammar
          : ScheduleSynthesisStatus::NoCandidateFound;
  llvm::StringRef diagnostic =
      state.searchWasInconclusive
          ? "context-dependent basis candidates were inconclusive"
          : stringifyScheduleSynthesisStatus(status);
  return makeFailure(status, diagnostic, state);
}

bool presburger::verifyIndexRelationSchedule(
    const TransformationSchedule &schedule) {
  if (schedule.proofStages.empty() ||
      schedule.numTileVariables >
          schedule.normalizedAccess.getNumDomainVars() ||
      schedule.normalizedAccess.getNumDomainVars() !=
          schedule.numTileVariables + schedule.localOutputShape.axes.size() ||
      !schedule.normalizedAccess.getSpace().isCompatible(
          schedule.reconstructedAccess.getSpace()) ||
      schedule.localInputCarrier.axesMayContainUnobservedElements.size() !=
          schedule.localInputCarrier.shape.axes.size())
    return false;
  PresburgerRelation composed = schedule.proofStages.front().relation;
  for (const SchedulePrimitive &stage :
       ArrayRef<SchedulePrimitive>(schedule.proofStages).drop_front()) {
    if (!composed.getSpace().getRangeSpace().isCompatible(
            stage.relation.getSpace().getDomainSpace()))
      return false;
    composed.compose(stage.relation);
  }
  if (!composed.getSpace().isCompatible(
          schedule.reconstructedAccess.getSpace()))
    return false;
  return composed.isEqual(schedule.reconstructedAccess) &&
         composed.isEqual(schedule.normalizedAccess);
}

std::optional<ReductionAxisImpact>
presburger::analyzeReductionAxisImpact(const TransformationSchedule &schedule,
                                       ArrayRef<unsigned> reductionOutputAxes) {
  unsigned outputRank = schedule.decomposedOutputShape.axes.size();
  llvm::SmallBitVector isReduction(outputRank);
  for (unsigned axis : reductionOutputAxes) {
    if (axis >= outputRank || isReduction.test(axis))
      return std::nullopt;
    isReduction.set(axis);
  }

  ReductionAxisImpact result;
  unsigned carrierRank = schedule.localInputCarrier.shape.axes.size();

  // Canonical pure reshape schedules have no explicit affine-center lineage:
  // their decomposed output is the carrier basis itself. Materialize the
  // implicit identity lineage so the result remains about carrier coordinates,
  // not the physical source basis on the other side of the reshape.
  if (schedule.basisTransition && schedule.decomposition.axes.empty() &&
      !schedule.window) {
    const BasisTransitionStep &basis = *schedule.basisTransition;
    if (basis.resultShape.axes.size() != outputRank ||
        carrierRank != outputRank)
      return std::nullopt;
    for (int axis = isReduction.find_first(); axis >= 0;
         axis = isReduction.find_next(axis)) {
      result.contributions.push_back(
          {static_cast<unsigned>(axis), static_cast<unsigned>(axis), 1});
      result.reductionOnlyCarrierAxes.push_back(axis);
    }
    return result;
  }

  llvm::SmallBitVector touchedCarrier(carrierRank);
  llvm::SmallBitVector hasNonReductionContribution(carrierRank);
  for (const AxisLineage &lineage : schedule.decomposition.axes) {
    if (lineage.outputAxis >= outputRank || lineage.carrierAxis >= carrierRank)
      return std::nullopt;
    if (isReduction.test(lineage.outputAxis)) {
      result.contributions.push_back(lineage);
      touchedCarrier.set(lineage.carrierAxis);
    } else {
      hasNonReductionContribution.set(lineage.carrierAxis);
    }
  }
  for (int axis = touchedCarrier.find_first(); axis >= 0;
       axis = touchedCarrier.find_next(axis))
    if (!hasNonReductionContribution.test(axis))
      result.reductionOnlyCarrierAxes.push_back(axis);
  return result;
}
