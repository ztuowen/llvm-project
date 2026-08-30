//===- IndexRelationSchedule.h - Synthesize local tensor views -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_ANALYSIS_PRESBURGER_INDEXRELATIONSCHEDULE_H
#define MLIR_ANALYSIS_PRESBURGER_INDEXRELATIONSCHEDULE_H

#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include <optional>
#include <string>

namespace mlir::presburger {

/// The synthesizer deliberately has a small, non-piecewise grammar.  A result
/// is returned only after its reconstructed access relation has been proved
/// equal to the input relation.
enum class ScheduleSearchMode { Heuristic, CompleteBounded };

enum class ScheduleSynthesisStatus {
  Success,
  InvalidRelation,
  UnsupportedPiecewiseRelation,
  UnsupportedLocalDivision,
  UnsupportedDynamicRadix,
  UnsupportedTileDependentBasis,
  NoCandidateFound,
  NotRepresentableWithinGrammar,
  SearchBudgetExceeded,
  ProofBudgetExceeded
};

llvm::StringRef
stringifyScheduleSynthesisStatus(ScheduleSynthesisStatus status);

struct ScheduleSynthesisOptions {
  ScheduleSearchMode searchMode = ScheduleSearchMode::Heuristic;
  unsigned maxRank = 8;
  unsigned maxWindowRank = 3;
  unsigned maxSpatialCandidates = 10000;
  unsigned maxExactProofs = 128;
  /// Caps both affine-center coefficients and enumerated intermediate static
  /// radices. The original and flat basis shapes are always considered.
  unsigned maxParameterMagnitude = 64;
};

/// An affine integer expression over tile variables followed by symbols.
/// Expressions in a successful v1 schedule never contain output coordinates.
struct ScheduleAffineExpr {
  llvm::SmallVector<int64_t, 8> coefficients;
  int64_t constant = 0;

  bool isConstant() const;
  bool operator==(const ScheduleAffineExpr &other) const;
};

struct DenseAxisBounds {
  ScheduleAffineExpr lowerInclusive;
  ScheduleAffineExpr upperExclusive;
};

struct DenseShape {
  llvm::SmallVector<DenseAxisBounds, 4> axes;
};

/// A row-major basis change. Dynamic affine axes are carried identically and
/// act as barriers between independently factorable static blocks. Constant
/// radix decomposition inside a dynamic extent must be performed before
/// synthesis. The relation is oriented result-coordinates ->
/// source-coordinates.
struct BasisTransitionStep {
  DenseShape sourceShape;
  DenseShape resultShape;
  PresburgerRelation resultToSource;

  BasisTransitionStep(llvm::ArrayRef<int64_t> sourceExtents,
                      llvm::ArrayRef<int64_t> resultExtents,
                      const PresburgerRelation &resultToSource);
  BasisTransitionStep(const DenseShape &sourceShape,
                      const DenseShape &resultShape,
                      const PresburgerRelation &resultToSource);
};

struct CropStep {
  llvm::SmallVector<int64_t, 4> offsets;
};

/// Generalized window extraction.  Entry (i, j) is the contribution of local
/// output axis j to source/carrier axis i.  This covers ordinary slicing,
/// strided convolution windows, and dilation without assigning semantic roles
/// to axes.
struct WindowStep {
  llvm::SmallVector<llvm::SmallVector<int64_t, 4>, 4> outputToInput;
};

/// `resultToSource[i]` names the source axis used by result axis i.
struct TransposeStep {
  llvm::SmallVector<unsigned, 4> resultToSource;
};

/// Per-logical-axis origin over tile variables and symbols after output
/// normalization and before transpose/window extraction. Constant physical
/// input offsets normally remain in CropStep, but may be moved into these
/// origins when an existing temporal slice can absorb the complete offset
/// through the window matrix.
struct TemporalSliceStep {
  llvm::SmallVector<ScheduleAffineExpr, 4> origins;
};

struct DenseCarrier {
  DenseShape shape;
  /// One bit per carrier axis. A set bit means the dense axis interval may
  /// contain positions not reached by the exact logical access relation.
  llvm::SmallBitVector axesMayContainUnobservedElements;
};

/// Syntactic lineage is intentionally separate from contraction recognition.
/// A neighboring operation can map its supplied reduction axes through this
/// table without making the schedule synthesizer aware of matmul semantics.
struct AxisLineage {
  unsigned outputAxis;
  /// Axis in the local carrier produced by the preceding basis transition.
  /// When there is no basis transition this is also the physical input axis.
  unsigned carrierAxis;
  int64_t coefficient;
};

struct DomainDecomposition {
  llvm::SmallVector<AxisLineage, 8> axes;
};

enum class SchedulePrimitiveKind {
  NormalizeOutput,
  TemporalSlice,
  Transpose,
  Window,
  Crop,
  BasisTransition
};

/// One exact relation in the proof-carrying schedule. Relations are ordered in
/// access direction and must be composable. Their composition is the schedule's
/// reconstructed access relation.
struct SchedulePrimitive {
  SchedulePrimitiveKind kind;
  PresburgerRelation relation;

  SchedulePrimitive(SchedulePrimitiveKind kind,
                    const PresburgerRelation &relation)
      : kind(kind), relation(relation) {}
};

struct ScheduleCost {
  unsigned basisTransitions = 0;
  unsigned crops = 0;
  unsigned windows = 0;
  unsigned transposes = 0;
  unsigned temporalSlices = 0;

  unsigned getOperationCount() const;
};

struct ReductionAxisImpact {
  /// Contributions made by the neighboring operation's reduction axes.
  llvm::SmallVector<AxisLineage, 8> contributions;
  /// Local carrier axes with at least one reduction-axis contribution and no
  /// contribution from a non-reduction logical output axis. This is a
  /// structural, per-tile property. It does not imply dense or complete
  /// coverage of the carrier axis, nor disjointness between tile iterations.
  llvm::SmallVector<unsigned, 4> reductionOnlyCarrierAxes;
};

struct TransformationSchedule {
  unsigned numTileVariables;
  DenseShape localOutputShape;
  /// Shape on which temporal slicing, transpose/window extraction, and axis
  /// lineage operate. This differs from localOutputShape when an output-side
  /// row-major basis transition was selected.
  DenseShape decomposedOutputShape;
  DenseCarrier localInputCarrier;
  /// Optional reshape from the normalized logical output shape to the
  /// decomposed output shape. In access direction its relation is oriented
  /// localOutputShape -> decomposedOutputShape.
  std::optional<BasisTransitionStep> outputBasisTransition;
  /// Optional reshape from the local carrier basis to the physical input
  /// shape. In access direction its relation is oriented carrier -> input.
  std::optional<BasisTransitionStep> basisTransition;
  std::optional<CropStep> crop;
  std::optional<WindowStep> window;
  std::optional<TransposeStep> transpose;
  std::optional<TemporalSliceStep> temporalSlice;
  DomainDecomposition decomposition;
  llvm::SmallVector<SchedulePrimitive, 6> proofStages;
  PresburgerRelation normalizedAccess;
  PresburgerRelation reconstructedAccess;
  ScheduleCost cost;
  /// True only for the zero-operation lower bound or after CompleteBounded
  /// mode exhausts every candidate in the declared finite recognizer grammar
  /// without hitting a search or proof budget.
  bool provenOptimalWithinBudget = false;

  TransformationSchedule(unsigned numTileVariables,
                         const PresburgerRelation &normalizedAccess,
                         const PresburgerRelation &reconstructedAccess);
};

struct ScheduleSynthesisResult {
  ScheduleSynthesisStatus status;
  std::optional<TransformationSchedule> schedule;
  std::string diagnostic;
  unsigned spatialCandidatesExamined = 0;
  unsigned exactProofsAttempted = 0;

  explicit operator bool() const {
    return status == ScheduleSynthesisStatus::Success;
  }
};

/// Synthesize a local transformation for
///
///   (tile variables, input indices) -> (logical output indices).
///
/// On success, `normalizedAccess` and `reconstructedAccess` are oriented as
/// `(tile variables, logical output indices) -> input indices` and have been
/// proved equal with PresburgerRelation::isEqual().  The implementation never
/// returns a masked or conditional logical domain. Discovery uses semantic
/// projection and implication checks so equivalent constraint spellings,
/// including redundant-constraint removal by simplify(), do not determine the
/// accepted shape or schedule.
ScheduleSynthesisResult
synthesizeIndexRelationSchedule(const PresburgerRelation &access,
                                unsigned numTileVariables,
                                const ScheduleSynthesisOptions &options = {});

/// Re-run the exact soundness check on a returned schedule.
bool verifyIndexRelationSchedule(const TransformationSchedule &schedule);

/// Analyze reduction axes supplied by an adjacent operation.  This does not
/// recognize a contraction or attach semantic roles. The axes are expressed
/// on `decomposedOutputShape`, so a caller that selected an output basis can
/// supply the neighboring operation's already-decomposed reduction axes.
/// The result describes structural dependence within one tile. It does not
/// prove coverage, overlap, or the need to combine partial reductions across
/// tile iterations; those require a separate analysis over tile variables.
std::optional<ReductionAxisImpact>
analyzeReductionAxisImpact(const TransformationSchedule &schedule,
                           llvm::ArrayRef<unsigned> reductionOutputAxes);

} // namespace mlir::presburger

#endif // MLIR_ANALYSIS_PRESBURGER_INDEXRELATIONSCHEDULE_H
