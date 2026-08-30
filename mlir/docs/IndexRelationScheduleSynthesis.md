# Index-Relation Schedule Synthesis

## Scope

`synthesizeIndexRelationSchedule` recognizes a deliberately bounded,
dialect-independent schedule from a Presburger value-provenance relation:

```text
A : (tile variables, physical input indices) -> logical output indices
```

It reorients the relation into access direction:

```text
F : (tile variables, logical output indices) -> physical input indices
```

On success it returns local shapes, abstract transformation descriptors, and a
sequence of Presburger proof relations whose composition is exactly `F`. On an
arbitrary relation outside the supported grammar it returns a diagnostic
status; it never returns a masked or conditional approximation.

## Supported grammar

The v1 grammar is a row-major basis sandwich around one affine center:

```text
normalize logical output
  -> optional static output reshape
  -> temporal slice
  -> optional transpose or generalized window
  -> crop
  -> optional constant-radix source reshape
```

The direct-affine, pure-static-reshape, and source-flattened affine forms have
specialized recognizers because they avoid composed-relation search. The
general recognizer enumerates ordered static factorizations on both sides of
the affine center. This admits, for example, a flat logical output reshaped to
two axes, transposed, and then viewed in the physical input basis.

Arbitrary consecutive row-major reshapes on one side of the affine center
collapse to a single equal-volume basis transition. Unit axes are omitted from
enumeration because they are semantically inert and cannot improve the v1 cost
order. Thus one optional transition per side covers arbitrary intermediate
reshape chains in this grammar; it does not cover a second non-affine operation
separated from the center by another reshape.

Proof stages are oriented in access direction:

```text
NormalizeOutput
  -> optional output BasisTransition
  -> TemporalSlice
  -> optional Transpose
  -> Window
  -> Crop
  -> optional source BasisTransition
```

Identity relations may remain in `proofStages` so the proof is explicit, while
identity operation descriptors are omitted. A generalized window carries an
arbitrary constant axis matrix and absorbs a redundant permutation. A
`TransposeStep` is emitted for a pure permutation. Composed candidates may
contain an additional identity `NormalizeOutput` proof stage at the affine
center boundary; this is proof structure, not a materialized operation.

## Relation-only inputs

The core API takes only the relation, the number of leading tile variables,
and deterministic search limits. Axis roles, contraction semantics, target
layout costs, and neighboring operations do not affect local relation
factorization and are not inputs.

Dynamic extents are atomic. If the program has proved a constant-radix
decomposition, it must already be represented by dimensions and constraints
in the supplied relation. There is no separate radix-witness API. Products of
a symbolic radix and an index remain non-Presburger and are not inferred.

The relation must have one disjunct. Loop-variable- or symbol-driven bounds may
be dynamic and ragged, but each synthesized extent must be one non-piecewise
affine expression. A direct affine schedule may retain tile-variable-dependent
extents. A basis transition is hoisted outside the tile loop, so it may carry
symbol-dependent dynamic axes but cannot depend on tile variables.

## Presburger normalization

The implementation uses these Presburger primitives as semantic machinery:

1. `computeReprWithOnlyDivLocals` turns existential locals into explicit
   floor-division witnesses. A normalization that becomes piecewise is
   rejected.
2. Equality rows are divided by their row GCD and converted to row Hermite
   normal form by computing column HNF on the transposed matrix. Access
   extraction is therefore independent of equality order, sign, scaling, and
   unimodular row combinations.
3. Inequalities are integer-GCD tightened before cheap syntactic candidate
   discovery. A row-derived bound is only a proposal: endpoint attainment is
   proved over the exact projected context, and loose proposals fall through
   to semantic optimization.
4. Smith normal form solves the integer system used to move tile/symbol
   origins through a window matrix. Divisibility and zero-row checks are the
   exact integer-lattice feasibility test.
5. Symbolic integer lexicographic optimization derives semantic per-axis
   minima and maxima for both logical and physical coordinates. Identical
   affine optima split into several implementation pieces are coalesced
   semantically.
6. Static composed centers may interpolate an affine candidate from the origin
   and unit points, or enumerate extent-compatible permutations. These are
   discovery mechanisms only; they cannot accept a schedule without the final
   exact relation proof.
7. `PresburgerRelation::compose` constructs the relation represented by the
   returned primitive stages.
8. `PresburgerRelation::isEqual` is the final soundness boundary.

Constraint rows are never an acceptance boundary. Equality extraction is
canonicalized as an integer lattice; bound rows are semantically certified;
and optimizer pieces are compared by proving their affine expressions equal
on each piece domain. Consequently, adding or removing redundant constraints,
rescaling rows, reordering rows, or calling `PresburgerRelation::simplify()`
does not change the discovered shapes or accepted schedule for the supported
grammar. Differential tests cover direct affine, loose implied bounds,
transpose, holed carriers, and full basis-sandwich cases.

Internal relation, volume, stride, and factorization arithmetic uses
`DynamicAPInt`. Individual tensor extents and emitted operation attributes
remain `int64_t` where required by MLIR APIs, but an intermediate row-major
volume or proof coefficient exceeding `int64_t` is not itself a rejection
condition. Conversion occurs only when a value must be materialized in a
schedule descriptor; checked `int64_t` arithmetic remains at that boundary.

## Exact-dense logical domains

Let `D` be the projection of `F` onto `(tile, logical output, symbols)`. For
each logical output axis `j`, synthesis obtains:

```text
lower_j(tile, symbols)
upper_j(tile, symbols)
```

using integer symbolic lexmin and lexmax. Both must be one affine expression
over the same context domain. Synthesis constructs:

```text
context(tile, symbols)
  and lower_j <= output_j < upper_j for every j
```

and requires this Cartesian product to equal `D`. Triangles, coupled bounds,
sparse lattices, and genuinely piecewise shapes are rejected even when their
coordinate-wise bounding box is rectangular.

When individual bound constraints already propose all extrema, the
synthesizer proves that every proposed endpoint is attained for every context
point and avoids potentially expensive optimization over very large static
extents. The proposal still does not establish density: either the constructed
box participates in the final exact schedule equality, or a separate exact
box-equality proof is required before accepting a basis-sandwich candidate.

The projected domain is the only logical domain represented by this API.
Whether a redundant constraint originally came from a caller-declared loop box
or from source feasibility is not invariant under Presburger simplification.
Detecting implicit padding therefore requires a separate declared-domain input
and is deliberately not inferred from this relation-only interface.

The zero-based local output extent is:

```text
extent_j = upper_j - lower_j
```

This supports static, symbol-dependent, and tile-dependent ragged local shapes
without a program-level axis-role model.

## Affine factorization

After HNF canonicalization, the direct form extracts:

```text
input = origin(tile, symbols) + M * output
```

`M` is a constant nonnegative integer matrix. Every logical output axis must
contribute to exactly one carrier/input axis in the current grammar; broadcasts
and cross-input duplication are rejected.

Physical coordinate bounds are obtained as semantic extrema after projecting
away both logical outputs and tile variables while retaining symbols as
context. This gives the global physical shape required by reshapes hoisted
outside the tile loop; temporal tile dependence remains in `TemporalSlice`.
The bounds need not occur as individual inequality rows. The physical
projection may contain holes or coupled coordinates; these bounds are its
coordinate-wise dense carrier box, while final relation equality preserves the
exact points. Explicit physical bound rows receive the same
endpoint-attainment proof and are ignored in favor of symbolic optimization
when they are loose.

Because this is a relation-only interface, a tile-dependent restriction on
accessed physical indices is not treated as provenance for a tile-dependent
allocation shape. The physical carrier is the symbol-parametric union over
tiles and may contain unobserved points. Thus a source-side basis transition
may be hoisted when that global carrier shape is tile-independent even though
each tile touches a ragged subset. A logical basis transition is still rejected
when its exact logical shape depends on tile variables.

Output normalization introduces zero-based `q`:

```text
q = output - lower(tile, symbols)
```

Constant parts of `lower` and `origin` are initially folded into `CropStep`.
When a temporal slice already exists and the complete crop vector belongs to
the integer image of `M`, that vector is instead absorbed into the existing
slice to eliminate the crop operation. A standalone crop is never replaced by
a new temporal slice. For each tile/symbol coefficient vector `b` in the
remaining physical origin, temporal factorization solves:

```text
M * delta = b
```

over the integers. A sparse single-axis solution is preferred. Otherwise Smith
normal form `U M V = D` supplies a particular solution:

```text
U*b must be divisible by every nonzero diagonal entry of D
U*b must be zero in every zero row
delta = V * (D^-1 * U*b), with free coordinates set to zero
```

Failure of these conditions rejects the candidate; rational rounding is never
accepted. The resulting stages are:

```text
global = q + dynamic(lower) + delta(tile, symbols)
carrier = M * global
input = carrier + constant crop
```

## Constant-radix reshape forms

An exact row-major reshape is legal when source and result bounds are static,
their volumes are equal, and their zero-based linearized addresses are equal.
The candidate contains both source and result bounds.

For convolution-style maps whose multidimensional physical coordinates need
quotient/remainder expressions, the third form first builds a tile-independent
row-major basis relation:

```text
flat = linearize(physical input - physical lower bounds)
```

The logical window and temporal slice target `flat`; the basis relation maps
`flat` back to physical coordinates. These primitive relations are composed
and checked like the direct form.

Dynamic affine axes are atomic barriers. The bounded basis search may carry
them identically while independently refactoring contiguous static blocks, for
example `[N, 6] <-> [N, 2, 3]`. With multiple dynamic axes, `[M, 6, N, 7]` has
two independent static blocks; factorization never crosses `M` or `N`.
Here `M` and `N` are symbols invariant across tile iterations. If an atomic
axis extent depends on a tile variable, the entire basis transition would be
tile-dependent and is therefore rejected rather than hoisted.

Constant radices embedded inside a dynamic extent must be exposed by a
preprocessing pass. An extent written as `6*N` is not split by this
synthesizer; preprocessing must represent it as the separate axes `[N, 6]`.
The same rule applies independently to inputs such as `[6*M, 7*N]`.

For a static volume, complete-bounded search includes the original shape, the
flat shape, and every ordered factorization up to `maxRank` whose enumerated
radices do not exceed `maxParameterMagnitude`. Original and flat shapes remain
eligible even if their extent exceeds that radix bound. Enumeration and exact
proof attempts are capped; reaching either cap prevents an optimality claim.

## Dense carrier shape and holes

For carrier axis `i`, the zero-based storage extent is:

```text
1 + sum_j M[i,j] * (localExtent[j] - 1)
```

This dense box covers the footprint. The composed relation still selects only
observed elements. If coefficient strides leave unreachable interior
positions, the corresponding bit in
`axesMayContainUnobservedElements` is set. The bit vector is aligned with
carrier axes, allowing reduction analysis to remain precise for other dense
axes. A set bit is conservative for symbolic extents. Later lowering must not
expose potentially unreachable positions as logical or reduction elements.
Singleton logical axes contribute no footprint width and therefore cannot
create a carrier hole regardless of their matrix coefficient.

`DomainDecomposition` records each logical output axis's constant contribution
to each carrier axis. It contains structural lineage only—no batch, channel,
M, N, K, or contraction roles.

## Neighboring reductions

Contraction recognition is separate. `localOutputShape` describes the original
logical box, while `decomposedOutputShape` describes the optional output basis
used by the affine center. A neighboring operation supplies reduction axes on
that decomposed output domain to `analyzeReductionAxisImpact`.

Without a source basis transition, the helper reports contributions and
carrier axes whose logical contributors are all reduced. The same result is
reported in carrier coordinates when a source basis transition exists; the
helper does not reinterpret a partial reduction as complete coverage of an
axis in the physical source basis.

This is a structural, per-tile result. Strided or holed accesses still report
their reduction contributions. A carrier axis shared by a reduction axis and a
non-reduction axis appears in `contributions` but not in
`reductionOnlyCarrierAxes`. Whether consecutive tile iterations cover disjoint
or overlapping source elements, and whether their partial reductions must be
combined, is a separate Presburger analysis over the tile variables.

## Cost and search guarantees

Identity descriptors are omitted. Temporal integer solutions prefer one
nonzero logical coordinate. Generalized windows absorb nonessential
transposes. Candidates are compared lexicographically by:

```text
materialized operation count,
transpose count,
basis-transition count,
window count,
temporal-slice count,
crop count,
proof-stage count
```

This is a target-independent abstract cost, not a claim about target runtime.
In `CompleteBounded` mode, `provenOptimalWithinBudget` is true only after every
candidate in the declared finite radix/rank grammar was examined and all proof
budgets remained available. A zero-operation result is immediately optimal.
Heuristic mode returns the first canonical success and does not claim
optimality. A target selector may fold crops into windows or absorb
permutations into loads and consumers, but every rewrite must preserve or
re-prove the relation.

For static centers without tile or symbol context, origin/unit interpolation
followed by exact equality makes affine classification complete within the
coefficient grammar. For a context-dependent composed center, failure of the
syntactic equality/SNF extractor is conservatively marked inconclusive. Such a
search may still return a sound best candidate, but it does not set
`provenOptimalWithinBudget`; without any candidate it returns `NoCandidateFound`
rather than claiming `NotRepresentableWithinGrammar`.

The spatial budget counts top-level recognizer hypotheses, output/source basis
pairs, and individual permutation fallback hypotheses. A basis pair consumes
its unit before its center relation is built, composed, or simplified.
Factorization generation is also memory-capped from the spatial-candidate
budget. The proof budget separately counts exact-equivalence attempts. If a
sound schedule was found before a budget was exhausted, it may be returned
with `provenOptimalWithinBudget == false` and a truncation diagnostic. Without
a sound schedule, budget exhaustion has its dedicated status. Heuristic
failure returns `NoCandidateFound`; exhaustive complete-bounded failure returns
`NotRepresentableWithinGrammar`.

## Synthesis outline

```text
validate one input disjunct, ranks, and coefficient range
normalize existential locals to division locals; reject a piecewise result
reorient (tile,input)->output into (tile,output)->input

try the direct affine and canonical static fast paths

enumerate bounded ordered output and source radix factorizations:
  consume a candidate budget unit
  build exact row-major basis relations around the affine center
  simplify the composed center and derive exact dense bounds
  canonicalize equality rows with GCD normalization and HNF
  extract the constant access/window matrix; use semantic affine recovery,
    exact-checked static interpolation, or permutation enumeration when
    composition hides coordinate equalities
  solve dynamic temporal origins with sparse search and SNF
  construct exact primitive relations
  compose primitive relations in access order
  consume a proof budget unit
  require composed.isEqual(normalized access)
  derive logical/decomposed output shapes, dense carrier shape, holes, lineage
  omit identity operation descriptors and compute abstract operation count
  retain the best candidate under the v1 lexicographic cost

return the best proof-carrying schedule and whether bounded optimality was
proved, or the precise validation, budget, dynamic-radix, or grammar status
```

## Soundness obligations

A successful schedule satisfies:

1. **Primitive composition:** composing `proofStages` yields
   `reconstructedAccess`.
2. **Access equivalence:** `reconstructedAccess` equals the normalized input
   access.
3. **Exact logical shape:** the projected logical domain equals its synthesized
   non-piecewise Cartesian box.
4. **Integer temporal factorization:** every dynamic origin belongs to the
   integer image of the window matrix.
5. **Carrier isolation:** carrier holes remain outside the exact logical access
   relation.
6. **Honest metadata:** reduction lineage is structural, contraction semantics
   are never inferred, and optimality is claimed only within the finite
   recognizer grammar and available budgets.

`verifyIndexRelationSchedule` recomposes `proofStages` and checks both required
equalities. It does not trust cached `reconstructedAccess` alone. Malformed
rank metadata or incompatible consecutive relation spaces are rejected before
calling Presburger composition or equality operations.

## Intentional rejection cases

The routine aborts cleanly for piecewise relations, non-box logical domains,
non-affine extrema, broadcasts, negative/reversing window coefficients,
nonintegral temporal factorization, dynamic inferred reshapes, tile-dependent
basis transitions, unsupported coefficient magnitudes, and maps outside the
bounded basis-sandwich grammar. Dense carrier holes are the one supported
overapproximation, and they never weaken exact logical relation equality.
