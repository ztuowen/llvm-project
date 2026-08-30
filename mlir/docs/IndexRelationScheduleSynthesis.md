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

The implementation recognizes three canonical forms:

1. a directly affine crop/window/permutation/temporal slice;
2. one exact static row-major reshape; or
3. a static row-major source flatten outside the tile, followed by an affine
   window and temporal slice.

Proof stages are oriented in access direction:

```text
NormalizeOutput
  -> TemporalSlice
  -> optional Transpose
  -> Window
  -> Crop
  -> optional BasisTransition
```

Identity relations may remain in `proofStages` so the proof is explicit, while
identity operation descriptors are omitted. A generalized window carries an
arbitrary constant axis matrix and absorbs a redundant permutation. A
`TransposeStep` is emitted for a pure permutation.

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
affine expression.

## Presburger normalization

The implementation uses these Presburger primitives as semantic machinery:

1. `computeReprWithOnlyDivLocals` turns existential locals into explicit
   floor-division witnesses. A normalization that becomes piecewise is
   rejected.
2. Equality rows are divided by their row GCD and converted to row Hermite
   normal form by computing column HNF on the transposed matrix. Access
   extraction is therefore independent of equality order, sign, scaling, and
   unimodular row combinations.
3. Inequalities are integer-GCD tightened before explicit physical-bound
   recognition, so harmless constraint scaling does not change a candidate.
4. Smith normal form solves the integer system used to move tile/symbol
   origins through a window matrix. Divisibility and zero-row checks are the
   exact integer-lattice feasibility test.
5. Symbolic integer lexicographic optimization derives semantic per-axis
   minima and maxima. Identical affine optima split into several implementation
   pieces are coalesced semantically.
6. `PresburgerRelation::compose` constructs the relation represented by the
   returned primitive stages.
7. `PresburgerRelation::isEqual` is the final soundness boundary.

All descriptor coefficients are checked before narrowing to `int64_t`, and
schedule arithmetic uses checked addition and multiplication.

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

Source feasibility may not silently shrink the caller-declared logical box.
The implementation also forms the logical domain from constraints that do not
mention physical inputs. If it differs from the actual projected domain,
synthesis reports unsupported implicit padding.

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

Output normalization introduces zero-based `q`:

```text
q = output - lower(tile, symbols)
```

Constant parts of `lower` and `origin` are folded into `CropStep`. For each
tile/symbol coefficient vector `b` in the remaining physical origin, temporal
factorization solves:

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

## Static reshape forms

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

Dynamic row-major basis transitions are not synthesized. A caller may expose
already-decomposed constant-radix dimensions in the relation; otherwise the
dynamic axis stays atomic or synthesis returns `UnsupportedDynamicRadix`.

## Dense carrier shape and holes

For carrier axis `i`, the zero-based storage extent is:

```text
1 + sum_j M[i,j] * (localExtent[j] - 1)
```

This dense box covers the footprint. The composed relation still selects only
observed elements. If coefficient strides leave unreachable interior
positions, `mayContainUnobservedElements` is set; later lowering must not expose
them as logical or reduction elements.

`DomainDecomposition` records each logical output axis's constant contribution
to each carrier axis. It contains structural lineage only—no batch, channel,
M, N, K, or contraction roles.

## Neighboring reductions

Contraction recognition is separate. A neighboring operation supplies
reduction axes on the decomposed output domain to
`analyzeReductionAxisImpact`.

Without a basis transition, the helper reports contributions and carrier axes
whose contributors are all reduced. Across a pure row-major reshape it accepts
only a reduction suffix aligned to source-axis boundaries. For a window before
a reshape, all contributors must be reduced before physical source axes are
fully reduced. Ambiguous cases return `std::nullopt`.

## Cost and search guarantees

Identity descriptors are omitted and canonical forms are tried in a fixed
low-operation-count order. Temporal integer solutions prefer one nonzero
logical coordinate. Generalized windows absorb nonessential transposes.

This is target-independent canonicalization, not a proof of globally minimal
runtime cost. `provenOptimalWithinBudget` is currently always `false`. A target
selector may fold crops into window descriptors or absorb permutations into
loads and consumers, but every rewrite must preserve or re-prove the relation.

Budgets count deterministic candidate and exact-proof attempts. Heuristic
failure returns `NoCandidateFound`; complete-bounded mode exhausts the three
declared recognizers and returns `NotRepresentableWithinGrammar`. Neither mode
claims optimality over arbitrary intermediate reshapes.

## Synthesis outline

```text
validate one input disjunct, ranks, and coefficient range
normalize existential locals to division locals; reject a piecewise result
reorient (tile,input)->output into (tile,output)->input

for direct affine, static reshape, and flattened-source affine forms:
  consume a candidate budget unit
  derive or recognize exact dense bounds
  canonicalize equality rows with GCD normalization and HNF
  extract the constant access/window matrix
  solve dynamic temporal origins with sparse search and SNF
  construct exact primitive relations
  compose primitive relations in access order
  consume a proof budget unit
  require composed.isEqual(normalized access)
  derive local output shape, dense carrier shape, holes, and lineage
  omit identity operation descriptors and compute abstract operation count
  return the proof-carrying schedule

return the precise validation, budget, padding, dynamic-radix, or grammar status
```

## Soundness obligations

A successful schedule satisfies:

1. **Primitive composition:** composing `proofStages` yields
   `reconstructedAccess`.
2. **Access equivalence:** `reconstructedAccess` equals the normalized input
   access.
3. **Exact logical shape:** the projected logical domain equals its synthesized
   non-piecewise Cartesian box.
4. **No implicit padding:** physical feasibility did not clip a larger declared
   logical domain.
5. **Integer temporal factorization:** every dynamic origin belongs to the
   integer image of the window matrix.
6. **Carrier isolation:** carrier holes remain outside the exact logical access
   relation.
7. **Honest metadata:** reduction lineage is structural, and no optimality or
   contraction semantics are inferred.

`verifyIndexRelationSchedule` recomposes `proofStages` and checks both required
equalities. It does not trust cached `reconstructedAccess` alone.

## Intentional rejection cases

The routine aborts cleanly for piecewise relations, non-box logical domains,
non-affine extrema, missing physical bounds, implicit padding, broadcasts,
negative/reversing window coefficients, nonintegral temporal factorization,
dynamic inferred reshapes, unsupported coefficient magnitudes, and maps outside
the three canonical forms. Dense carrier holes are the one supported
overapproximation, and they never weaken exact logical relation equality.
