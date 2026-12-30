# Attribution

mechfaber-fem's own code (`engine/` except `engine/src/join/`, `bench/`, `Bindings/`, `examples/`, `scripts/`, `validation/`) is
Argentron Technologies Private Limited's; see `NOTICE`. The rest is listed here.

## FieldCraft (MIT OR Apache-2.0)

Copyright (c) 2026 FieldCraft contributors, https://github.com/tangency-labs/fieldcraft, commit
`2c3064e7b6a939d297ad6cccddfad7d66cfa947a` (2026-12-15). Licence texts and notice: `crates/LICENSE-MIT`,
`crates/LICENSE-APACHE`, `crates/NOTICE`.

These crates are copied from `crates/` of that commit:

| Directory | Crate | Used for |
|---|---|---|
| `crates/model` | fieldcraft-model | the mesher's and solver's model |
| `crates/parallel` | fieldcraft-parallel | work on several cores |
| `crates/mesh` | fieldcraft-mesh | the tetrahedral mesher and the surface remesher |
| `crates/fem` | fieldcraft-fem | through the solver: large deflection |
| `crates/solver` | fieldcraft-solver | large deflection; the comparison solve |
| `crates/fcm` | fieldcraft-fcm | where the bodies of an assembly touch |

### Files changed from FieldCraft's

Each is marked `MODIFIED for MechFaber` where it was changed. The changes stay under FieldCraft's licence.

| File | Change |
|---|---|
| `Cargo.toml` (workspace) | written anew for this workspace; lint settings taken from FieldCraft's |
| `crates/fcm/Cargo.toml`, `crates/fcm/tests/` | the dev-dependency on fieldcraft-geometry is removed, and with it the tests that need it: `bracket.rs`, `corpus.rs`, `tray.rs` |
| `crates/fem/src/constitutive.rs`, `crates/fem/src/finite.rs` | elastic solid elements integrated at points of their own; the geometric part of their tangent can be taken out |
| `crates/mesh/src/cdt/complex.rs` | a vertex's star read by several threads at once |
| `crates/mesh/src/cdt/facets.rs`, `crates/mesh/src/cdt/mod.rs` | FieldCraft's integer hasher for lookup-only maps; facets that are there already are found on every core; the tetrahedralization can start from a coarser surface |
| `crates/mesh/src/quad/mod.rs` | `fill_loops`: a flat region filled from its boundary points |
| `crates/mesh/src/quality/bernstein.rs` | index lists and weights kept per factor list |
| `crates/mesh/src/surface/bvh.rs` | pairs collected first and decided on every core |
| `crates/mesh/src/tet/blocks.rs` | new: a large mesh worked on in blocks, each on its own core |
| `crates/mesh/src/tet/complex.rs`, `crates/mesh/src/tet/improve.rs` | what has not changed since the last pass is not tried again |
| `crates/mesh/src/tet/geometry.rs` | meshes started from a coarser surface; wall thickness measured on every core and kept |
| `crates/mesh/src/tet/mod.rs` | sizes wanted at given places; meshing in slices; stage times in the report |
| `crates/mesh/src/tet/ops.rs`, `crates/mesh/src/tet/refine.rs` | what several threads share is borrowed so |
| `crates/mesh/src/tet/quadratic.rs` | only elements with a curved edge are checked, on every core |
| `crates/mesh/src/tet/smooth.rs`, `crates/mesh/src/tet/tests.rs` | vertices smoothed class by class, on every core |
| `crates/model/src/lib.rs`, `crates/model/src/convert.rs` | an element's own integration points; a starting guess for a nonlinear step; a higher element limit |
| `crates/solver/Cargo.toml`, `crates/solver/src/ordering.rs` | faer's approximate minimum degree ordering as a candidate for large models |
| `crates/solver/src/nonlinear.rs`, `crates/solver/src/nonlinear/band_tests.rs`, `crates/solver/tests/nonlinear.rs` | small corrections taken by the last factored tangent; the starting guess; the elements' own points |

### Files adapted from FieldCraft

They stay under FieldCraft's licence.

| File | Adapted from (same commit) | Changes |
|---|---|---|
| `engine/src/join/mod.rs` | `crates/engine/src/cmd/tet_join.rs` | works on FEA surface files instead of FieldCraft's design bodies; errors as strings; the merging of the meshed bodies' nodes and the rebuilt boundary are new |
| `engine/src/join/stitch.rs` | `crates/geometry/src/stitch.rs` | works on a local surface struct; errors as strings; the report and test helpers left out |

## Methods from the literature

- Quadrature: P. Keast, *Moderate-degree tetrahedral quadrature formulas*, CMAME 55 (1986); D. A. Dunavant, *High
  degree efficient symmetrical Gaussian quadrature rules for the triangle*, IJNME 21 (1985).
- The point of a triangle nearest a point: C. Ericson, *Real-Time Collision Detection*, 2005, 5.1.5.
- Subspace iteration with Rayleigh-Ritz: K.-J. Bathe, *Finite Element Procedures*, 2014.
- Rainflow counting: ASTM E1049-85.

## Third-party crates

Resolved in `Cargo.lock`, each under its own licence: faer (MIT), mimalloc (MIT), rayon (MIT OR Apache-2.0), serde_json
(MIT OR Apache-2.0), wgpu (MIT OR Apache-2.0), pollster (MIT OR Apache-2.0), bytemuck (Zlib OR Apache-2.0 OR MIT), and
what they and FieldCraft's crates depend on.

No geometry kernel and no gmsh code is in this repository or linked by it.
