# mechfaber-fem

MechFaber's finite element engine: stress, displacement, natural frequencies, buckling and heat of solid parts and of
parts joined together. Written in Rust, with a .NET client.

- Quadratic tetrahedra with their mid-edge nodes on the part's exact faces.
- A sparse Cholesky solve; past a job's memory budget, conjugate gradients, on the GPU where there is one.
- A stress check that refines the mesh round the highest places until each peak settles. A peak that keeps rising at a
  sharp corner is reported as singular, not as a figure to rely on.
- Parts bonded, glued or held together by screws, each with its own material; printed parts with layers and infill.
- One program with no geometry kernel inside: it reads a part's surface from a file its caller writes.

It is for parts at rest under given loads.

## Use

```sh
mechfaber-fem <job.json> <result.json>     # one job
mechfaber-fem serve [--threads N]          # a worker: a job per line on stdin, its answer per line on stdout
```

A job names its solids, the element size, the material, what holds the part and what loads it:

```json
{
  "contract": 1, "op": "fea",
  "surfaces": ["bar.surface.json"], "size_mm": 2.5,
  "material": {"e_mpa": 210000, "nu": 0.3, "density_g_cm3": 7.85, "yield_mpa": 250},
  "supports": [{"faces": [0]}],
  "loads": [{"faces": [1], "force_n": [0, 0, -100]}],
  "modes": 2
}
```

Units are mm, N and MPa. A job's `op` is `fea`, `thermal` (steady heat) or `rainflow` (fatigue cycles of a stress
history). A support may hold some directions only (`"fix": [true, false, false]`), a load may be a pressure
(`"pressure_mpa"`), and a region may be faces, a box or a point with a radius. A probe reports the stress and the
displacement at a point.

Every result says what the engine was given and what it did with it. A surface it had to repair is said to be repaired;
`"allow_repair": false` refuses it instead.

The surface file (`mechfaber-fea-surface`) holds a solid's triangles, the face each belongs to and that face's exact
shape: `engine/src/surface.rs` describes it, and `validation/geom.py` writes some. The worker's lines are described in
`engine/src/serve.rs`. From .NET, use [MechFaber.Fem](Bindings/DotNet/Fem/README.md).

## Build and test

Rust through `rustup` (`rust-toolchain.toml` picks the version); the .NET SDK for the client.

```sh
cargo build --release -p mechfaber-fem
cargo test --release -p mechfaber-fem
dotnet test Bindings/DotNet/Fem/MechFaber.Fem.slnx -c Release
```

[scripts/README.md](scripts/README.md) has the scripts that build for Windows, Mac and Linux and make the package.

## Validation

```sh
python -I validation/run.py
```

solves published and closed-form cases (NAFEMS LE1 and LE10, Peterson's stress concentrations for a hole and for
notches, Lamé's cylinder, a heated bar) at three element sizes each and writes
[validation/REPORT.md](validation/REPORT.md). It exits with 1 when a case misses its acceptance threshold.
`validation/ccx.py` solves the same discrete problem with CalculiX and compares the two.

Results are only as good as the loads, supports and materials a job gives. Check them before you rely on a part.

## Layout

| Folder | What it is |
|---|---|
| `engine/` | the engine: a library (`mechfaber_fem`) and the program on it |
| `crates/` | FieldCraft's mesher, solver and their model crates |
| `Bindings/DotNet/Fem/` | MechFaber.Fem, the .NET client, and its tests |
| `bench/` | FieldCraft's solver on the same job, for comparison |
| `validation/`, `scripts/` | the benchmarks; the build scripts |

A program with more to solve can be built on the library: give `mechfaber_fem::Engine` your own ops beside its own.

## Licence

mechfaber-fem is licensed under the [GNU Affero General Public License, version 3 only](LICENSE), or under a written
commercial agreement with Argentron Technologies Private Limited. See [NOTICE](NOTICE).

The mesher and solver crates in `crates/`, and `engine/src/join/`, come from
[FieldCraft](https://github.com/tangency-labs/fieldcraft), Copyright (c) 2026 FieldCraft contributors, and stay under
the MIT License or the Apache License, Version 2.0. [ATTRIBUTION.md](ATTRIBUTION.md) lists the files and the changes.
