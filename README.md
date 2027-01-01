<p align="center">
  <img src="docs/hero.png" width="100%" alt="mechfaber-fem, part of MechFaber Community: find the weak spot first. Beside the title, a steel C-clamp solved by the engine, its von Mises stress drawn on the mesh, highest inside the bend.">
</p>

<p align="center">
  <a href="https://github.com/Argentron-Technologies/mechfaber-fem/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Argentron-Technologies/mechfaber-fem/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="Licence: AGPL-3.0" src="https://img.shields.io/badge/licence-AGPL--3.0-c24a0b?style=flat-square"></a>
  <img alt="Engine in Rust" src="https://img.shields.io/badge/engine-Rust-1a1c1f?style=flat-square">
  <img alt=".NET 11 client" src="https://img.shields.io/badge/client-.NET_11-1a1c1f?style=flat-square">
  <img alt="Windows, Linux and macOS" src="https://img.shields.io/badge/runs_on-Windows_%7C_Linux_%7C_macOS-1a1c1f?style=flat-square">
</p>

<p align="center">
  <a href="#solve-a-part">Solve a part</a> ·
  <a href="#what-it-does">What it does</a> ·
  <a href="#checked-against-known-answers">Validation</a> ·
  <a href="#how-it-fits-together">Architecture</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#licence">Licence</a>
</p>

**mechfaber-fem tells you how a solid part carries its load:** the stress, how far it bends, the frequencies it rings at,
when it buckles and how it heats up. It refines its own mesh where the stress is highest, and says so when a figure has
not settled.

It is part of the **MechFaber Community** project, the open-source side of [MechFaber](https://mechfaber.com), and the
engine behind its static stress analysis.

## Solve a part

The clamp in the picture is steel, 14 mm thick. Its lower arm is held, and 2 kN pulls the upper one open. This is the whole
job:

```json
{
  "contract": 1, "op": "fea",
  "surfaces": ["clamp.surface.json"], "size_mm": 4,
  "material": {"e_mpa": 210000, "nu": 0.3, "density_g_cm3": 7.85, "yield_mpa": 355},
  "supports": [{"name": "lower arm", "faces": [1]}],
  "loads": [{"name": "upper arm", "faces": [5], "force_n": [0, 2000, 0]}],
  "probes": [{"name": "inside", "at": [-25, 0, 7]}]
}
```

[`examples/clamp.py`](examples/clamp.py) writes the part and the job, solves it and holds the answer against theory:

```sh
cargo build --release -p mechfaber-fem
python examples/clamp.py --out clamp
```

```text
stress inside the bend: 154.9 MPa, curved-beam theory 151.4 MPa (+2.3%)
the arm's end moves 0.430 mm; 11485 elements
```

The same job from .NET, run in the folder the example wrote. The engine is in the package, for Windows x64, Linux x64 and
macOS on Apple silicon:

```sh
dotnet add package MechFaber.Fem
```

```csharp
using MechFaber.Fem;

await using var worker = new FemWorker(new FemWorkerOptions { MemoryCapMb = 8000 });

FemReply reply = await worker.SendAsync(File.ReadAllText("clamp.json"));
if (!reply.Ok) throw new Exception(reply.Error);

Console.WriteLine($"peak {reply.Result.GetProperty("max_von_mises_mpa").GetDouble():F1} MPa");
Console.WriteLine($"stress check: {reply.Result.GetProperty("stress_check").GetProperty("status").GetString()}");
```

```text
peak 153.8 MPa
stress check: CONVERGED
```

Units are mm, N and MPa.

## Why build on it

- **It questions its own answer.** The stress check refines the mesh round the highest spots until each peak settles. A
  peak that keeps rising at a sharp corner is reported as `SINGULAR`, and one still moving as `UNSETTLED`.
- **It tells you what it solved.** Each result says what was held, what was loaded, how the mesh compares with the
  part's volume, and whether the surface had to be repaired. Set `"allow_repair": false` to refuse a repair.
- **A bad solve stays contained.** The .NET client runs the engine in a process of its own, with a memory cap and a time
  limit. If a solve crashes or hangs, your program gets an exception and the next job gets a new worker.
- **No geometry kernel to install.** The engine reads a part's surface from a file, so any CAD system that can write its
  triangles and the shape of its faces can use it.

## What it does

| | |
|---|---|
| **Stress and stiffness** | Linear static solves on 10-node tetrahedra that follow the part's exact faces, with a warning when the part bends too far for a linear answer |
| **Vibration and buckling** | Natural frequencies, and the load factor at which the part buckles |
| **Heat** | Steady conduction with convection, and the stress an even change of temperature causes |
| **Fatigue cycles** | Rainflow counting of a stress history, after ASTM E1049 |
| **Assemblies** | Parts bonded, screwed together or left free, each with its own material |
| **Printed parts** | Weaker bonding between layers, and infill inside solid walls |
| **Big jobs** | A direct sparse solve; past the job's memory budget, an iterative one, on the GPU if the job asks for it |

It is for parts at rest under loads you know. It does not simulate motion, impact, metal that yields, or contact that
opens and slides.

## Checked against known answers

Eleven published and closed-form values, each solved at three mesh sizes. These are the finest meshes, on version 0.28.0:

| Case | Source | Target | Error |
|---|---|---|---|
| Elliptic membrane, stress at D | NAFEMS LE1 | 92.7 MPa | −0.99% |
| Thick plate, stress at D | NAFEMS LE10 | −5.38 MPa | −0.42% |
| Plate with a hole, peak stress | Peterson, chart 4.1 | 313.3 MPa | +0.33% |
| Notched bar, peak stress | Peterson, chart 2.3 | 301.8 MPa | +0.27% |
| Thick cylinder under pressure, five values | Lamé | | 0.17% at most |
| Heated bar, free and held | Thermal expansion | 0.06 mm, −126 MPa | below 0.01% |

We also gave CalculiX 2.17 the exact meshes, supports and loads of the two NAFEMS cases, the hole and the notch, twelve
meshes in all. The two solvers agree within 0.03% on every displacement, and on the peak stress read at the same points.
That checks the solver, not the mesh; the table above checks both. [`validation/ccx.py`](validation/ccx.py) repeats it.

[The full report](validation/REPORT.md) has every mesh size. Run it yourself in about a minute; it exits with an error if a
case misses its limit:

```sh
python -I validation/run.py
```

A result is only as good as its loads, supports and material data. Check them, and test the real part, before anyone's
safety depends on it.

## How it fits together

```mermaid
flowchart LR
    app["Your program"] --> client["MechFaber.Fem<br/>the .NET client"]
    client -- "jobs as JSON lines" --> engine["mechfaber-fem<br/>its own process"]
    cli["Command line"] --> engine
    engine --> mesh["Mesher<br/>FieldCraft"]
    engine --> solve["Sparse solver<br/>faer"]
```

| Folder | What it is |
|---|---|
| [`engine`](engine) | The engine: a Rust library, `mechfaber_fem`, and the program on it |
| [`Bindings/DotNet/Fem`](Bindings/DotNet/Fem) | `MechFaber.Fem`, the .NET client. [Its guide](Bindings/DotNet/Fem/README.md) covers errors, limits and cancelling |
| [`crates`](crates) | FieldCraft's mesher and solver, with our changes |
| [`examples`](examples), [`validation`](validation) | The clamp above; the checks above |
| [`bench`](bench), [`scripts`](scripts) | A comparison with FieldCraft's own solver; the build scripts |

The program solves one job, or stays running and takes one job per line:

```sh
mechfaber-fem job.json result.json
mechfaber-fem serve
```

The surface file is described in [`engine/src/surface.rs`](engine/src/surface.rs), and
[`validation/geom.py`](validation/geom.py) writes simple ones. The worker's lines are described in
[`engine/src/serve.rs`](engine/src/serve.rs). To add your own kinds of job, build a program on the library and give
`mechfaber_fem::Engine` your ops beside its own.

## Build from source

You need Rust through `rustup`, and the .NET 11 SDK for the client.

```sh
cargo build --release -p mechfaber-fem
cargo test --release -p mechfaber-fem
dotnet test Bindings/DotNet/Fem/MechFaber.Fem.slnx -c Release
```

Builds go into the `artifacts` folder. To delete them: `git clean -xdf artifacts`.

[scripts/README.md](scripts/README.md) shows how to build for Windows, Mac and Linux and make the package.

## Support the project

MechFaber Community is built and maintained by Argentron Technologies. If it is useful to you or your company,
[sponsor it on GitHub](https://github.com/sponsors/Argentron-Technologies).

## Licence

Copyright (c) 2026-27 Argentron Technologies Private Limited, to the extent copyright applies.

**mechfaber-fem is under the [GNU Affero General Public License, version 3 only](LICENSE).** To use it on other terms, ask
Argentron Technologies for a [commercial licence](https://mechfaber.com/contact). Work by others keeps its own licence:

| What | Where | Licence |
|---|---|---|
| Argentron's code | `engine`, `Bindings`, `bench`, `examples`, `scripts`, `validation` | AGPL-3.0-only, or a commercial licence |
| [FieldCraft](https://github.com/tangency-labs/fieldcraft), copyright its contributors, with our changes | `crates`, `engine/src/join` | MIT or Apache-2.0 |
| faer and the other Rust libraries | not in this repository; the build fetches them | their own, listed in the package |

[NOTICE](NOTICE) has the copyright notices, and [ATTRIBUTION.md](ATTRIBUTION.md) lists FieldCraft's files and what we
changed in them.

The MechFaber name and logo are the property of Argentron Technologies Private Limited. The licences above cover the code,
not the name or the logo.
