![MechFaber](https://raw.githubusercontent.com/Argentron-Technologies/MechFaber.CadKernel/main/docs/icon-96.png)

# MechFaber.Fem

.NET client for `mechfaber-fem`, MechFaber's finite element engine. It runs the engine in a process of its own, so a
crash, a hang or an out-of-memory in a solve never reaches your program. The package carries the engine for win-x64,
osx-arm64 and linux-x64 (glibc 2.35 or later).

```csharp
await using var worker = new FemWorker(new FemWorkerOptions { MemoryCapMb = 8000 });

FemReply reply = await worker.SendAsync(job);      // a JsonObject or JSON text: op fea, thermal or rainflow
if (!reply.Ok) Console.WriteLine(reply.Error);
double mm = reply.Result.GetProperty("max_displacement_mm").GetDouble();
```

`SolveAsync` does the same with your own records for the job and the result, and throws when the engine refuses.

The worker starts on the first call and is kept. Jobs run one at a time, in the order they are sent.

| What happened | What the caller sees |
|---|---|
| The engine refused the job (`ok: false`) | `SendAsync` returns the reply; `SolveAsync` throws `FemJobException`. The worker stays. |
| The worker crashed, or was killed from outside | `FemWorkerException` for the job it was solving. Jobs waiting behind it are sent to a new worker. |
| Its working set passed `MemoryCapMb` | The worker is stopped; `FemWorkerException` for the job it was solving. |
| A job passed `JobTimeout` | The worker is stopped; `FemWorkerException` for that job. |
| The caller's token was cancelled | The worker is stopped at once; `OperationCanceledException`. |
| The program is not installed | `FemWorkerException`. The next call looks again. |

After any of these the next call finds a worker running (`Restarts` counts them). Nothing is kept between jobs.
`PingAsync` is answered at once whatever the worker is solving, with the stage the job is in; no answer means it hangs,
and `Stop()` ends it.

A solve runs on the machine's threads, at most 8, unless `Threads` says otherwise: more is usually slower.

## Build and test (from this folder)

```sh
cargo build --release -p mechfaber-fem     # in the repository's root folder: the tests run this program
dotnet test MechFaber.Fem.slnx -c Release
```

`scripts/build-all.ps1` in the repository's root folder builds the engine for all three systems and makes the package.

## Licence

AGPL-3.0-only, or a written commercial agreement with Argentron Technologies Private Limited. The engine contains
FieldCraft's mesher and solver (MIT OR Apache-2.0). The package's `licenses` folder has the texts and notices.
