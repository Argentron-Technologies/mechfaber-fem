# Building mechfaber-fem

| Script | Run it on | What it does |
|---|---|---|
| `build.ps1` | Windows | builds and tests mechfaber-fem for Windows |
| `build.sh` | a Mac (Apple silicon) or Linux (x64) | builds and tests mechfaber-fem for that system |
| `build-all.ps1` | Windows | does all three, then makes the one MechFaber.Fem package |

Run them from the repository's root. Each builds the engine (`mechfaber-fem`)
and puts it in `dist/native/<platform>/`, which is not in git.

## One platform

```powershell
pwsh scripts/build.ps1              # Windows; -NoTest leaves the tests out
```

```sh
bash scripts/build.sh               # Mac or Linux; --no-test leaves the tests out, --out <folder> puts the result elsewhere
```

## A release: all three and the package

```powershell
pwsh scripts/build-all.ps1 -Suffix local.2 -Feed C:\packages
```

| Option | Default | |
|---|---|---|
| `-Suffix` | `local.1` | the end of the package's version: `0.27.0-local.1`. The rest is mechfaber-fem's own version |
| `-Feed` | `dist/packages` | the folder the package goes to |
| `-Mac` | `mac` | the Mac's ssh name |
| `-Distro` | `Ubuntu-22.04` | the WSL system Linux is built in |
| `-NoTest` | | leaves the tests out: for a trial, not for a release |

What happens, in order:

1. It checks that the package does not exist yet and that the Mac and WSL answer.
2. It sends this folder's source, uncommitted changes included, to the Mac. The Mac builds while Windows does.
3. Windows builds and tests; then Linux, since both use this PC.
4. It packs, and checks that the package carries exactly the programs just built and that each says the right version.

The tests take most of the time.

It stops at the first thing that fails and makes no package then. An existing package is never overwritten.

## A release from GitHub

1. Raise the version, as below, and push.
2. Push a tag of that version: `git tag v0.28.0 && git push origin v0.28.0`. `release.yml` builds and tests the engine on
   Windows, Mac and Linux, packs it, tries the package on all three, and leaves it on a draft release.
3. Look at the draft and publish it. `publish.yml` then sends the package to GitHub Packages, and to nuget.org once the
   repository is public.

"Run workflow" on Release does step 2 without a release, as a trial.

## Before a new version

Change the version in all of these; the build stops if `Cargo.lock` does not agree:

- `engine/Cargo.toml` (then `cargo build` once, which updates `Cargo.lock`)
- `Bindings/DotNet/Fem/MechFaber.Fem/MechFaber.Fem.csproj`
- `Bindings/DotNet/Fem/README.md`: what is new, where it says so

## What each system needs

- Rust through `rustup` (`rust-toolchain.toml` picks the version) and the .NET SDK the projects target (.NET 11).
- Windows: PowerShell 7.4 or later, the Visual Studio C++ build tools, and for `build-all.ps1` git, WSL and ssh.
- The Mac: an ssh key that signs in without a password, and Xcode's command line tools.
- Linux: `build-essential`. Build on Ubuntu 22.04 (glibc 2.35): what is built on a later system does not run on it.

## When it goes wrong

| What you see | What to do |
|---|---|
| `... exists already: give another -Suffix` | use the next number: `-Suffix local.3` |
| `ssh.exe ended with non-zero exit code: 255` | the Mac is off or asleep, or its ssh name is wrong: try `ssh mac` |
| `the Mac build failed` | read `dist/mac.log` and `dist/mac.err.log` |
| `Cargo.lock needs to be updated but --locked was passed` | run `cargo build` once and commit `Cargo.lock` |
| a file cannot be written in `artifacts/cargo/release` | a program is still running mechfaber-fem from there: close it |
| the Mac or Linux builds a source file that was deleted here | delete it in `~/mechfaber-fem-build/FEM` there: only new and changed files are sent |
