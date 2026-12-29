// mechfaber-femx: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-femx, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! mechfaber-femx: MechFaber's finite element engine for solidcore B-reps: stress, displacement, natural
//! frequencies, buckling and heat of parts at rest.
//!
//! ```text
//! mechfaber-femx <job.json> <result.json>
//! ```
//!
//! The job and result files are contract 1. The solids come as FEA surface files (`surfaces`, see
//! [`surface`]) that the host writes from solidcore, so this program links
//! no geometry kernel and runs no gmsh.
//!
//! Pipeline: FEA surface -> FieldCraft's tetrahedral mesher (quadratic, mid-edge nodes on the
//! exact faces) -> matrices assembled into one lower triangle -> faer's sparse Cholesky
//! (conjugate gradients past the memory budget) -> results read as mechfaber-fem reads them.
//!
//! One job per process, in this form. Whatever happens inside becomes a result file that says so.
//!
//! ```text
//! mechfaber-femx serve [--threads N]
//! ```
//!
//! The same jobs, one after another, for a host that keeps the engine running: a job per line on
//! stdin, its answer on a line of stdout ([`serve`] gives the wire format).

pub mod assembly;
pub mod coplanar;
pub mod pinch;
pub mod exact;
pub mod piece;
pub mod eigen;
pub mod fea;
pub mod glue;
pub mod gpu;
pub mod infill;
pub mod join;
pub mod fcvalid;
pub mod largedef;
pub mod linsolve;
pub mod mesh;
pub mod quad;
pub mod rainflow;
pub mod region;
pub mod screws;
pub mod repair;
pub mod resurface;
pub mod serve;
pub mod spider;
pub mod vector;
pub mod surface;
pub mod thermal;

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use crate::quad::P;

// ------------------------------------------------------------------ memory: heap accounting

pub mod heap {
    use std::alloc::{GlobalAlloc, Layout};
    use mimalloc::MiMalloc;
    #[allow(non_upper_case_globals)]
    static System: MiMalloc = MiMalloc;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicIsize, Ordering};
    pub struct Counting;
    static LIVE: AtomicIsize = AtomicIsize::new(0);
    static PEAK: AtomicIsize = AtomicIsize::new(0);
    /// Each thread keeps its own sum and hands it on this many bytes at a time: a counter written at
    /// every allocation of every thread has them all wait on one another. What is reported may be
    /// off by this much per thread.
    const HAND_ON: isize = 1 << 18;
    thread_local! {
        static OWN: Cell<isize> = const { Cell::new(0) };
    }
    fn count(n: isize) {
        let sum = OWN.try_with(|o| {
            let sum = o.get() + n;
            o.set(if sum.abs() >= HAND_ON { 0 } else { sum });
            sum
        });
        let sum = sum.unwrap_or(n);
        if sum.abs() >= HAND_ON || sum == n && OWN.try_with(|_| ()).is_err() {
            let live = LIVE.fetch_add(sum, Ordering::Relaxed) + sum;
            if sum > 0 {
                PEAK.fetch_max(live, Ordering::Relaxed);
            }
        }
    }
    fn grew(n: usize) {
        count(n as isize);
    }
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(l) };
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc_zeroed(l) };
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) };
            count(-(l.size() as isize));
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
            let q = unsafe { System.realloc(p, l, new) };
            if !q.is_null() {
                count(new as isize - l.size() as isize);
            }
            q
        }
    }
    pub fn live_mb() -> f64 {
        LIVE.load(Ordering::Relaxed).max(0) as f64 / 1048576.0
    }
    pub fn peak_mb() -> f64 {
        PEAK.load(Ordering::Relaxed) as f64 / 1048576.0
    }
    /// The peak starts again from what is held now (between a serving process's jobs).
    pub fn reset_peak() {
        PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOC: heap::Counting = heap::Counting;

// ------------------------------------------------------------------ the stage a job is in

/// What the running job is doing, for a host that asks (the serving form's `ping`), and where it
/// stops when the host asks it to (`cancel`): at the start of its next stage.
pub mod watch {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;
    pub const CANCELLED: &str = "cancelled by the host";
    static STAGE: Mutex<Option<(&'static str, Instant)>> = Mutex::new(None);
    static STOP: AtomicBool = AtomicBool::new(false);
    /// How far the stage is, where it counts its work (done, total): 0 total = not counted.
    static DONE: AtomicUsize = AtomicUsize::new(0);
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    static OUTER_DONE: AtomicUsize = AtomicUsize::new(0);
    static OUTER_TOTAL: AtomicUsize = AtomicUsize::new(0);
    /// A stage begins - unless the job was asked to stop.
    pub fn stage(name: &'static str) -> Result<(), String> {
        if STOP.load(Ordering::Relaxed) {
            return Err(CANCELLED.to_string());
        }
        *STAGE.lock().unwrap_or_else(|p| p.into_inner()) = Some((name, Instant::now()));
        TOTAL.store(0, Ordering::Relaxed);
        DONE.store(0, Ordering::Relaxed);
        Ok(())
    }
    /// How far the running stage is; false when the job was asked to stop.
    pub fn progress(done: usize, total: usize) -> bool {
        DONE.store(done, Ordering::Relaxed);
        TOTAL.store(total, Ordering::Relaxed);
        !STOP.load(Ordering::Relaxed)
    }
    /// How far a job made of several solves is (outer), whatever stage each is at.
    pub fn outer(done: usize, total: usize) {
        OUTER_DONE.store(done, Ordering::Relaxed);
        OUTER_TOTAL.store(total, Ordering::Relaxed);
    }
    /// The running stage's (done, total), where it counts them; else the job's own.
    pub fn counted() -> Option<(usize, usize)> {
        [(&DONE, &TOTAL), (&OUTER_DONE, &OUTER_TOTAL)].iter().map(|(d, t)| (d.load(Ordering::Relaxed), t.load(Ordering::Relaxed))).find(|c| c.1 > 0)
    }
    /// A job begins: nothing has asked it to stop.
    pub fn begin() {
        STOP.store(false, Ordering::Relaxed);
        TOTAL.store(0, Ordering::Relaxed);
        outer(0, 0);
        *STAGE.lock().unwrap_or_else(|p| p.into_inner()) = Some(("starting", Instant::now()));
    }
    pub fn end() {
        TOTAL.store(0, Ordering::Relaxed);
        outer(0, 0);
        *STAGE.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    pub fn ask_stop() {
        STOP.store(true, Ordering::Relaxed);
    }
    /// The stage and how long it has run (ms).
    pub fn now() -> Option<(&'static str, f64)> {
        STAGE.lock().unwrap_or_else(|p| p.into_inner()).map(|(n, t)| (n, t.elapsed().as_secs_f64() * 1000.0))
    }
}

// ------------------------------------------------------------------ profile: time per kind of work

/// Milliseconds spent on each kind of work over the whole job, every pass summed (passes that
/// run at once add up past the wall time). Reported as `profile_ms`.
pub mod prof {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    static TOTALS: Mutex<BTreeMap<&'static str, f64>> = Mutex::new(BTreeMap::new());
    pub fn add(kind: &'static str, ms: f64) {
        if let Ok(mut t) = TOTALS.lock() {
            *t.entry(kind).or_insert(0.0) += ms;
        }
    }
    /// Start the totals again (between a serving process's jobs).
    pub fn reset() {
        if let Ok(mut t) = TOTALS.lock() {
            t.clear();
        }
    }
    pub fn report() -> serde_json::Value {
        TOTALS.lock().map(|t| serde_json::json!(t.iter().map(|(k, v)| (k.to_string(), (v * 10.0).round() / 10.0)).collect::<BTreeMap<_, _>>())).unwrap_or_default()
    }
}

// ------------------------------------------------------------------ shared helpers

/// Why a job has no answer, said for a person, and what the result carries anyway.
pub struct Refusal(pub String, pub Option<Value>);

impl From<&str> for Refusal {
    fn from(s: &str) -> Self {
        Refusal(s.to_string(), None)
    }
}

impl From<String> for Refusal {
    fn from(s: String) -> Self {
        Refusal(s, None)
    }
}

pub fn round_to(x: f64, d: i32) -> f64 {
    let f = 10f64.powi(d);
    (x * f).round() / f
}

pub fn v3(p: P, d: i32) -> Value {
    json!([round_to(p[0], d), round_to(p[1], d), round_to(p[2], d)])
}

fn ms(t: Instant) -> f64 {
    round_to(t.elapsed().as_secs_f64() * 1000.0, 1)
}

// ------------------------------------------------------------------ the job

/// The job as every solve reads it: its solids, element size, memory and threads.
pub fn job_of(j: &Value, threads: usize) -> Result<fea::Job, Refusal> {
    let size = j.get("size_mm").and_then(Value::as_f64).filter(|s| *s > 0.0).unwrap_or(4.0);
    let budget = j.get("budget_mb").and_then(Value::as_f64).filter(|b| *b > 0.0).unwrap_or(500.0);
    let paths: Vec<String> = j
        .get("surfaces")
        .or_else(|| j.get("breps"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();
    if paths.is_empty() {
        return Err("the job names no solids (surfaces[])".to_string().into());
    }
    let surfaces: Vec<surface::FeaSurface> = paths.iter().map(|p| surface::read(p)).collect::<Result<_, _>>()?;
    let mut how = mesh::Meshing::default();
    if let Some(m) = j.get("femx_mesh") {
        let f = |k: &str| m.get(k).and_then(Value::as_f64);
        if let Some(v) = f("curvature_angle") {
            how.curvature_angle = v;
        }
        if let Some(v) = f("proximity") {
            how.proximity = v;
        }
        if let Some(v) = f("grading") {
            how.grading = v;
        }
        if let Some(v) = m.get("improve").and_then(Value::as_bool) {
            how.improve = v;
        }
        how.improve_passes = m.get("improve_passes").and_then(Value::as_u64).map(|v| v as usize).or(how.improve_passes);
        how.rounds = m.get("rounds").and_then(Value::as_u64).map(|v| v as usize).or(how.rounds);
        how.odt_passes = m.get("odt_passes").and_then(Value::as_u64).map(|v| v as usize).or(how.odt_passes);
        how.quality_target = f("quality_target").or(how.quality_target);
    }
    Ok(fea::Job { j: j.clone(), size_mm: size, budget_mb: budget, threads, surfaces: Arc::new(surfaces), how, finer: Vec::new(), meshes: None })
}

/// What a job may ask for by its `op`: how it is solved, from the job and the threads it may use.
#[derive(Clone, Copy)]
pub struct Op {
    pub name: &'static str,
    pub run: fn(&Value, usize) -> Result<Value, Refusal>,
}

/// This engine's own ops.
pub const OPS: [Op; 3] = [
    Op { name: "fea", run: |j, threads| fea::run_fea(&job_of(j, threads)?) },
    Op { name: "thermal", run: |j, threads| thermal::run_thermal(&job_of(j, threads)?) },
    Op { name: "rainflow", run: |j, _| rainflow::run(j).map_err(Refusal::from) },
];

/// A program made of ops: its name and version, as it gives them, and what it solves. A program built on this
/// library adds its own ops to [`OPS`].
#[derive(Clone, Copy)]
pub struct Engine {
    pub program: &'static str,
    pub version: &'static str,
    pub ops: &'static [Op],
}

/// The threads a job runs on when it names none: the machine's, but no more than 8.
///
/// More is slower, not faster: the factorization's and the eigensolver's triangular solves do not
/// scale past a few cores, and on a machine with many logical cores the extra threads only get in
/// each other's way. Measured on a 32-thread x86-64 desktop, a bracket (150 k
/// unknowns): 7.6 s on 8 threads, 9.3 s on 16, 33.8 s on 32; a 20 k-unknown bar: 0.5 s on 8,
/// 1.4 s on 32. A job that names `threads` gets what it names.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).min(8)
}

/// The threads a job runs on: its `threads`, or [`default_threads`] when it names none (0).
pub fn threads_of(j: &Value) -> usize {
    match j.get("threads").and_then(Value::as_u64).unwrap_or(0) as usize {
        0 => default_threads(),
        n => n,
    }
}

impl Engine {
    /// One job, start to answer.
    pub fn execute(&self, j: &Value, threads: usize) -> Result<Value, Refusal> {
        if j.get("contract").and_then(Value::as_i64).unwrap_or(1) != 1 {
            return Err("this engine speaks contract 1".to_string().into());
        }
        let name = j.get("op").and_then(Value::as_str).unwrap_or("");
        match self.ops.iter().find(|op| op.name == name) {
            Some(op) => (op.run)(j, threads),
            None => Err(format!("unknown op '{name}'").into()),
        }
    }

    /// The program: its command line, start to end.
    pub fn main(&'static self) {
        let wall = Instant::now();
        let args: Vec<String> = std::env::args().collect();
        if args.get(1).map(String::as_str) == Some("serve") {
            serve::run(self, &args[2..]);
            return;
        }
        if args.get(1).map(String::as_str) == Some("--version") {
            println!("{} {}", self.program, self.version);
            return;
        }
        if args.len() != 3 {
            let p = self.program;
            eprintln!("usage: {p} <job.json> <result.json>\n       {p} serve [--threads N]\n       {p} --version");
            std::process::exit(2);
        }
        let job: Result<Value, String> = std::fs::read_to_string(&args[1])
            .map_err(|e| format!("cannot read the job file {}: {e}", args[1]))
            .and_then(|s| serde_json::from_str(&s).map_err(|e| format!("the job file is not valid: {e}")));
        let r: Result<Value, Refusal> = job.map_err(Refusal::from).and_then(|j| {
            let threads = threads_of(&j);
            let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
            self.execute(&j, threads)
        });
        let out = envelope(r, wall);
        if let Err(e) = std::fs::write(&args[2], serde_json::to_string(&out).unwrap_or_default()) {
            eprintln!("cannot write the result: {e}");
            std::process::exit(1);
        }
    }
}

/// The answer as the contract writes it: `ok` with the result, or the error (and whatever result
/// a refusal carries anyway), with the time, the peak memory and the profile.
pub fn envelope(r: Result<Value, Refusal>, wall: Instant) -> Value {
    let mut out = match r {
        Ok(result) => json!({"contract": 1, "ok": true, "result": result}),
        Err(Refusal(error, result)) => {
            let mut o = json!({"contract": 1, "ok": false, "error": error});
            if let Some(r) = result {
                o["result"] = r;
            }
            o
        }
    };
    out["elapsed_ms"] = json!(ms(wall));
    out["peak_mb"] = json!(round_to(heap::peak_mb(), 1));
    out["profile_ms"] = prof::report();
    out
}
