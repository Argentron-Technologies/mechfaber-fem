// mechfaber-fem: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-fem, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! `mechfaber-fem serve`: the engine kept running, a job per line.
//!
//! The host starts the program once and keeps it for its session. Every solve it would otherwise
//! start a process for goes down the pipe instead.
//!
//! # Wire format (protocol 1)
//!
//! UTF-8 JSON, ONE OBJECT PER LINE (`\n`; a `\r` before it is ignored), on stdin and stdout.
//! Nothing but these lines is ever written to stdout; diagnostics go to stderr, as free text.
//!
//! At boot, once, before reading anything:
//!
//! ```json
//! {"ready": true, "program": "mechfaber-fem", "version": "0.12.0", "protocol": 1, "contract": 1,
//!  "pid": 1234, "threads": 8, "ops": ["fea", "thermal", "rainflow"],
//!  "control": ["ping", "exit", "cancel"]}
//! ```
//!
//! A request is a contract-1 job (exactly what the one-shot form reads from its job file) with an
//! `id` beside it. The id is the host's: a number or a string, echoed in the reply.
//!
//! ```json
//! {"id": 7, "op": "fea", "contract": 1, "surfaces": ["..."], ...}
//! ```
//!
//! Its reply is the contract-1 result (exactly what the one-shot form writes to its result file)
//! with that `id`:
//!
//! ```json
//! {"id": 7, "contract": 1, "ok": true, "result": {...}, "elapsed_ms": 7042.5, "peak_mb": 1354.6, "profile_ms": {...}}
//! {"id": 7, "contract": 1, "ok": false, "error": "why, for a person", "elapsed_ms": 3.1, "peak_mb": 0.2, "profile_ms": {}}
//! ```
//!
//! `work_dir` (optional, on any job): the folder relative paths in the job are read against
//! (`surfaces`, `out`, `model`, `loads_json`, `loads_bin`). Without it they are read against the
//! folder the program was started in. Absolute paths are taken as they are.
//!
//! Jobs run ONE AT A TIME, in the order they arrive, on the threads the program was started with
//! (`--threads N`; without it the machine's, at most 8 - a job's own `threads` is not read here);
//! replies come in that order. Three requests are answered at once, whatever is running (the
//! ready line lists them as `control`):
//!
//! ```json
//! {"id": 8, "op": "ping"}        -> {"id": 8, "ok": true, "result": {"busy": true, "running": 7, "queued": 0, "live_mb": 812.4,
//!                                                                    "stage": "factorising", "stage_ms": 1840.2}}
//!     (a stage that counts its work adds "stage_done" and "stage_total")
//! {"id": 9, "op": "exit"}        -> {"id": 9, "ok": true, "result": {}}    then the program exits (0), a running job abandoned
//! {"id": 10, "op": "cancel", "target": 7} -> {"id": 10, "ok": true, "result": {"cancelled": "running" | "queued" | "not found"}}
//! ```
//!
//! PROGRESS is the `stage` a ping reports (and how long the job has been in it): "meshing", then "solving"; a
//! program built on this library may name more of them.
//! There is no fraction: a stage's length is not known ahead.
//!
//! CANCEL takes a waiting job out of the queue, and stops a running one AT THE START OF ITS NEXT
//! STAGE (seconds, on a large factorisation) - not at once. Either way the job is answered as
//! any other, `{"id": 7, "ok": false, "error": "cancelled by the host", "cancelled": true, ...}`.
//! A host that cannot wait kills the process, as before.
//!
//! A line that is not a JSON object is answered `{"id": null, "ok": false, "error": "..."}`.
//! When stdin closes (the host went away) the program exits at once.
//!
//! # What the host can rely on
//!
//! - NOTHING IS KEPT BETWEEN JOBS: every job reads its inputs from the files it names and writes
//!   its outputs to files (`out` is written through a `.part` file and renamed, so a file that
//!   exists is whole). A host that kills this process, or finds it gone, starts another and asks
//!   again; there is nothing to restore.
//! - To stop a job NOW, kill the process and start another (`cancel` waits for the next stage).
//! - A job that panics is answered `ok: false` and the next job runs. A job that exhausts memory
//!   or crashes outright takes the process with it: the host sees stdout close with replies owed.

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use serde_json::{Value, json};

use crate::{Engine, Refusal, envelope, heap, prof};

pub const PROTOCOL: u32 = 1;

/// One line to stdout, whole: the lock keeps two threads' lines apart, the flush sends it now.
fn say(v: &Value) {
    let line = serde_json::to_string(v).unwrap_or_else(|_| "{\"ok\":false,\"error\":\"the reply could not be written\"}".into());
    let out = std::io::stdout();
    let mut out = out.lock();
    // a closed pipe means the host is gone: there is no one to tell
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        std::process::exit(0);
    }
}

/// The job's relative paths, read against its `work_dir`.
fn resolve(job: &mut Value) {
    let Some(dir) = job.get("work_dir").and_then(Value::as_str).filter(|d| !d.is_empty()).map(String::from) else { return };
    let abs = |p: &str| if p.is_empty() || Path::new(p).is_absolute() { p.to_string() } else { Path::new(&dir).join(p).to_string_lossy().into_owned() };
    for key in ["out", "model", "loads_json", "loads_bin"] {
        if let Some(p) = job.get(key).and_then(Value::as_str).map(abs) {
            job[key] = json!(p);
        }
    }
    for key in ["surfaces", "breps"] {
        if let Some(list) = job.get_mut(key).and_then(Value::as_array_mut) {
            for p in list.iter_mut() {
                if let Some(s) = p.as_str().map(abs) {
                    *p = json!(s);
                }
            }
        }
    }
}

struct Queue {
    jobs: Mutex<VecDeque<Value>>,
    more: Condvar,
    /// The id of the job being solved, as text (empty: none).
    running: Mutex<Option<Value>>,
    done: AtomicUsize,
}

pub fn run(engine: &'static Engine, args: &[String]) {
    let asked = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
    let threads = if asked == 0 { crate::default_threads() } else { asked };
    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();

    let q = Arc::new(Queue { jobs: Mutex::new(VecDeque::new()), more: Condvar::new(), running: Mutex::new(None), done: AtomicUsize::new(0) });

    // the solver: one job at a time, in order
    {
        let q = Arc::clone(&q);
        std::thread::Builder::new()
            .name("mechfaber-fem-jobs".into())
            // the mesher and the factorization recurse; a main thread's stack, not a spawned one's
            .stack_size(64 << 20)
            .spawn(move || {
                loop {
                    let mut job = {
                        let mut jobs = q.jobs.lock().unwrap_or_else(|p| p.into_inner());
                        loop {
                            if let Some(j) = jobs.pop_front() {
                                break j;
                            }
                            jobs = q.more.wait(jobs).unwrap_or_else(|p| p.into_inner());
                        }
                    };
                    let id = job.get("id").cloned().unwrap_or(Value::Null);
                    {
                        // under the lock a cancel takes: one aimed at the job before cannot land here
                        let mut running = q.running.lock().unwrap_or_else(|p| p.into_inner());
                        *running = Some(id.clone());
                        crate::watch::begin();
                    }
                    resolve(&mut job);
                    heap::reset_peak();
                    prof::reset();
                    let wall = Instant::now();
                    let r = catch_unwind(AssertUnwindSafe(|| engine.execute(&job, threads))).unwrap_or_else(|p| {
                        let why = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "no message".into());
                        Err(Refusal(format!("the engine failed inside this job (internal error: {why}); the next job is unaffected"), None))
                    });
                    let stopped = matches!(&r, Err(Refusal(why, _)) if why == crate::watch::CANCELLED);
                    let mut reply = envelope(r, wall);
                    reply["id"] = id;
                    if stopped {
                        reply["cancelled"] = json!(true);
                    }
                    {
                        let mut running = q.running.lock().unwrap_or_else(|p| p.into_inner());
                        *running = None;
                        crate::watch::end();
                    }
                    q.done.fetch_add(1, Ordering::Relaxed);
                    say(&reply);
                }
            })
            .unwrap_or_else(|e| {
                eprintln!("{} serve: cannot start the job thread: {e}", engine.program);
                std::process::exit(1);
            });
    }

    say(&json!({"ready": true, "program": engine.program, "version": engine.version, "protocol": PROTOCOL, "contract": 1,
                "pid": std::process::id(), "threads": threads, "ops": engine.ops.iter().map(|op| op.name).collect::<Vec<_>>(), "control": ["ping", "exit", "cancel"]}));

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let job: Value = match serde_json::from_str::<Value>(line) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                say(&json!({"id": null, "ok": false, "error": "a request is a JSON object on one line"}));
                continue;
            }
            Err(e) => {
                say(&json!({"id": null, "ok": false, "error": format!("the request is not valid JSON: {e}")}));
                continue;
            }
        };
        let id = job.get("id").cloned().unwrap_or(Value::Null);
        match job.get("op").and_then(Value::as_str).unwrap_or("") {
            "ping" => {
                let running = q.running.lock().unwrap_or_else(|p| p.into_inner()).clone();
                let queued = q.jobs.lock().unwrap_or_else(|p| p.into_inner()).len();
                let stage = crate::watch::now();
                let mut r = json!({"busy": running.is_some() || queued > 0, "running": running, "queued": queued,
                            "done": q.done.load(Ordering::Relaxed), "live_mb": crate::round_to(heap::live_mb(), 1),
                            "stage": stage.map(|s| s.0), "stage_ms": stage.map(|s| crate::round_to(s.1, 1))});
                // where the stage counts its work , how far it is
                if let Some((d, t)) = crate::watch::counted() {
                    r["stage_done"] = json!(d);
                    r["stage_total"] = json!(t);
                }
                say(&json!({"id": id, "ok": true, "result": r}));
            }
            "cancel" => {
                let target = job.get("target").cloned().unwrap_or(Value::Null);
                let waiting = {
                    let mut jobs = q.jobs.lock().unwrap_or_else(|p| p.into_inner());
                    jobs.iter().position(|w| w.get("id") == Some(&target)).and_then(|k| jobs.remove(k))
                };
                let how = if waiting.is_some() {
                    say(&json!({"id": target, "contract": 1, "ok": false, "error": crate::watch::CANCELLED, "cancelled": true, "elapsed_ms": 0.0, "peak_mb": 0.0, "profile_ms": {}}));
                    q.done.fetch_add(1, Ordering::Relaxed);
                    "queued"
                } else {
                    let running = q.running.lock().unwrap_or_else(|p| p.into_inner());
                    if !target.is_null() && running.as_ref() == Some(&target) {
                        crate::watch::ask_stop();
                        "running"
                    } else {
                        "not found"
                    }
                };
                say(&json!({"id": id, "ok": true, "result": {"cancelled": how}}));
            }
            "exit" => {
                say(&json!({"id": id, "ok": true, "result": {}}));
                std::process::exit(0);
            }
            _ => {
                q.jobs.lock().unwrap_or_else(|p| p.into_inner()).push_back(job);
                q.more.notify_one();
            }
        }
    }
    // stdin closed: the host is gone, and whatever is running has no one to answer
    std::process::exit(0);
}
