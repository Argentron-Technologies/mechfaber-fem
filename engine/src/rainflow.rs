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

//! op "rainflow": ASTM E1049-85 rainflow counting - reversals, then the three-point rule with
//! half cycles from the residue - and the earlier solver's binning (rainflow.cpp), number for number:
//! `bins` along the range axis, and `pairs` on a square (range, mean) grid of max_range / 128 so a
//! damage sum can take each cycle's own mean through a mean-stress rule.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use serde_json::{Value, json};

const PAIR_CELLS: usize = 128;

#[derive(Clone, Copy)]
struct Pt {
    x: f64,
}

struct Cycle {
    range: f64,
    mean: f64,
    count: f64,
}

/// Turning points of the series, its first and last sample included.
fn reversals(s: &[f64]) -> Vec<Pt> {
    let mut out = Vec::new();
    let (mut x_last, mut x) = (s[0], s[1]);
    let mut d_last = x - x_last;
    out.push(Pt { x: x_last });
    let mut x_next = x;
    for &v in &s[2..] {
        x_next = v;
        if x_next == x {
            continue;
        }
        let d_next = x_next - x;
        if d_last * d_next < 0.0 {
            out.push(Pt { x });
        }
        x_last = x;
        x = x_next;
        d_last = d_next;
    }
    let _ = x_last;
    out.push(Pt { x: x_next });
    out
}

fn extract_cycles(s: &[f64]) -> Vec<Cycle> {
    let mut cycles = Vec::new();
    let mut pts: VecDeque<Pt> = VecDeque::new();
    let out = |a: Pt, b: Pt, count: f64, cycles: &mut Vec<Cycle>| cycles.push(Cycle { range: (a.x - b.x).abs(), mean: 0.5 * (a.x + b.x), count });
    for p in reversals(s) {
        pts.push_back(p);
        while pts.len() >= 3 {
            let n = pts.len();
            let xr = (pts[n - 2].x - pts[n - 1].x).abs();
            let yr = (pts[n - 3].x - pts[n - 2].x).abs();
            if xr < yr {
                break;
            }
            if n == 3 {
                out(pts[0], pts[1], 0.5, &mut cycles);
                pts.pop_front();
            } else {
                out(pts[n - 3], pts[n - 2], 1.0, &mut cycles);
                let last = pts.pop_back().unwrap_or(Pt { x: 0.0 });
                pts.pop_back();
                pts.pop_back();
                pts.push_back(last);
            }
        }
    }
    while pts.len() > 1 {
        out(pts[0], pts[1], 0.5, &mut cycles);
        pts.pop_front();
    }
    cycles
}

pub fn run(j: &Value) -> Result<Value, String> {
    let t = Instant::now();
    let s: Vec<f64> = j.get("series").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
    if s.len() < 3 {
        return Err("rainflow needs a series of at least three samples".into());
    }
    let asked = j.get("bins").and_then(Value::as_i64).unwrap_or(16);
    let nbins = if asked > 0 { asked as usize } else { 16 };
    let cycles = extract_cycles(&s);
    if cycles.is_empty() {
        return Ok(json!({"bins": [], "cycles": 0, "max_range": 0.0, "pair_step": 0.0, "pairs": [], "took_ms": 0}));
    }
    let mut max_range = cycles.iter().map(|c| c.range).fold(0.0, f64::max);
    if max_range == 0.0 {
        max_range = 1.0;
    }
    let step = max_range / nbins as f64;
    let (mut sr, mut sm, mut sn) = (vec![0.0; nbins], vec![0.0; nbins], vec![0.0; nbins]);
    let mut total = 0.0;
    for c in &cycles {
        let k = ((c.range / step) as usize).min(nbins - 1);
        sr[k] += c.range * c.count;
        sm[k] += c.mean * c.count;
        sn[k] += c.count;
        total += c.count;
    }
    let bins: Vec<Value> = (0..nbins).rev().filter(|&k| sn[k] > 0.0).map(|k| json!({"range": sr[k] / sn[k], "mean": sm[k] / sn[k], "count": sn[k]})).collect();
    let pair_step = max_range / PAIR_CELLS as f64;
    let lowest_mean = cycles.iter().map(|c| c.mean).fold(f64::INFINITY, f64::min);
    let mut cells: BTreeMap<(usize, usize), (f64, f64, f64)> = BTreeMap::new();
    for c in &cycles {
        let kr = ((c.range / pair_step) as usize).min(PAIR_CELLS - 1);
        let km = (((c.mean - lowest_mean) / pair_step) as usize).min(PAIR_CELLS - 1);
        let cell = cells.entry((kr, km)).or_insert((0.0, 0.0, 0.0));
        cell.0 += c.range * c.count;
        cell.1 += c.mean * c.count;
        cell.2 += c.count;
    }
    let pairs: Vec<Value> = cells.values().rev().map(|(r, m, n)| json!({"range": r / n, "mean": m / n, "count": n})).collect();
    Ok(json!({"bins": bins, "cycles": total, "max_range": max_range, "pair_step": pair_step, "pairs": pairs,
              "samples": s.len(), "took_ms": t.elapsed().as_millis() as i64, "solver": "rainflow (ASTM E1049, mechfaber-fem)"}))
}
