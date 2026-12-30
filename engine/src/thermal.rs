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

//! op "thermal": steady conduction with convection - the earlier solver's thermal.cpp, ported.
//! Units in: k W/(m K), h W/(m^2 K), density g/cm^3, lengths mm; worked in W/(mm K),
//! W/(mm^2 K), kg/mm^3.
//!
//! Quadratic tetrahedra; sources are a uniform flux over the region's own surface; fixed
//! temperatures hold the facets whose corners' midpoint is in their region; the mean is the
//! VOLUME mean; the hottest point is CHECKED: meshed again finer round it until its value holds
//! within 2% of the temperature range at two levels in a row.

use std::time::Instant;

use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::assembly::LowerCsc;
use crate::fea::{FineSpot, Job, SolveInfo, arr3, flag, mesh_for, mesh_resolved, num, solve_spd};
use crate::infill::{Infill, Skin};
use crate::mesh::TetMesh;
use crate::quad::{self, P};
use crate::region::Region;
use crate::{Refusal, round_to, v3};

struct TPass {
    result: Value,
    /// The temperature at every node (vertices and edge midpoints).
    samples: Vec<(f64, P)>,
}

fn ms(t: Instant) -> f64 {
    round_to(t.elapsed().as_secs_f64() * 1000.0, 1)
}

fn norm(a: P) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn thermal_pass(job: &Job, fine: &[FineSpot], pre: Option<(TetMesh, f64)>) -> Result<TPass, Refusal> {
    let j = &job.j;
    let mut timings = Map::new();
    let mat = j.get("material").cloned().unwrap_or(json!({}));
    let k = num(&mat, "k_w_mk", 0.0) * 1e-3;
    let c = num(&mat, "c_j_kgk", 0.0);
    let rho = num(&mat, "density_g_cm3", 0.0) * 1e-6; // kg/mm^3
    if !(k > 0.0) {
        return Err("material.k_w_mk is required (thermal conductivity, W/(m K))".to_string().into());
    }
    let h = j.get("h_w_m2k").and_then(Value::as_f64).unwrap_or(10.0) * 1e-6;
    let tamb = j.get("ambient_c").and_then(Value::as_f64).unwrap_or(25.0);
    let mode = j.get("linear_solver").and_then(Value::as_str).unwrap_or("auto").to_string();

    let (m, mesh_ms) = match pre {
        Some(p) => p,
        None => mesh_for(job, fine)?,
    };
    timings.insert("mesh".into(), json!(round_to(mesh_ms, 1)));
    crate::prof::add("mesh", mesh_ms);
    let x = &m.x;
    let np = x.len();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in x {
        for q in 0..3 {
            lo[q] = lo[q].min(p[q]);
            hi[q] = hi[q].max(p[q]);
        }
    }
    let bounds = json!([v3(lo, 2), v3(hi, 2)]);
    let ta = Instant::now();
    let centroid = |f: &[u32; 6]| {
        let (a, b, cc) = (x[f[0] as usize], x[f[1] as usize], x[f[2] as usize]);
        [(a[0] + b[0] + cc[0]) / 3.0, (a[1] + b[1] + cc[1]) / 3.0, (a[2] + b[2] + cc[2]) / 3.0]
    };

    // ---- fixed temperatures: the facets whose midpoint is in the region
    let mut fixed = vec![false; np];
    let mut tfix = vec![tamb; np];
    let mut held = vec![false; m.bfaces.len()];
    let mut fixed_out = Map::new();
    for (i, fj) in j.get("fixed").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let r = Region::parse(fj, &format!("fixed{i}"));
        let temp = fj.get("temp_c").and_then(Value::as_f64).unwrap_or(tamb);
        let mut on = vec![false; np];
        for (fi, f) in m.bfaces.iter().enumerate() {
            if !r.contains(centroid(f)) {
                continue;
            }
            held[fi] = true;
            for &v in f {
                on[v as usize] = true;
            }
        }
        let mut n = 0;
        for d in 0..np {
            if on[d] {
                fixed[d] = true;
                tfix[d] = temp;
                n += 1;
            }
        }
        if n == 0 {
            return Err(Refusal(
                format!("fixed '{}' selects no surface ({}) - give a thin box on a face, or a point on it with a radius", r.name, r.where_()),
                Some(json!({"bounds_mm": bounds})),
            ));
        }
        fixed_out.insert(r.name.clone(), json!({"dofs": n, "temp_c": temp, "where": r.where_()}));
    }
    let any_fixed = fixed.iter().any(|f| *f);

    // ---- conduction (a print's sparse core conducts in proportion to its infill) and the
    // convective (free) surface: every boundary facet not held
    let infill = Infill::of(j);
    let skin = infill.on.then(|| Skin::new(x, m.bfaces.iter().map(|f| [f[0], f[1], f[2]]), infill.shell_mm));
    let kc = |p: P| if infill.on && skin.as_ref().is_some_and(|s| !s.within(p)) { k * infill.fraction } else { k };
    let pts: Vec<([f64; 4], f64)> = if infill.on { quad::keast11().into_iter().zip(quad::keast11_weights()).collect() } else { quad::tet4pt().to_vec() };
    let mut a = LowerCsc::pattern_bs(np, &m.tets, 1);
    let mut b = vec![0.0f64; np];
    let kes: Vec<Vec<f64>> = m
        .tets
        .par_iter()
        .map(|t| {
            let xe: [P; 10] = std::array::from_fn(|q| x[t[q] as usize]);
            let mut ke = vec![0.0; 100];
            for (l, w) in &pts {
                let Some((g, p, det)) = quad::tet10_gradients(&xe, *l) else { continue };
                let f = w * det.abs() * kc(p);
                for aa in 0..10 {
                    for bb in 0..10 {
                        ke[aa * 10 + bb] += f * (g[aa][0] * g[bb][0] + g[aa][1] * g[bb][1] + g[aa][2] * g[bb][2]);
                    }
                }
            }
            ke
        })
        .collect();
    for (t, ke) in m.tets.iter().zip(&kes) {
        a.scatter(t, ke, &fixed);
        LowerCsc::lift(t, ke, 1, &fixed, &tfix, &mut b);
    }
    drop(kes);
    let tri = quad::tri6pt();
    if h > 0.0 {
        for (fi, f) in m.bfaces.iter().enumerate() {
            if held[fi] {
                continue;
            }
            let xf: [P; 6] = f.map(|v| x[v as usize]);
            let mut ke = vec![0.0; 36];
            let mut fe = [0.0; 6];
            for (lb, w) in &tri {
                let (sh, _, a2) = quad::tri6_at(&xf, *lb);
                let da = 0.5 * a2 * w;
                for aa in 0..6 {
                    fe[aa] += h * tamb * sh[aa] * da;
                    for bb in 0..6 {
                        ke[aa * 6 + bb] += h * sh[aa] * sh[bb] * da;
                    }
                }
            }
            a.scatter(f, &ke, &fixed);
            LowerCsc::lift(f, &ke, 1, &fixed, &tfix, &mut b);
            for aa in 0..6 {
                if !fixed[f[aa] as usize] {
                    b[f[aa] as usize] += fe[aa];
                }
            }
        }
    }

    // ---- sources: a uniform flux over the region's own surface (convection stays on)
    let samples6 = quad::triangle_samples(6);
    let mut sources_out = Map::new();
    let mut total_w = 0.0;
    for (i, sj) in j.get("sources").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let r = Region::parse(sj, &format!("source{i}"));
        let watts = num(sj, "watts", 0.0);
        let area: f64 = m
            .bfaces
            .par_iter()
            .map(|f| {
                let xf: [P; 6] = f.map(|v| x[v as usize]);
                samples6.iter().map(|(lb, w)| {
                    let (_, p, a2) = quad::tri6_at(&xf, *lb);
                    if r.contains(p) { 0.5 * a2 * w } else { 0.0 }
                }).sum::<f64>()
            })
            .sum();
        if !(area > 0.0) {
            return Err(Refusal(
                format!("source '{}' selects no surface ({}) - move it onto a face, or widen the radius", r.name, r.where_()),
                Some(json!({"bounds_mm": bounds})),
            ));
        }
        let qf = watts / area;
        for f in &m.bfaces {
            let xf: [P; 6] = f.map(|v| x[v as usize]);
            for (lb, w) in &samples6 {
                let (sh, p, a2) = quad::tri6_at(&xf, *lb);
                if !r.contains(p) {
                    continue;
                }
                for aa in 0..6 {
                    let d = f[aa] as usize;
                    if !fixed[d] {
                        b[d] += sh[aa] * qf * 0.5 * a2 * w;
                    }
                }
            }
        }
        total_w += watts;
        sources_out.insert(r.name.clone(), json!({"watts": watts, "area_mm2": round_to(area, 2), "where": r.where_()}));
    }
    if total_w <= 0.0 && !any_fixed {
        return Err("nothing heats the part - give a source in watts or a fixed temperature".to_string().into());
    }
    // a held temperature's equation: its diagonal, and its value on the right
    a.clamp(&fixed);
    for d in 0..np {
        if fixed[d] {
            b[d] = a.val[a.col_ptr[d]] * tfix[d];
        }
    }
    timings.insert("assemble".into(), json!(ms(ta)));
    crate::prof::add("assemble", ms(ta));

    let ts = Instant::now();
    let mut info = SolveInfo::default();
    let nfree = fixed.iter().filter(|f| !**f).count();
    let (t, _) = solve_spd(&a, &b, nfree, job, &mode, false, &mut info)?;
    timings.insert("solve".into(), json!(ms(ts)));
    crate::prof::add("solve", ms(ts));
    drop(a);

    // ---- read off: extremes at the nodes, mean over the volume
    let (mut tmax, mut tmin, mut atmax, mut atmin) = (f64::NEG_INFINITY, f64::INFINITY, [0.0; 3], [0.0; 3]);
    let samples: Vec<(f64, P)> = (0..np).map(|v| (t[v], x[v])).collect();
    for &(tv, p) in &samples {
        if tv > tmax {
            tmax = tv;
            atmax = p;
        }
        if tv < tmin {
            tmin = tv;
            atmin = p;
        }
    }
    let k11: Vec<([f64; 4], f64)> = quad::keast11().into_iter().zip(quad::keast11_weights()).collect();
    let (volume, tint, solid_vol) = m
        .tets
        .par_iter()
        .map(|tt| {
            let xe: [P; 10] = std::array::from_fn(|q| x[tt[q] as usize]);
            let (mut v, mut ti, mut sv) = (0.0, 0.0, 0.0);
            for (l, w) in &k11 {
                let Some((_, p, det)) = quad::tet10_gradients(&xe, *l) else { continue };
                let (n, _) = quad::tet10_shape(*l);
                let wq = w * det.abs();
                v += wq;
                sv += wq * if infill.on && skin.as_ref().is_some_and(|s| !s.within(p)) { infill.fraction } else { 1.0 };
                let tv: f64 = (0..10).map(|q| n[q] * t[tt[q] as usize]).sum();
                ti += tv * wq;
            }
            (v, ti, sv)
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let (mut convected, mut free_area) = (0.0, 0.0);
    for (fi, f) in m.bfaces.iter().enumerate() {
        if held[fi] {
            continue;
        }
        let xf: [P; 6] = f.map(|v| x[v as usize]);
        for (lb, w) in &tri {
            let (sh, _, a2) = quad::tri6_at(&xf, *lb);
            let tv: f64 = (0..6).map(|q| sh[q] * t[f[q] as usize]).sum();
            let wq = 0.5 * a2 * w;
            free_area += wq;
            convected += h * (tv - tamb) * wq;
        }
    }
    let mass = rho * solid_vol;
    let mut probes_out = Map::new();
    for (i, pj) in j.get("probes").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let bad = || Refusal(format!("probe {i}: give {{\"name\": \"tip\", \"at\": [x, y, z]}} or a bare [x, y, z], in mm"), None);
        let (at, name) = if pj.is_array() {
            (arr3(Some(pj)).ok_or_else(bad)?, format!("probe{i}"))
        } else {
            (arr3(pj.get("at")).ok_or_else(bad)?, pj.get("name").and_then(Value::as_str).map(String::from).unwrap_or(format!("probe{i}")))
        };
        let (best, bd) = x.iter().enumerate().map(|(q, p)| (q, norm([p[0] - at[0], p[1] - at[1], p[2] - at[2]]))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0));
        probes_out.insert(name, json!({"node_mm": v3(x[best], 2), "off_by_mm": round_to(bd, 2), "temp_c": round_to(t[best], 2)}));
    }
    let tau_ok = h > 0.0 && free_area > 0.0 && mass > 0.0 && c > 0.0;
    let mut linear = json!({"dofs": info.dofs, "nonzeros": info.nonzeros, "linear_solver": info.solver});
    if let Some(f) = info.factor_mb {
        linear["factor_mb"] = json!(round_to(f, 1));
    }
    if info.iterations > 0 {
        linear["iterations"] = json!(info.iterations);
    }
    let corners = {
        let mut seen = vec![false; np];
        for tt in &m.tets {
            for &q in &tt[..4] {
                seen[q as usize] = true;
            }
        }
        seen.iter().filter(|s| **s).count()
    };
    let result = json!({
        "status": "OK", "nodes": corners, "elements": m.tets.len(),
        "max_temp_c": round_to(tmax, 2), "min_temp_c": round_to(tmin, 2),
        "mean_temp_c": round_to(if volume > 0.0 { tint / volume } else { 0.0 }, 2),
        "max_temp_at_mm": v3(atmax, 2), "min_temp_at_mm": v3(atmin, 2),
        "ambient_c": tamb, "h_w_m2k": h * 1e6,
        "sources": sources_out, "fixed": fixed_out, "probes": probes_out,
        "watts_in": round_to(total_w, 3), "watts_convected": round_to(convected, 3),
        "free_surface_mm2": round_to(free_area, 1), "volume_mm3": round_to(volume, 1),
        "mass_kg": if mass > 0.0 { json!(round_to(mass, 4)) } else { Value::Null },
        "time_constant_s": if tau_ok { json!(round_to(mass * c / (h * free_area), 1)) } else { Value::Null },
        "bounds_mm": bounds, "mesh_size_mm": job.size_mm, "timings_ms": timings,
        "solvers": {"mesh": "FieldCraft tetrahedral mesher (in process)", "fem": "mechfaber-fem", "linear_algebra": "faer"},
        "linear_solve": linear,
    });
    Ok(TPass { result, samples })
}

pub fn run_thermal(asked: &Job) -> Result<Value, Refusal> {
    if crate::glue::apart(&asked.j) {
        return Err("thermal does not take `joins` or `screws` yet: how much heat a screwed or glued face lets through is not known here. Without them the parts are taken to conduct as one wherever they touch".to_string().into());
    }
    let mut job = asked.clone();
    let first = {
        let pre = mesh_resolved(&mut job)?;
        thermal_pass(&job, &[], Some(pre))?
    };
    let mut res = first.result;
    if job.size_mm != asked.size_mm {
        res["mesh_size_asked_mm"] = json!(asked.size_mm);
    }
    if !flag(&job.j, "verify_temperature", true) {
        res["temperature_check"] = json!({"status": "SKIPPED"});
        return Ok(res);
    }
    // ---- the hottest point, meshed finer until its value holds
    let tc = Instant::now();
    let (tmax, tmin, tamb) = (res["max_temp_c"].as_f64().unwrap_or(0.0), res["min_temp_c"].as_f64().unwrap_or(0.0), res["ambient_c"].as_f64().unwrap_or(25.0));
    let span = (tmax - tmin).max(tmax - tamb).max(1e-9);
    let mut at = arr3(res.get("max_temp_at_mm")).unwrap_or([0.0; 3]);
    let (coarse, h) = (tmax, job.size_mm);
    let mut value = tmax;
    let (mut calm, mut elements, mut last_change, mut hf, mut converged) = (0, 0u64, 0.0, h, false);
    let mut failed = String::new();
    for level in 1..=6 {
        if converged {
            break;
        }
        hf = (h / (1u64 << level) as f64).max(0.1);
        let r = (6.0 * hf).max(1.0);
        let p = match thermal_pass(&job, &[FineSpot { c: at, r, h: hf }], None) {
            Ok(p) => p,
            Err(Refusal(e, _)) => {
                failed = e;
                break;
            }
        };
        elements = p.result["elements"].as_u64().unwrap_or(0);
        let (mut best, mut bat) = (f64::NEG_INFINITY, at);
        for &(tv, xp) in &p.samples {
            let d = [xp[0] - at[0], xp[1] - at[1], xp[2] - at[2]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r * r && tv > best {
                best = tv;
                bat = xp;
            }
        }
        // elsewhere the fine mesh is the coarse one again; a hotter point there counts
        let gmax = p.result["max_temp_c"].as_f64().unwrap_or(f64::NEG_INFINITY);
        if gmax > best + 1e-9 {
            best = gmax;
            bat = arr3(p.result.get("max_temp_at_mm")).unwrap_or(bat);
        }
        last_change = (best - value) / span * 100.0;
        value = best;
        at = bat;
        calm = if last_change.abs() <= 2.0 { calm + 1 } else { 0 };
        converged = calm >= 2;
        if hf <= 0.1 + 1e-9 {
            break;
        }
    }
    if elements == 0 {
        res["temperature_check"] = json!({"status": "NOT_CHECKED", "why": format!("the finer mesh failed: {failed}")});
        return Ok(res);
    }
    res["max_temp_c"] = json!(round_to(value, 2));
    res["max_temp_at_mm"] = v3(at, 2);
    let mut chk = json!({"status": if converged { "CONVERGED" } else { "NOT_CONVERGED" }, "coarse_c": round_to(coarse, 2), "fine_c": round_to(value, 2),
                         "fine_size_mm": round_to(hf, 3), "last_change_pct_of_range": round_to(last_change, 2), "elements": elements, "ms": ms(tc)});
    if !converged {
        chk["note"] = json!(format!("the hottest point still moved by {:.1}% of the temperature range at the finest level - read it as an estimate", last_change));
    }
    if !failed.is_empty() {
        chk["why"] = json!(format!("a finer mesh failed: {failed}"));
    }
    res["temperature_check"] = chk;
    res["timings_ms"]["temperature_check"] = json!(ms(tc));
    Ok(res)
}
