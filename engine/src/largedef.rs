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

//! LARGE DEFLECTION, by FieldCraft's own nonlinear solver (`fieldcraft-solver`'s
//! `solve_nonlinear`: total Lagrangian, Newton-Raphson in load increments; its tests in
//! crates/solver/tests/nonlinear.rs). mechfaber-fem does not solve anything here: it hands the mesh it
//! already made, the nodal loads it already formed and the hold it already chose to a FieldCraft
//! model with nonlinear geometry, and reads the stress back at FieldCraft's integration points.
//!
//! The loads are the linear solve's nodal loads, exactly (each node's own force, dead: they keep
//! their direction as the part deforms, as loads fixed to the body do in a moving
//! simulation's frame). The material is linear elastic (St Venant-Kirchhoff at finite strain).

use fieldcraft_model::{
    BoundaryCondition, Distribution, Elastic, ElementKind, Formulation, Load, Material, Model, NonlinearStatic, Procedure, Section, SectionKind, Set, Step,
    Target,
};

use crate::quad::P;

/// Per element: the highest von Mises at its integration points, where, its volume and the mean
/// von Mises over the points.
pub struct LargeDeflection {
    pub el: Vec<(f64, P, f64, f64)>,
    pub max_displacement_mm: f64,
    /// The largest force the hold carries (N): it carries nothing in the linear solve, and what
    /// it takes here is the loads' imbalance on the deformed shape.
    pub hold_reaction_n: f64,
    pub applied_n: f64,
    /// The displacement at every freedom (mechfaber-fem's numbering).
    pub u: Vec<f64>,
}

/// The same body solved LINEARLY by FieldCraft's static solver (`solve_static`), for comparing
/// the two engines on one problem: the displacement at every freedom, mechfaber-fem's numbering.
pub fn solve_static(x: &[P], tets: &[[u32; 10]], f: &[f64], fixed: &[bool], e: f64, nu: f64) -> Result<(Vec<f64>, fieldcraft_solver::Stats), String> {
    let m = model(x, tets, f, fixed, e, nu, None, Procedure::Static {})?;
    let r = fieldcraft_solver::solve_static(&m, Some("large"), &fieldcraft_solver::Limits::default()).map_err(|e| format!("FieldCraft's static solve: {e}"))?;
    let mut u = vec![0.0; 3 * x.len()];
    for (k, l) in r.nodes.iter().enumerate() {
        let i = *l as usize - 1;
        if i < x.len() {
            u[3 * i..3 * i + 3].copy_from_slice(&r.displacement[k]);
        }
    }
    Ok((u, r.stats))
}

/// What an element of a print with a sparse inside is made of.
pub enum Made {
    Shell,
    Core,
    /// The boundary runs through it: the points it is integrated at (each corner's share, and the
    /// weight), a weight times the stiffness's share there.
    Across(Vec<([f64; 4], f64)>),
}

fn model(x: &[P], tets: &[[u32; 10]], f: &[f64], fixed: &[bool], e: f64, nu: f64, print: Option<(f64, &[Made])>, procedure: Procedure) -> Result<Model, String> {
    let mut m = Model::default();
    let fc = |r: fieldcraft_model::Result<()>| r.map_err(|e| format!("the large-deflection model: {e}"));
    for (k, p) in x.iter().enumerate() {
        fc(m.set_node(k as u32 + 1, *p))?;
    }
    for (t, tet) in tets.iter().enumerate() {
        fc(m.set_element(t as u32 + 1, ElementKind::Tet10, tet.iter().map(|&k| k + 1).collect()))?;
    }
    let core = |t: &u32| print.is_some_and(|(_, made)| matches!(made[*t as usize - 1], Made::Core));
    let (inside, solid): (Vec<u32>, Vec<u32>) = (1..=tets.len() as u32).partition(core);
    for (name, elements, young) in [("solid", solid, e), ("core", inside, e * print.map_or(1.0, |p| p.0))] {
        if elements.is_empty() {
            continue;
        }
        fc(m.add_set(name, Set { elements: elements.into_iter().collect(), ..Set::default() }))?;
        fc(m.add_material(name, Material { elastic: Some(Elastic::Isotropic { young, poisson: nu }), ..Material::default() }))?;
        fc(m.add_section(name, Section { set: name.into(), material: name.into(), kind: SectionKind::Solid {}, formulation: Formulation::default(), reference_point: None }))?;
    }
    for (t, made) in print.map_or(&[] as &[Made], |p| p.1).iter().enumerate() {
        if let Made::Across(points) = made {
            m.set_rule(t as u32 + 1, points.iter().map(|(l, w)| ([l[1], l[2], l[3]], *w)).collect());
        }
    }
    fc(m.add_step(Step::new("large", procedure), None))?;
    let scale = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for k in 0..x.len() {
        let v = [f[3 * k], f[3 * k + 1], f[3 * k + 2]];
        if v.iter().all(|c| c.abs() <= 1e-14 * scale) {
            continue;
        }
        let name = format!("f{k}");
        fc(m.add_set(&name, Set { nodes: vec![k as u32 + 1], ..Set::default() }))?;
        fc(m.add_load(&name, Load::Force { target: Target::Set(name.clone()), vector: v, distribution: Distribution::Total }))?;
        fc(m.set_load_active("large", &name, true))?;
    }
    // held freedoms: one set per pattern of held components
    let mut by_pattern: std::collections::BTreeMap<[bool; 3], Vec<u32>> = std::collections::BTreeMap::new();
    for k in 0..x.len() {
        let pat = [fixed[3 * k], fixed[3 * k + 1], fixed[3 * k + 2]];
        if pat.iter().any(|v| *v) {
            by_pattern.entry(pat).or_default().push(k as u32 + 1);
        }
    }
    for (i, (pat, nodes)) in by_pattern.into_iter().enumerate() {
        let name = format!("hold{i}");
        let v = pat.map(|h| h.then_some(0.0));
        fc(m.add_set(&name, Set { nodes, ..Set::default() }))?;
        fc(m.add_boundary_condition(&name, BoundaryCondition::Displacement { target: Target::Set(name.clone()), values: [v[0], v[1], v[2], None, None, None] }))?;
        fc(m.set_boundary_condition_active("large", &name, true))?;
    }
    Ok(m)
}

/// Solve the body (nodes `x`, 10-node tetrahedra `tets` in mechfaber-fem's node order, which is
/// FieldCraft's) under the nodal loads `f` (3 per node), held at the `fixed` freedoms. `print`:
/// the core's share of the stiffness, and what each element of a print is made of. `first`: the share
/// of the load put on at once; an elastic part comes to rest in the same place whatever it is, and a
/// step that does not settle is cut back. `guess`: where to start looking (the linear answer),
/// and its work; the answer is held to the same tolerances with it as without.
pub fn solve(x: &[P], tets: &[[u32; 10]], f: &[f64], fixed: &[bool], e: f64, nu: f64, print: Option<(f64, &[Made])>, first: f64, guess: Option<(Vec<f64>, f64)>) -> Result<LargeDeflection, String> {
    let mut m = model(x, tets, f, fixed, e, nu, print, Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: true, initial_increment: first, ..NonlinearStatic::default() }))?;
    if let Some((u, work)) = guess {
        m.set_start(u, work);
    }
    let r = fieldcraft_solver::solve_nonlinear(&m, Some("large"), &fieldcraft_solver::Limits::default()).map_err(|e| format!("the large-deflection solve did not finish: {e}"))?;
    let vm = |s: &[f64; 6]| {
        let (a, b, c) = (s[0] - s[1], s[1] - s[2], s[2] - s[0]);
        (0.5 * (a * a + b * b + c * c) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])).sqrt()
    };
    let mut el = vec![(0.0f64, [0.0; 3], 0.0f64, 0.0f64); tets.len()];
    for es in &r.elements {
        let t = es.label as usize - 1;
        if t >= tets.len() || es.points.is_empty() {
            continue;
        }
        let mut best = (0.0f64, es.points[0].xyz);
        let mut sum = 0.0;
        for p in &es.points {
            let v = vm(&p.stress);
            sum += v;
            if v > best.0 {
                best = (v, p.xyz);
            }
        }
        let c: [P; 4] = std::array::from_fn(|q| x[tets[t][q] as usize]);
        let (a, b, d) = (sub(c[1], c[0]), sub(c[2], c[0]), sub(c[3], c[0]));
        let vol = (a[0] * (b[1] * d[2] - b[2] * d[1]) - a[1] * (b[0] * d[2] - b[2] * d[0]) + a[2] * (b[0] * d[1] - b[1] * d[0])).abs() / 6.0;
        el[t] = (best.0, best.1, vol, sum / es.points.len() as f64);
    }
    let umax = r.displacement.iter().map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).fold(0.0, f64::max);
    let hold = r.reaction.iter().map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).fold(0.0, f64::max);
    let mut uall = vec![0.0; 3 * x.len()];
    for (q, lb) in r.nodes.iter().enumerate() {
        let i = *lb as usize - 1;
        if i < x.len() {
            uall[3 * i..3 * i + 3].copy_from_slice(&r.displacement[q]);
        }
    }
    let applied: P = std::array::from_fn(|c| (0..x.len()).map(|k| f[3 * k + c]).sum());
    Ok(LargeDeflection { el, max_displacement_mm: umax, hold_reaction_n: hold, applied_n: (applied[0] * applied[0] + applied[1] * applied[1] + applied[2] * applied[2]).sqrt(), u: uall })
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod elastica_tests {
    //! FieldCraft's nonlinear solver against the exact large-deflection cantilever (the elastica):
    //! a slender bar clamped at one end, a dead force across its tip. Tip deflections from
    //! K. Mattiasson, *Numerical results from large deflection beam and frame problems analysed by
    //! means of elliptic integrals*, IJNME 17(1):145-153, 1981 (Table I), at k = P L^2 / (E I).
    use super::*;
    use fieldcraft_model::ElementKind;

    /// A bar L x h x h of 10-node tetrahedra (six per cell, Kuhn), n cells along and m across.
    fn bar(l: f64, h: f64, n: usize, m: usize) -> (Vec<P>, Vec<[u32; 10]>) {
        let (sx, sy) = (2 * n + 1, 2 * m + 1);
        let id = |i: usize, j: usize, k: usize| (i + sx * (j + sy * k)) as u32;
        let mut x = vec![[0.0; 3]; sx * sy * sy];
        for k in 0..sy {
            for j in 0..sy {
                for i in 0..sx {
                    x[id(i, j, k) as usize] = [l * i as f64 / (2 * n) as f64, h * j as f64 / (2 * m) as f64, h * k as f64 / (2 * m) as f64];
                }
            }
        }
        let mut tets = Vec::new();
        for c in 0..m {
            for b in 0..m {
                for a in 0..n {
                    for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                        let mut v = [[0usize; 3]; 4];
                        for s in 0..3 {
                            v[s + 1] = v[s];
                            v[s + 1][perm[s]] = 2;
                        }
                        let e = |q: usize| [0, 1, 2].map(|k| v[q][k] as f64 - v[0][k] as f64);
                        let (p, q, r) = (e(1), e(2), e(3));
                        let vol = p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0]);
                        if vol < 0.0 {
                            v.swap(1, 2);
                        }
                        let at = |d: [usize; 3]| id(2 * a + d[0], 2 * b + d[1], 2 * c + d[2]);
                        let mut t = [0u32; 10];
                        for q in 0..4 {
                            t[q] = at(v[q]);
                        }
                        for (q, ed) in ElementKind::Tet10.edges().iter().enumerate() {
                            let (u, w) = (v[ed[0]], v[ed[1]]);
                            t[4 + q] = at([0, 1, 2].map(|k| (u[k] + w[k]) / 2));
                        }
                        tets.push(t);
                    }
                }
            }
        }
        (x, tets)
    }

    /// The tip's mean displacement under k = P L^2 / (E I), solved large (or linear).
    fn tip(x: &[P], tets: &[[u32; 10]], l: f64, h: f64, k: f64, large: bool) -> (P, f64) {
        let (e, nu) = (1.0e5, 0.0);
        let p = k * e * (h * h * h * h / 12.0) / (l * l);
        let tipn: Vec<usize> = (0..x.len()).filter(|&i| (x[i][0] - l).abs() < 1e-9).collect();
        let mut f = vec![0.0; 3 * x.len()];
        for &i in &tipn {
            f[3 * i + 2] = -p / tipn.len() as f64;
        }
        let fixed: Vec<bool> = (0..3 * x.len()).map(|d| x[d / 3][0].abs() < 1e-9).collect();
        let t = std::time::Instant::now();
        let u = if large {
            let m = model(x, tets, &f, &fixed, e, nu, None, Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: true, ..NonlinearStatic::default() })).unwrap();
            let r = fieldcraft_solver::solve_nonlinear(&m, Some("large"), &fieldcraft_solver::Limits::default()).unwrap();
            let mut u = vec![[0.0; 3]; x.len()];
            for (q, lb) in r.nodes.iter().enumerate() {
                u[*lb as usize - 1] = r.displacement[q];
            }
            u
        } else {
            let (v, _) = solve_static(x, tets, &f, &fixed, e, nu).unwrap();
            (0..x.len()).map(|i| [v[3 * i], v[3 * i + 1], v[3 * i + 2]]).collect()
        };
        let mean: P = std::array::from_fn(|c| tipn.iter().map(|&i| u[i][c]).sum::<f64>() / tipn.len() as f64);
        (mean, t.elapsed().as_secs_f64())
    }

    #[test]
    #[ignore = "validation: cargo test --release -p mechfaber-fem elastica -- --ignored --nocapture"]
    fn fieldcraft_follows_the_elastica() {
        let (l, h) = (100.0, 1.0);
        let (x, tets) = bar(l, h, 100, 2);
        // the mesh's own linear error first: P L^3 / (3 E I) at k = 0.01
        let (lin, _) = tip(&x, &tets, l, h, 0.01, false);
        let mesh_err = (-lin[2] / l) / (0.01 / 3.0) - 1.0;
        println!("{} elements; linear tip at k = 0.01 against P L^3/3EI: {:+.3}%", tets.len(), 100.0 * mesh_err);
        // (k, vertical w/L, shortening u/L): Mattiasson 1981, Table I
        let exact = [(1.0, 0.30172, 0.05643), (2.0, 0.49346, 0.16064), (5.0, 0.71379, 0.38763), (10.0, 0.81061, 0.55500)];
        let mut worst: f64 = 0.0;
        for (k, w, u) in exact {
            let (d, s) = tip(&x, &tets, l, h, k, true);
            let (gw, gu) = (-d[2] / l, -d[0] / l);
            let (ew, eu) = (100.0 * (gw / w - 1.0), 100.0 * (gu / u - 1.0));
            println!("k = {k:>4}: w/L {gw:.5} (exact {w:.5}, {ew:+.2}%)  u/L {gu:.5} (exact {u:.5}, {eu:+.2}%)  {s:.1} s");
            worst = worst.max(ew.abs()).max(eu.abs());
        }
        assert!(worst < 3.0, "worst {worst:.2}%");
    }
}
