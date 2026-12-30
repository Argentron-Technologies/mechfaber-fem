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

//! VALIDATION of the FieldCraft features mechfaber-fem takes (contact, orthotropic elasticity,
//! plasticity, dynamics) against closed forms, before mechfaber-fem relies on them. Each test builds a
//! FieldCraft model directly from mapped blocks of 10-node tetrahedra and prints its error.
//! Run: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture

#![cfg(test)]

use fieldcraft_model::{
    BoundaryCondition, Contact, ContactSurfaces, Friction, Harmonic, ImplicitDynamic, Directional, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, NonlinearStatic,
    Plastic, Procedure, Section, SectionKind, Set, Step, Target, Thermal,
};
use fieldcraft_solver::{Limits, StaticResult};

use crate::quad::P;

/// Mapped blocks of 10-node tetrahedra (six per cell), each its own body.
#[derive(Default)]
struct Fc {
    m: Model,
    x: Vec<P>,
    tets: Vec<[u32; 10]>,
    /// per block: its first node and element, and their ends
    blocks: Vec<(usize, usize, usize, usize)>,
}

const STEP: &str = "s";

impl Fc {
    /// A block of n[0] x n[1] x n[2] cells, the unit cube mapped by `f`. Returns its index.
    fn block(&mut self, n: [usize; 3], f: impl Fn([f64; 3]) -> P) -> usize {
        let s = [2 * n[0] + 1, 2 * n[1] + 1, 2 * n[2] + 1];
        let n0 = self.x.len();
        let e0 = self.tets.len();
        let id = |i: usize, j: usize, k: usize| (n0 + i + s[0] * (j + s[1] * k)) as u32;
        for k in 0..s[2] {
            for j in 0..s[1] {
                for i in 0..s[0] {
                    self.x.push(f([i as f64 / (2 * n[0]) as f64, j as f64 / (2 * n[1]) as f64, k as f64 / (2 * n[2]) as f64]));
                }
            }
        }
        for c in 0..n[2] {
            for b in 0..n[1] {
                for a in 0..n[0] {
                    for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                        let mut v = [[0usize; 3]; 4];
                        for q in 0..3 {
                            v[q + 1] = v[q];
                            v[q + 1][perm[q]] = 2;
                        }
                        let at = |d: [usize; 3]| id(2 * a + d[0], 2 * b + d[1], 2 * c + d[2]);
                        let p: [P; 4] = std::array::from_fn(|q| self.x[at(v[q]) as usize]);
                        if vol(&p) < 0.0 {
                            v.swap(1, 2);
                        }
                        let mut t = [0u32; 10];
                        for q in 0..4 {
                            t[q] = at(v[q]);
                        }
                        for (q, ed) in ElementKind::Tet10.edges().iter().enumerate() {
                            let (u, w) = (v[ed[0]], v[ed[1]]);
                            t[4 + q] = at([0, 1, 2].map(|k| (u[k] + w[k]) / 2));
                        }
                        self.tets.push(t);
                    }
                }
            }
        }
        self.blocks.push((n0, self.x.len(), e0, self.tets.len()));
        self.blocks.len() - 1
    }

    /// The nodes and elements into the model, one section per block (materials named "m{block}"),
    /// and the one step.
    fn mesh(&mut self, materials: Vec<Material>, procedure: Procedure) {
        for (k, p) in self.x.iter().enumerate() {
            self.m.set_node(k as u32 + 1, *p).unwrap();
        }
        for (t, tet) in self.tets.iter().enumerate() {
            self.m.set_element(t as u32 + 1, ElementKind::Tet10, tet.iter().map(|&k| k + 1).collect()).unwrap();
        }
        for (b, mat) in materials.into_iter().enumerate() {
            let (_, _, e0, e1) = self.blocks[b];
            let name = format!("b{b}");
            self.m.add_set(&name, Set { elements: (e0 as u32 + 1..=e1 as u32).collect(), ..Set::default() }).unwrap();
            self.m.add_material(&format!("m{b}"), mat).unwrap();
            self.m
                .add_section(&format!("sec{b}"), Section { set: name, material: format!("m{b}"), kind: SectionKind::Solid {}, formulation: Formulation::default(), reference_point: None })
                .unwrap();
        }
        self.m.add_step(Step::new(STEP, procedure), None).unwrap();
    }

    fn nodes(&self, block: Option<usize>, pred: impl Fn(P) -> bool) -> Vec<u32> {
        let (a, b) = block.map(|b| (self.blocks[b].0, self.blocks[b].1)).unwrap_or((0, self.x.len()));
        (a..b).filter(|&k| pred(self.x[k])).map(|k| k as u32 + 1).collect()
    }

    /// The faces of a block whose six nodes all satisfy `pred`, as a face set.
    fn faces(&mut self, name: &str, block: usize, pred: impl Fn(P) -> bool) -> usize {
        let (_, _, e0, e1) = self.blocks[block];
        let mut faces = Vec::new();
        for t in e0..e1 {
            for (q, f) in ElementKind::Tet10.faces().iter().enumerate() {
                if f.iter().all(|&l| pred(self.x[self.tets[t][l] as usize])) {
                    faces.push(ElementFace { element: t as u32 + 1, face: q as u8 + 1 });
                }
            }
        }
        let n = faces.len();
        self.m.add_set(name, Set { faces, ..Set::default() }).unwrap();
        n
    }

    /// Prescribed displacement components at the nodes `pred` picks.
    fn bc(&mut self, name: &str, block: Option<usize>, pred: impl Fn(P) -> bool, values: [Option<f64>; 3]) -> usize {
        let nodes = self.nodes(block, pred);
        let n = nodes.len();
        assert!(n > 0, "{name}: no nodes");
        self.m.add_set(name, Set { nodes, ..Set::default() }).unwrap();
        self.m
            .add_boundary_condition(name, BoundaryCondition::Displacement { target: Target::Set(name.into()), values: [values[0], values[1], values[2], None, None, None] })
            .unwrap();
        self.m.set_boundary_condition_active(STEP, name, true).unwrap();
        n
    }

    /// One prescribed displacement per node, from a field.
    fn bc_field(&mut self, name: &str, pred: impl Fn(P) -> bool, u: impl Fn(P) -> P) {
        for (i, l) in self.nodes(None, pred).into_iter().enumerate() {
            let xp = self.x[l as usize - 1];
            self.bc(&format!("{name}{i}"), None, move |p| p == xp, u(xp).map(Some));
        }
    }

    fn temperature(&mut self, block: usize, value: f64) {
        let name = format!("T{block}");
        self.m.add_load(&name, Load::Temperature { target: Target::Set(format!("b{block}")), value }).unwrap();
        self.m.set_load_active(STEP, &name, true).unwrap();
    }

    fn at(&self, r: &StaticResult, label: u32) -> P {
        r.displacement[r.nodes.binary_search(&label).unwrap()]
    }
}

fn vol(p: &[P; 4]) -> f64 {
    let d = |q: usize| [p[q][0] - p[0][0], p[q][1] - p[0][1], p[q][2] - p[0][2]];
    let (a, b, c) = (d(1), d(2), d(3));
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn elastic(e: f64, nu: f64) -> Material {
    Material { elastic: Some(Elastic::Isotropic { young: e, poisson: nu }), ..Material::default() }
}

fn static_nl() -> Procedure {
    Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, ..NonlinearStatic::default() })
}

/// A shrink (press) fit, plane strain: a hollow shaft (radii a..b) heated by dT inside a hub
/// (b..c) it fits exactly, so it presses on the hub by frictionless contact. Lamé's exact
/// pressure and displacements (thermal plane strain), against FieldCraft's mortar contact on
/// non-matching meshes of a quarter.
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_contact_shrink_fit_against_lame() {
    let (a, b, c, t) = (5.0, 10.0, 20.0, 2.0);
    let (e, nu, alpha, dt) = (200_000.0, 0.3, 1.2e-5, 100.0);
    let quarter = |r0: f64, r1: f64| {
        move |u: [f64; 3]| {
            let (r, th) = (r0 + (r1 - r0) * u[0], std::f64::consts::FRAC_PI_2 * u[1]);
            [r * th.cos(), r * th.sin(), t * u[2]]
        }
    };
    for (nr, nt) in [(3usize, 8usize), (6, 16)] {
        let mut fc = Fc::default();
        let shaft = fc.block([nr, nt, 1], quarter(a, b));
        let hub = fc.block([nr, nt * 3 / 2 + 1, 1], quarter(b, c));
        let hot = Material { thermal: Some(Thermal { expansion: Some(Directional::Isotropic(alpha)), reference_temperature: 0.0, ..Thermal::default() }), ..elastic(e, nu) };
        fc.mesh(vec![hot, elastic(e, nu)], static_nl());
        let rad = |p: P| (p[0] * p[0] + p[1] * p[1]).sqrt();
        fc.faces("shaft_out", shaft, |p| (rad(p) - b).abs() < 1e-9);
        fc.faces("hub_in", hub, |p| (rad(p) - b).abs() < 1e-9);
        fc.m.add_contact("fit", Contact::new(ContactSurfaces::Pair { main: "hub_in".into(), secondary: "shaft_out".into() })).unwrap();
        fc.bc("plane", None, |_| true, [None, None, Some(0.0)]);
        fc.bc("symx", None, |p| p[0].abs() < 1e-9, [Some(0.0), None, None]);
        fc.bc("symy", None, |p| p[1].abs() < 1e-9, [None, Some(0.0), None]);
        fc.temperature(shaft, dt);
        let r = fieldcraft_solver::solve_nonlinear(&fc.m, Some(STEP), &Limits::default()).unwrap();
        // exact
        let (lam, mu) = (e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)));
        let lame = |r1: f64, r2: f64, p1: f64, p2: f64, dt: f64| {
            let k = (3.0 * lam + 2.0 * mu) * alpha * dt;
            let bb = (p1 - p2) / (2.0 * mu * (1.0 / (r1 * r1) - 1.0 / (r2 * r2)));
            let aa = (-p1 + k + 2.0 * mu * bb / (r1 * r1)) / (2.0 * (lam + mu));
            move |r: f64| aa * r + bb / r
        };
        let gap = |p: f64| lame(a, b, 0.0, p, dt)(b) - lame(b, c, p, 0.0, 0.0)(b);
        let p = -gap(0.0) / (gap(1.0) - gap(0.0));
        let (u_b, u_c) = (lame(b, c, p, 0.0, 0.0)(b), lame(b, c, p, 0.0, 0.0)(c));
        let radial = |blk: usize, at: f64| {
            let ls = fc.nodes(Some(blk), |q| (rad(q) - at).abs() < 1e-9);
            ls.iter().map(|&l| {
                let (x, u) = (fc.x[l as usize - 1], fc.at(&r, l));
                (x[0] * u[0] + x[1] * u[1]) / rad(x)
            }).collect::<Vec<f64>>()
        };
        let span = |v: &[f64]| (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(f64::MIN, f64::max));
        let (out_lo, out_hi) = span(&radial(hub, c));
        let (s_lo, s_hi) = span(&radial(shaft, b));
        let (h_lo, h_hi) = span(&radial(hub, b));
        let err = |v: f64, w: f64| 100.0 * (v / w - 1.0);
        println!(
            "shrink fit {nr}x{nt}: exact p {p:.2} MPa, u(b) {u_b:.5}, u(c) {u_c:.5} | hub outside {out_lo:.5}..{out_hi:.5} ({:+.2}%..{:+.2}%) | interface shaft {s_lo:.5}..{s_hi:.5}, hub {h_lo:.5}..{h_hi:.5} ({:+.2}%..{:+.2}%)",
            err(out_lo, u_c),
            err(out_hi, u_c),
            err(h_lo.min(s_lo), u_b),
            err(h_hi.max(s_hi), u_b)
        );
        if nr == 6 {
            assert!(err(out_lo, u_c).abs() < 1.0 && err(out_hi, u_c).abs() < 1.0);
        }
    }
}

/// Orthotropic elasticity, by engineering constants: a block given a general linear
/// displacement on its boundary (stretch along each axis and shear in each plane) must carry the
/// one uniform stress C eps at every point, C from the nine constants.
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_orthotropic_patch_test() {
    let (ee, nu, g) = ([2400.0, 1800.0, 1100.0], [0.38, 0.33, 0.30], [800.0, 450.0, 380.0]);
    let mut fc = Fc::default();
    fc.block([2, 2, 2], |u| [10.0 * u[0], 7.0 * u[1], 5.0 * u[2]]);
    fc.mesh(vec![Material { elastic: Some(Elastic::EngineeringConstants { young: ee, poisson: nu, shear: g }), ..Material::default() }], Procedure::Static {});
    // eps xx, yy, zz and engineering shears xy, xz, yz
    let (e1, e2, e3, gxy, gxz, gyz) = (1e-3, -4e-4, 6e-4, 8e-4, -5e-4, 3e-4);
    let field = move |p: P| [e1 * p[0] + gxy * p[1] + gxz * p[2], e2 * p[1] + gyz * p[2], e3 * p[2]];
    let boundary = |p: P| p[0].abs() < 1e-9 || (p[0] - 10.0).abs() < 1e-9 || p[1].abs() < 1e-9 || (p[1] - 7.0).abs() < 1e-9 || p[2].abs() < 1e-9 || (p[2] - 5.0).abs() < 1e-9;
    fc.bc_field("u", boundary, field);
    let r = fieldcraft_solver::solve_static(&fc.m, Some(STEP), &Limits::default()).unwrap();
    // compliance of the normals, inverted
    let s = [[1.0 / ee[0], -nu[0] / ee[0], -nu[1] / ee[0]], [-nu[0] / ee[0], 1.0 / ee[1], -nu[2] / ee[1]], [-nu[1] / ee[0], -nu[2] / ee[1], 1.0 / ee[2]]];
    let det = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1]) - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0]) + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
    let cof = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        s[r0][c0] * s[r1][c1] - s[r0][c1] * s[r1][c0]
    };
    let cmat: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
    let eps = [e1, e2, e3];
    let mut want = [0.0; 6];
    for i in 0..3 {
        want[i] = (0..3).map(|j| cmat[i][j] * eps[j]).sum();
    }
    // FieldCraft's order: xx, yy, zz, xy, xz, yz
    want[3] = g[0] * gxy;
    want[4] = g[1] * gxz;
    want[5] = g[2] * gyz;
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut worst: f64 = 0.0;
    for es in &r.elements {
        for p in &es.points {
            for k in 0..6 {
                worst = worst.max((p.stress[k] - want[k]).abs() / scale);
            }
        }
    }
    println!("orthotropic patch: exact stress {want:.4?} MPa; worst point apart {:.2e} of the largest", worst);
    assert!(worst < 1e-8);
}

/// Von Mises plasticity, bilinear isotropic hardening: a bar stretched past yield, its sides
/// free, carries sigma = sy + E H / (E + H) (eps - sy / E) exactly (uniaxial stress).
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_plastic_bar() {
    let (l, w, h) = (40.0, 6.0, 4.0);
    let (e, nu, sy, hm) = (70_000.0, 0.33, 250.0, 7_000.0);
    for strain in [0.002, 0.01, 0.05] {
        let mut fc = Fc::default();
        fc.block([6, 2, 2], |u| [l * u[0], w * u[1], h * u[2]]);
        let mat = Material { plastic: Some(Plastic::Bilinear { yield_stress: sy, hardening_modulus: hm, hardening: Default::default() }), ..elastic(e, nu) };
        fc.mesh(vec![mat], static_nl());
        fc.bc("x0", None, |p| p[0].abs() < 1e-9, [Some(0.0), None, None]);
        fc.bc("pull", None, |p| (p[0] - l).abs() < 1e-9, [Some(strain * l), None, None]);
        fc.bc("o", None, |p| p[0].abs() < 1e-9 && p[1].abs() < 1e-9 && p[2].abs() < 1e-9, [None, Some(0.0), Some(0.0)]);
        fc.bc("oy", None, |p| p[0].abs() < 1e-9 && (p[1] - w).abs() < 1e-9 && p[2].abs() < 1e-9, [None, None, Some(0.0)]);
        let r = fieldcraft_solver::solve_nonlinear(&fc.m, Some(STEP), &Limits::default()).unwrap();
        let pulled = fc.nodes(None, |p| (p[0] - l).abs() < 1e-9);
        let force: f64 = pulled.iter().map(|lb| r.reaction[r.nodes.binary_search(lb).unwrap()][0]).sum();
        let sigma = force / (w * h);
        let exact = if strain * e <= sy { strain * e } else { sy + e * hm / (e + hm) * (strain - sy / e) };
        println!("plastic bar at strain {strain}: stress {sigma:.3} MPa, exact {exact:.3} ({:+.4}%)", 100.0 * (sigma / exact - 1.0));
        assert!((sigma / exact - 1.0).abs() < 1e-4);
    }
}

/// Coulomb friction: a block pressed onto another and dragged across it. Dragged a little, it
/// sticks (the sideways force under mu N); dragged far, it slides, and the sideways force is
/// mu N exactly. Pressed and then pulled up, it lifts off: no force at all.
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_friction_and_lift_off() {
    let mu = 0.3;
    for (slide, press, what) in [(1e-4, -0.01, "stick"), (0.5, -0.01, "slide"), (0.0, 0.01, "lift-off")] {
        let mut fc = Fc::default();
        let base = fc.block([4, 4, 2], |u| [10.0 * u[0], 10.0 * u[1], 5.0 * u[2]]);
        let top = fc.block([3, 3, 2], |u| [2.0 + 6.0 * u[0], 2.0 + 6.0 * u[1], 5.0 + 5.0 * u[2]]);
        // line search: without it Newton does not start on this layout (two layers, an inset block)
        fc.mesh(vec![elastic(1000.0, 0.3), elastic(1000.0, 0.3)], Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, line_search: true, ..NonlinearStatic::default() }));
        fc.faces("floor", base, |p| (p[2] - 5.0).abs() < 1e-9);
        fc.faces("sole", top, |p| (p[2] - 5.0).abs() < 1e-9);
        fc.m.add_contact("rub", Contact { friction: Friction::coulomb(mu), ..Contact::new(ContactSurfaces::Pair { main: "floor".into(), secondary: "sole".into() }) }).unwrap();
        fc.bc("ground", Some(base), |p| p[2].abs() < 1e-9, [Some(0.0), Some(0.0), Some(0.0)]);
        // pressed (or pulled) first; then, in a step that continues from it, dragged as well
        fc.bc("drive", Some(top), |p| (p[2] - 10.0).abs() < 1e-9, [Some(0.0), Some(0.0), Some(press)]);
        let drag = Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, line_search: true, continues_from: Some(STEP.into()), ..NonlinearStatic::default() });
        fc.m.add_step(Step::new("drag", drag), None).unwrap();
        let held: Vec<u32> = fc.nodes(Some(top), |p| (p[2] - 10.0).abs() < 1e-9);
        fc.m.add_set("drive2", Set { nodes: held, ..Set::default() }).unwrap();
        fc.m.add_boundary_condition("drive2", BoundaryCondition::Displacement { target: Target::Set("drive2".into()), values: [Some(slide), Some(0.0), Some(press), None, None, None] }).unwrap();
        fc.m.set_boundary_condition_active("drag", "drive2", true).unwrap();
        fc.m.set_boundary_condition_active("drag", "ground", true).unwrap();
        let r = fieldcraft_solver::solve_nonlinear(&fc.m, Some("drag"), &Limits::default());
        let r = match r {
            Ok(r) => r,
            Err(e) => {
                println!("friction {what}: FieldCraft refused: {e}");
                panic!("{e}");
            }
        };
        let driven = fc.nodes(Some(top), |p| (p[2] - 10.0).abs() < 1e-9);
        let sum = |c: usize| -> f64 { driven.iter().map(|l| r.reaction[r.nodes.binary_search(l).unwrap()][c]).sum() };
        let (t, n) = (sum(0), sum(2));
        let gap: f64 = fc.nodes(Some(top), |p| (p[2] - 5.0).abs() < 1e-9).iter().map(|&l| fc.at(&r, l)[2]).fold(f64::MAX, f64::min);
        println!("friction {what}: normal {n:+.4} N, sideways {t:+.4} N, ratio {:.4} (mu {mu}); sole's lowest lift {gap:+.5} mm", (t / n).abs());
        match what {
            "stick" => assert!((t / n).abs() < mu * 0.99),
            "slide" => assert!(((t / n).abs() / mu - 1.0).abs() < 1e-3),
            _ => assert!(n.abs() < 1e-9 && t.abs() < 1e-9),
        }
    }
}


/// Dynamics on a steel bar held at one end, pushed along its length at the other (no Poisson
/// effect, sides held: one-dimensional waves at c = sqrt(E / rho), exactly). Steady vibration:
/// the tip amplitude F tan(kL) / (E A k), k = omega / c, below and above the first resonance.
/// A sudden force: the tip moves as a triangle wave, out to 2 F L / (E A) at t = 2L/c and back
/// at 4L/c (d'Alembert).
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_dynamics_of_a_bar() {
    let (l, w, e, rho, f): (f64, f64, f64, f64, f64) = (100.0, 5.0, 200_000.0, 7.85e-9, 1000.0);
    let c = (e / rho).sqrt();
    let (ea, stat) = (e * w * w, f * l / (e * w * w));
    let bar = |n: usize, procedure: Procedure| {
        let mut fc = Fc::default();
        fc.block([n, 1, 1], |u| [l * u[0], w * u[1], w * u[2]]);
        // the step after the set its history names
        fc.mesh(vec![Material { density: Some(rho), ..elastic(e, 0.0) }], Procedure::Static {});
        let tip = fc.nodes(None, |p| (p[0] - l).abs() < 1e-9);
        fc.m.add_set("tip", Set { nodes: tip.clone(), ..Set::default() }).unwrap();
        fc.m.replace_step(Step::new(STEP, procedure)).unwrap();
        fc.bc("root", None, |p| p[0].abs() < 1e-9, [Some(0.0), None, None]);
        fc.bc("sides", None, |_| true, [None, Some(0.0), Some(0.0)]);
        // a uniform traction (a pressure pulling outwards), consistent on the quadratic faces
        fc.faces("end", 0, |p| (p[0] - l).abs() < 1e-9);
        fc.m.add_load("push", Load::Pressure { set: "end".into(), magnitude: -f / (w * w) }).unwrap();
        fc.m.set_load_active(STEP, "push", true).unwrap();
        (fc, tip)
    };
    // steady vibration, 1 to 21 kHz (first resonance c / 4L)
    println!("bar: first resonance {:.0} Hz (exact)", c / (4.0 * l));
    for n in [20, 40] {
        let (fc, tip) = bar(n, Procedure::Harmonic(Harmonic::new(1000.0, 21000.0, 21)));
        let r = fieldcraft_solver::solve_harmonic(&fc.m, Some(STEP), &Default::default(), &Limits::default()).unwrap();
        let mut worst: f64 = 0.0;
        let mut line = String::new();
        for fr in &r.frames {
            let k = 2.0 * std::f64::consts::PI * fr.frequency / c;
            let exact = f / (ea * k) * (k * l).tan();
            let got: f64 = tip.iter().map(|lb| fr.displacement[r.nodes.binary_search(lb).unwrap()][0]).sum::<f64>() / tip.len() as f64;
            let err = 100.0 * (got / exact - 1.0);
            if (fr.frequency - c / (4.0 * l)).abs() > 1500.0 {
                worst = worst.max(err.abs());
            }
            if [3000.0, 8000.0, 11000.0, 14000.0, 20000.0].iter().any(|v| (fr.frequency - v).abs() < 1.0) {
                line += &format!(" {:.0} Hz {got:+.3e} ({err:+.2}%)", fr.frequency);
            }
        }
        println!("harmonic, {n} cells:{line}; worst away from resonance {worst:.2}%");
        if n == 40 {
            assert!(worst < 1.0);
        }
    }
    // a sudden force
    let t_wave = l / c;
    for steps in [100usize, 400] {
        let dt = t_wave / steps as f64;
        let id = ImplicitDynamic { history_nodes: Some("tip".into()), history_interval: Some(dt), ..ImplicitDynamic::new(4.0 * t_wave, dt) };
        let (fc, tip) = bar(40, Procedure::ImplicitDynamic(id));
        let r = fieldcraft_solver::solve_implicit_dynamic(&fc.m, Some(STEP), &Default::default(), &Limits::default()).unwrap();
        let h = &r.history;
        let idx: Vec<usize> = tip.iter().map(|lb| h.nodes.binary_search(lb).unwrap()).collect();
        let mean = |s: usize| idx.iter().map(|&i| h.displacement[s][i][0]).sum::<f64>() / idx.len() as f64;
        let exact = |t: f64| {
            let q = (t / t_wave) % 4.0;
            stat * if q <= 2.0 { q } else { 4.0 - q }
        };
        let (mut peak, mut at, mut rms, mut ex2) = (0.0f64, 0.0, 0.0, 0.0);
        for (s, &t) in h.time.iter().enumerate() {
            let u = mean(s);
            if u > peak {
                peak = u;
                at = t;
            }
            rms += (u - exact(t)).powi(2);
            ex2 += exact(t).powi(2);
        }
        println!(
            "sudden force, {steps} increments per wave transit: peak {:.4} x static at {:.3} L/c (exact 2 at 2); departure from the exact history {:.1}% (rms)",
            peak / stat,
            at / t_wave,
            100.0 * (rms / ex2).sqrt()
        );
        if steps == 400 {
            assert!((peak / stat - 2.0).abs() < 0.02 && (rms / ex2).sqrt() < 0.01);
        }
    }
}

/// mechfaber-fem's own printed-layer stiffness (assembly::layered_tensor: transversely isotropic, any
/// print direction) against FieldCraft's orthotropic material, which takes its axes from the
/// model's (the layers across Z): the same strain, turned so Z goes along the print direction d,
/// must give FieldCraft's stress turned the same way.
#[test]
#[ignore = "validation: cargo test --release -p mechfaber-fem fcvalid -- --ignored --nocapture"]
fn fcvalid_fem_layers_against_fieldcraft_orthotropic() {
    let (e, nu, ez, gz) = (2000.0, 0.35, 900.0, 300.0);
    let g12 = e / (2.0 * (1.0 + nu));
    let mut fc = Fc::default();
    fc.block([1, 1, 1], |u| [4.0 * u[0], 3.0 * u[1], 2.0 * u[2]]);
    fc.mesh(vec![Material { elastic: Some(Elastic::EngineeringConstants { young: [e, e, ez], poisson: [nu, nu, nu], shear: [g12, gz, gz] }), ..Material::default() }], Procedure::Static {});
    let gu = [[1e-3, 4e-4, -2e-4], [1e-4, -7e-4, 3e-4], [5e-4, 2e-4, 9e-4]];
    let field = move |p: P| std::array::from_fn(|i| (0..3).map(|j| gu[i][j] * p[j]).sum());
    fc.bc_field("u", |p| p[0].abs() < 1e-9 || (p[0] - 4.0).abs() < 1e-9 || p[1].abs() < 1e-9 || (p[1] - 3.0).abs() < 1e-9 || p[2].abs() < 1e-9 || (p[2] - 2.0).abs() < 1e-9, field);
    let r = fieldcraft_solver::solve_static(&fc.m, Some(STEP), &Limits::default()).unwrap();
    let sfc = r.elements[0].points[0].stress; // xx yy zz xy xz yz
    let sig_fc = [[sfc[0], sfc[3], sfc[4]], [sfc[3], sfc[1], sfc[5]], [sfc[4], sfc[5], sfc[2]]];
    let mut worst: f64 = 0.0;
    for d in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.48, 0.6, 0.64], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]] {
        // R: columns a, b, d (right-handed), so R maps Z to d
        let far = if d[0] < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let cr = |a: P, b: P| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let mut a = cr(far, d);
        let la = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        a = a.map(|v| v / la);
        let b = cr(d, a);
        let rm = |i: usize, j: usize| [a, b, d][j][i];
        let turn = |m: [[f64; 3]; 3]| -> [[f64; 3]; 3] { std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| (0..3).map(|l| rm(i, k) * m[k][l] * rm(j, l)).sum::<f64>()).sum())) };
        let gu_t = turn(gu);
        let ct = crate::assembly::layered_tensor(e, nu, ez, gz, d).unwrap();
        let s = crate::assembly::stress_of(0.0, 0.0, Some(&ct), &gu_t);
        let want = turn(sig_fc);
        let got = [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]];
        let scale = sfc.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((got[i][j] - want[i][j]).abs() / scale);
            }
        }
    }
    println!("mechfaber-fem's layered stiffness against FieldCraft's orthotropic, five print directions: worst {worst:.1e} of the largest stress");
    assert!(worst < 1e-9);
}
