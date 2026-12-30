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

//! fc-bench: run fieldcraft's tet mesher + linear static solver on the same problem
//! the earlier solver's job poses, and report comparable numbers.
//!
//!   fc-bench <case.json> <result.json>
//!
//! case.json:
//!   { "surface": "<surface.json: {positions:[[x,y,z]..], triangles:[[a,b,c]..], tri_face:[..]}>",
//!     "size_mm": 4, "e_mpa": 2100, "nu": 0.38, "threads": 0, "local_refine": true,
//!     "supports": [ {"near":[x,y,z],"radius_mm":r} | {"box_min":[..],"box_max":[..]} ],
//!     "loads":    [ region + "force_n":[fx,fy,fz] ],
//!     "probes":   [ {"name":"tip","at":[x,y,z]} ] }
//!
//! Posed as the earlier solver poses it: supports clamp every boundary node (corners and mid-edges)
//! inside the region; a load is its total force spread over the boundary faces inside the region
//! by consistent area weights (a uniform traction); quadratic tetrahedra; elements in each patch
//! at most a third of its size (0.25 mm at least) when local_refine is set.

use std::time::Instant;

use fieldcraft_mesh::cdt::{CdtOptions, tetrahedralize};
use fieldcraft_mesh::size::{LocalSize, Region as MRegion};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::canonical::CanonicalSoup;
use fieldcraft_mesh::tet::{Order, QualityOptions, quality_mesh};
use fieldcraft_model::{
    BoundaryCondition, Distribution, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set,
    Step, Target,
};
use fieldcraft_solver::{Limits, solve_static};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Surface {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    #[serde(default)]
    tri_face: Vec<u32>,
}

#[derive(Deserialize, Clone)]
struct Region {
    near: Option<[f64; 3]>,
    radius_mm: Option<f64>,
    box_min: Option<[f64; 3]>,
    box_max: Option<[f64; 3]>,
    force_n: Option<[f64; 3]>,
}

impl Region {
    fn is_box(&self) -> bool {
        self.box_min.is_some() && self.box_max.is_some()
    }
    fn distance(&self, p: [f64; 3]) -> f64 {
        if self.is_box() {
            let (lo, hi) = (self.box_min.unwrap(), self.box_max.unwrap());
            let mut s = 0.0;
            for k in 0..3 {
                let d = (lo[k] - p[k]).max(0.0).max(p[k] - hi[k]);
                s += d * d;
            }
            s.sqrt()
        } else {
            let c = self.near.unwrap_or([0.0; 3]);
            let r = self.radius_mm.unwrap_or(5.0);
            (dist(p, c) - r).max(0.0)
        }
    }
    fn contains(&self, p: [f64; 3]) -> bool {
        // the same tolerance on both: a point on the boundary of the region is in it
        self.distance(p) <= 1e-9
    }
    fn patch_size(&self) -> f64 {
        if self.is_box() {
            let (lo, hi) = (self.box_min.unwrap(), self.box_max.unwrap());
            let mut e = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            e.sort_by(|a, b| a.partial_cmp(b).unwrap());
            0.5 * e[1]
        } else {
            self.radius_mm.unwrap_or(5.0)
        }
    }
    fn mesh_region(&self) -> MRegion {
        if self.is_box() {
            MRegion::Box { lo: self.box_min.unwrap(), hi: self.box_max.unwrap() }
        } else {
            MRegion::Sphere { center: self.near.unwrap_or([0.0; 3]), radius: self.radius_mm.unwrap_or(5.0) }
        }
    }
}

#[derive(Deserialize)]
struct Probe {
    name: String,
    at: [f64; 3],
}

#[derive(Deserialize)]
struct Case {
    surface: String,
    size_mm: f64,
    e_mpa: f64,
    #[serde(default = "nu")]
    nu: f64,
    #[serde(default)]
    threads: usize,
    #[serde(default = "yes")]
    local_refine: bool,
    supports: Vec<Region>,
    loads: Vec<Region>,
    #[serde(default)]
    probes: Vec<Probe>,
    #[serde(default)]
    weld_distance: f64,
    /// Memory budget for the factor, MB (0: fieldcraft's default cap of 400M entries).
    #[serde(default)]
    budget_mb: f64,
    /// Run the aggressive improvement schedule (fieldcraft's default).
    #[serde(default = "yes")]
    improve: bool,
    /// Curvature refinement, radians per element (None: fieldcraft's default; 0: off).
    #[serde(default)]
    curvature_angle: Option<f64>,
    /// Elements across a thin wall (None: fieldcraft's default; 0: off).
    #[serde(default)]
    proximity: Option<f64>,
}

fn nu() -> f64 {
    0.3
}
fn yes() -> bool {
    true
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn ms(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e4).round() / 10.0
}

fn run(case: &Case) -> Result<Value, String> {
    let surf: Surface = serde_json::from_str(&std::fs::read_to_string(&case.surface).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let total = Instant::now();

    // ---- mesh
    let t = Instant::now();
    let soup = CanonicalSoup::new(&surf.positions, &surf.triangles, &surf.tri_face).map_err(|e| format!("canonical: {e}"))?;
    let sopt = SurfaceOptions { weld_distance: case.weld_distance, ..SurfaceOptions::default() };
    let boundary = BoundarySurface::new(&soup.positions, &soup.triangles, &soup.tri_face, &sopt).map_err(|e| format!("surface: {e}"))?;
    let ms_surface = ms(t);
    let t = Instant::now();
    let cdt = tetrahedralize(&boundary, &CdtOptions::default()).map_err(|e| format!("cdt: {e}"))?;
    let ms_cdt = ms(t);
    let t = Instant::now();
    let mut locals = Vec::new();
    if case.local_refine {
        for r in case.supports.iter().chain(&case.loads) {
            let h = (r.patch_size() / 3.0).max(0.25);
            if h < case.size_mm {
                locals.push(LocalSize { region: r.mesh_region(), size: h });
            }
        }
    }
    let defaults = QualityOptions::default();
    let qo = QualityOptions {
        size: Some(case.size_mm),
        curvature_angle: case.curvature_angle.unwrap_or(defaults.curvature_angle),
        proximity: case.proximity.unwrap_or(defaults.proximity),
        order: Order::Quadratic,
        // locals may be finer than the default floor (2% of the global size)
        min_size: (0.25 / case.size_mm).min(fieldcraft_mesh::tet::DEFAULT_MIN_SIZE),
        locals,
        improve: case.improve,
        ..QualityOptions::default()
    };
    let analytic = vec![None; soup.faces.len()];
    let mut q = quality_mesh(&boundary, &cdt, soup.analytic(&analytic), &qo).map_err(|e| format!("quality: {e}"))?;
    soup.restore_tags(&mut q);
    let ms_quality = ms(t);
    let ms_mesh = ms_surface + ms_cdt + ms_quality;

    // ---- model
    let t = Instant::now();
    let mut model = Model::default();
    for (i, p) in q.points.iter().enumerate() {
        model.set_node(i as u32 + 1, *p).map_err(|e| e.to_string())?;
    }
    for (i, el) in q.elements.iter().enumerate() {
        model.set_element(i as u32 + 1, q.kind, el.iter().map(|&n| n + 1).collect()).map_err(|e| e.to_string())?;
    }
    let all: Vec<u32> = (1..=q.elements.len() as u32).collect();
    model.add_set("all", Set { elements: all, ..Set::default() }).map_err(|e| e.to_string())?;
    model.add_material("mat", Material { elastic: Some(Elastic::Isotropic { young: case.e_mpa, poisson: case.nu }), ..Material::default() }).map_err(|e| e.to_string())?;
    model
        .add_section("solid", Section { set: "all".into(), material: "mat".into(), kind: SectionKind::Solid {}, formulation: Formulation::default(), reference_point: None })
        .map_err(|e| e.to_string())?;
    model.add_step(Step::new("Static", Procedure::Static {}), None).map_err(|e| e.to_string())?;

    // boundary faces: (element label, face number, its 6 node indices (0-based), area)
    let face_tab = ElementKind::Tet10.faces();
    let mut bfaces: Vec<(u32, u8, Vec<u32>, f64, [f64; 3])> = Vec::with_capacity(q.boundary.len());
    for f in &q.boundary {
        let Some(n) = f.element_face() else { continue };
        let el = &q.elements[f.tet as usize];
        let nodes: Vec<u32> = face_tab[usize::from(n) - 1].iter().map(|&k| el[k]).collect();
        let (a, b, c) = (q.points[nodes[0] as usize], q.points[nodes[1] as usize], q.points[nodes[2] as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        bfaces.push((f.tet + 1, n, nodes, area, cen));
    }
    let mut on_boundary = vec![false; q.points.len()];
    for f in &bfaces {
        for &n in &f.2 {
            on_boundary[n as usize] = true;
        }
    }

    let mut fixed_dofs = 0usize;
    for (i, r) in case.supports.iter().enumerate() {
        let nodes: Vec<u32> = (0..q.points.len()).filter(|&k| on_boundary[k] && r.contains(q.points[k])).map(|k| k as u32 + 1).collect();
        if nodes.is_empty() {
            return Err(format!("support {i} selects no surface"));
        }
        fixed_dofs += 3 * nodes.len();
        let name = format!("support{i}");
        model.add_set(&name, Set { nodes, ..Set::default() }).map_err(|e| e.to_string())?;
        model.add_boundary_condition(&name, BoundaryCondition::Fixed { target: Target::Set(name.clone()) }).map_err(|e| e.to_string())?;
        model.set_boundary_condition_active("Static", &name, true).map_err(|e| e.to_string())?;
    }
    // load faces, kept for the work of the loads
    let mut load_faces: Vec<(Vec<usize>, f64, [f64; 3])> = Vec::new();
    let mut fsum = 0.0;
    for (i, r) in case.loads.iter().enumerate() {
        let force = r.force_n.unwrap_or([0.0; 3]);
        let sel: Vec<usize> = (0..bfaces.len()).filter(|&k| r.contains(bfaces[k].4)).collect();
        if sel.is_empty() {
            return Err(format!("load {i} selects no surface"));
        }
        let area: f64 = sel.iter().map(|&k| bfaces[k].3).sum();
        fsum += (force[0] * force[0] + force[1] * force[1] + force[2] * force[2]).sqrt();
        load_faces.push((sel.clone(), area, force));
        let faces: Vec<ElementFace> = sel.iter().map(|&k| ElementFace { element: bfaces[k].0, face: bfaces[k].1 }).collect();
        let name = format!("load{i}");
        model.add_set(&name, Set { faces, ..Set::default() }).map_err(|e| e.to_string())?;
        model
            .add_load(&name, Load::Force { target: Target::Set(name.clone()), vector: force, distribution: Distribution::Total })
            .map_err(|e| e.to_string())?;
        model.set_load_active("Static", &name, true).map_err(|e| e.to_string())?;
    }
    let ms_model = ms(t);

    // ---- solve
    let t = Instant::now();
    let threads = if case.threads == 0 { fieldcraft_parallel::default_threads() } else { case.threads };
    let mut limits = Limits::default();
    if case.budget_mb > 0.0 {
        // 8 bytes a factor value, plus about as much again for indices and workspace
        limits.max_factor_entries = (case.budget_mb * 1048576.0 / 16.0) as usize;
    }
    let r = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some("Static"), &limits)).map_err(|e| format!("solve: {e}"))?;
    let ms_solve = ms(t);

    // ---- results
    let idx = |label: u32| label as usize - 1;
    let mut umax = 0.0f64;
    let mut uat = [0.0; 3];
    let mut disp = vec![[0.0; 3]; q.points.len()];
    for (k, &l) in r.nodes.iter().enumerate() {
        let u = r.displacement[k];
        disp[idx(l)] = u;
        let m = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if m > umax {
            umax = m;
            uat = q.points[idx(l)];
        }
    }
    // work of the loads: for a flat 6-node triangle the consistent weights are 0 at the corners
    // and A/3 at each mid-edge node
    let mut work = 0.0;
    for (sel, area, force) in &load_faces {
        let tr = [force[0] / area, force[1] / area, force[2] / area];
        for &k in sel {
            let f = &bfaces[k];
            for &n in &f.2[3..6] {
                let u = disp[n as usize];
                work += f.3 / 3.0 * (tr[0] * u[0] + tr[1] * u[1] + tr[2] * u[2]);
            }
        }
    }
    // von Mises: the nodal average; the body's peak leaves out a band round each patch, as
    // the earlier solver's does (half the patch size, 1..3 mm, at least one element)
    let regions: Vec<&Region> = case.supports.iter().chain(&case.loads).collect();
    let (mut vraw, mut vbody) = (0.0f64, 0.0f64);
    let (mut vraw_at, mut vbody_at) = ([0.0; 3], [0.0; 3]);
    for (k, &l) in r.nodes.iter().enumerate() {
        let p = q.points[idx(l)];
        let v = r.von_mises[k];
        if v > vraw {
            vraw = v;
            vraw_at = p;
        }
        let near_patch = regions.iter().any(|g| g.distance(p) < (0.5 * g.patch_size()).clamp(1.0, 3.0).max(case.size_mm));
        if !near_patch && v > vbody {
            vbody = v;
            vbody_at = p;
        }
    }
    let probes: Vec<Value> = case
        .probes
        .iter()
        .map(|pr| {
            let (k, _) = q.points.iter().enumerate().map(|(k, p)| (k, dist(*p, pr.at))).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
            json!({"name": pr.name, "node_at": q.points[k], "displacement_mm": disp[k]})
        })
        .collect();

    let rep = &q.report;
    Ok(json!({
        "ok": true,
        "nodes": q.points.len(),
        "elements": q.elements.len(),
        "dofs": r.stats.dofs,
        "equations": r.stats.equations,
        "factor_entries": r.stats.factor_entries,
        "fixed_dofs": fixed_dofs,
        "threads": threads,
        "max_displacement_mm": umax,
        "max_displacement_at_mm": uat,
        "max_von_mises_mpa": vbody,
        "max_von_mises_at_mm": vbody_at,
        "max_von_mises_raw_mpa": vraw,
        "max_von_mises_raw_at_mm": vraw_at,
        "load_displacement_mm": if fsum > 0.0 { work / fsum } else { 0.0 },
        "applied_total": r.applied_total,
        "reaction_total": r.reaction_total,
        "probes": probes,
        "mesh": {
            "size": rep.size, "volume": rep.volume, "boundary_volume": rep.boundary_volume,
            "min_dihedral_deg": rep.output.min_dihedral, "max_dihedral_deg": rep.output.max_dihedral,
            "straightened": rep.straightened, "unsnapped": rep.unsnapped, "stopped": rep.stopped,
            "input_triangles": surf.triangles.len(),
        },
        "timings_ms": {
            "surface": ms_surface, "cdt": ms_cdt, "quality": ms_quality, "mesh": ms_mesh,
            "model": ms_model, "solve": ms_solve, "total": ms(total),
        },
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: fc-bench <case.json> <result.json>");
        std::process::exit(2);
    }
    let out = match std::fs::read_to_string(&args[1]).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str::<Case>(&s).map_err(|e| e.to_string())) {
        Ok(case) => run(&case).unwrap_or_else(|e| json!({"ok": false, "error": e})),
        Err(e) => json!({"ok": false, "error": format!("case: {e}")}),
    };
    std::fs::write(&args[2], serde_json::to_string_pretty(&out).unwrap()).unwrap();
}
