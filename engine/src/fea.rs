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

//! op "fea": linear static elasticity on quadratic tetrahedra, with natural frequencies,
//! buckling, bolts and pins, a print's layers and infill, probes, and the stress and mesh
//! checks - the earlier solver's fea.cpp, ported rule for rule onto FieldCraft's mesh and faer.
//!
//! Posed so the answer converges to the physics rather than to the mesh: supports clamp the
//! surface NODES in their region, loads are a traction over the region's own area. The peak that
//! decides the safety factor is the BODY's (a band of half the patch's size round each support
//! and load is left out, 1..3 mm; St Venant), and it is CHECKED: meshed again finer round the
//! highest spots until it holds, or named SINGULAR at the corner radius a print really has.
//!
//! A uniform change of temperature: `temperature_change_c` with the material's `expansion_per_c`
//! (1/K): the free thermal strain on every axis, stressing the part where its supports stop it
//! (closed form in validation/run.py: free expansion and a bar held at both ends, exact).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use fieldcraft_mesh::size::LocalSize;
use fieldcraft_model::ElementKind;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::assembly::{self, LowerCsc, Material};
use crate::infill::{Infill, Skin};
use crate::linsolve::{self, Direct, Solver};
use crate::mesh::{self, Meshing, TetMesh};
use crate::quad::{self, P};
use crate::region::{Region, fmt};
use crate::surface::FeaSurface;
use crate::{Refusal, eigen, heap, round_to, v3};

// ------------------------------------------------------------------ the job

#[derive(Clone)]
pub struct Job {
    pub j: Value,
    pub size_mm: f64,
    pub budget_mb: f64,
    pub threads: usize,
    pub surfaces: Arc<Vec<FeaSurface>>,
    pub how: Meshing,
    /// Where the mesh is finer besides: (centre, radius, size), from whoever poses the job.
    pub finer: Vec<(P, f64, f64)>,
    /// The meshes made so far, where one job solves the same body again under other loads; None: each is made when asked for.
    pub meshes: Option<Arc<MeshStore>>,
}

/// The meshes of one body in one job, by the spots they are refined at. The mesher gives the same
/// mesh for the same request, so a kept one changes no answer; it is most of a check's time.
#[derive(Default)]
pub struct MeshStore {
    kept: std::sync::Mutex<Vec<(Vec<[u64; 5]>, Arc<TetMesh>)>>,
    made: std::sync::atomic::AtomicUsize,
    reused: std::sync::atomic::AtomicUsize,
    /// The last mesh's mass and factorised stiffness, while more loads are to be solved on it
    /// : neither depends on the loads. One at a time: a factor is most of a job's memory.
    solver: std::sync::Mutex<Option<Factored>>,
    keep: std::sync::atomic::AtomicBool,
    factored: std::sync::atomic::AtomicUsize,
}

/// A mesh's mass matrix and the factor of its stiffness under the 3-2-1 hold.
#[derive(Clone)]
pub struct Factored {
    pub mesh: Arc<TetMesh>,
    pub mass: Arc<crate::assembly::LowerCsc>,
    pub factor: Arc<crate::linsolve::Direct>,
}

impl MeshStore {
    /// The most elements kept over all meshes: past it the one unused longest goes.
    const ROOM: usize = 5_000_000;

    /// What tells a mesh from another: the spots it is refined at, to the last bit.
    pub fn key(fine: &[FineSpot]) -> Vec<[u64; 5]> {
        fine.iter().map(|f| [f.c[0], f.c[1], f.c[2], f.r, f.h].map(f64::to_bits)).collect()
    }

    /// The mesh refined at `fine`, and the ms it took (0: it was kept).
    pub fn mesh(&self, job: &Job, fine: &[FineSpot]) -> Result<(Arc<TetMesh>, f64), Refusal> {
        use std::sync::atomic::Ordering::Relaxed;
        let key = Self::key(fine);
        let mut kept = self.kept.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(k) = kept.iter().position(|q| q.0 == key) {
            crate::watch::stage("solving")?;
            let e = kept.remove(k);
            let m = e.1.clone();
            kept.push(e);
            self.reused.fetch_add(1, Relaxed);
            return Ok((m, 0.0));
        }
        let (m, t) = mesh_for(job, fine)?;
        let m = Arc::new(m);
        self.made.fetch_add(1, Relaxed);
        kept.push((key, m.clone()));
        while kept.len() > 1 && kept.iter().map(|q| q.1.tets.len()).sum::<usize>() > Self::ROOM {
            kept.remove(0);
        }
        Ok((m, t))
    }

    /// Whether the next factorization is kept for the loads after it. What is held already stays for
    /// the solve that comes, and goes after it when nothing more is to follow.
    pub fn keep_factor(&self, keep: bool) {
        self.keep.store(keep, std::sync::atomic::Ordering::Relaxed);
    }

    /// The kept factorization, if it is this very mesh's; any other goes, to make room.
    pub fn factored(&self, mesh: &Arc<TetMesh>) -> Option<Factored> {
        let mut s = self.solver.lock().unwrap_or_else(|p| p.into_inner());
        if !s.as_ref().is_some_and(|f| Arc::ptr_eq(&f.mesh, mesh)) {
            *s = None;
        }
        s.clone()
    }

    /// Take in a factorization just used, where more loads are to come on its mesh; else let go of it.
    pub fn used(&self, f: impl FnOnce() -> Factored) {
        let keep = self.keep.load(std::sync::atomic::Ordering::Relaxed);
        *self.solver.lock().unwrap_or_else(|p| p.into_inner()) = keep.then(f);
    }

    pub fn drop_factor(&self) {
        *self.solver.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    pub fn count_factor(&self) {
        self.factored.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// How many times a stiffness was factorised.
    pub fn factorised(&self) -> usize {
        self.factored.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many meshes were made, and how many times a kept one was used.
    pub fn counts(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.made.load(Relaxed), self.reused.load(Relaxed))
    }
}

#[derive(Clone, Copy)]
pub struct FineSpot {
    pub c: P,
    pub r: f64,
    pub h: f64,
}

/// vm: von Mises. eq: what is judged against the in-plane yield - von Mises, or for a print the
/// stress across its layers divided by the across-layers factor when that is higher. sn, tau:
/// the layer plane's normal and shear stress.
#[derive(Clone, Copy)]
pub struct Sample {
    /// The highest von Mises stress at the four interior points of this sample's element (the
    /// points a stiffness is integrated at): where the mesh resolves the stress it is near `vm`.
    pub inner: f64,
    /// The integration weight of this point (its share of the element's volume, mm³); 0 where the
    /// reading is not an integration point (the infill's skin readings).
    pub w: f64,
    pub vm: f64,
    pub eq: f64,
    pub x: P,
    pub near_bc: bool,
    pub sn: f64,
    pub tau: f64,
    /// The part it lies in, where the parts are meshed apart; 0 otherwise.
    pub part: u16,
}

pub struct Pass {
    pub result: Value,
    pub samples: Vec<Sample>,
    /// The mesh and its displacements, and each load's area: what a piece of the part is held and
    /// loaded by (crate::piece). Of a whole part's pass only.
    pub solved: Option<(TetMesh, Vec<f64>)>,
    pub areas: HashMap<String, f64>,
    /// How far along its axis each bolt's or pin's bore goes.
    pub bores: HashMap<String, (f64, f64)>,
}

fn ms(t: Instant) -> f64 {
    round_to(t.elapsed().as_secs_f64() * 1000.0, 1)
}

fn norm(a: P) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn arr3(v: Option<&Value>) -> Option<P> {
    let a = v?.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
}

pub fn num(j: &Value, k: &str, d: f64) -> f64 {
    j.get(k).and_then(Value::as_f64).unwrap_or(d)
}

pub fn flag(j: &Value, k: &str, d: bool) -> bool {
    j.get(k).and_then(Value::as_bool).unwrap_or(d)
}

/// The outward unit normal of a 6-node boundary face at barycentric `l` (its nodes run
/// counter-clockwise seen from outside).
pub fn tri6_normal(x: &[P; 6], l: [f64; 3]) -> P {
    let [l0, l1, l2] = l;
    let dxi = [-(4.0 * l0 - 1.0), 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), 4.0 * l2, -4.0 * l2];
    let deta = [-(4.0 * l0 - 1.0), 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * l1, 4.0 * (l0 - l2)];
    let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
    for k in 0..6 {
        for c in 0..3 {
            a[c] += dxi[k] * x[k][c];
            b[c] += deta[k] * x[k][c];
        }
    }
    let n = cross(a, b);
    let len = norm(n).max(1e-300);
    [n[0] / len, n[1] / len, n[2] / len]
}

// ------------------------------------------------------------------ layers of a print

/// A printed part is about half as strong across its layers as along them. On the layer plane
/// (normal: print_dir) the traction has a normal part sn and a shear tau; sqrt(max(sn,0)^2 +
/// 3 tau^2) / f is set against the yield. No print_dir: the layers are taken the weak way
/// everywhere (von Mises / f).
#[derive(Clone, Copy)]
pub struct Layers {
    pub on: bool,
    pub known: bool,
    pub f: f64,
    pub n: P,
}

pub fn layers_of(j: &Value) -> Layers {
    layers_from(j.get("material").map(|m| num(m, "across_layers_factor", 1.0)).unwrap_or(1.0), arr3(j.get("print_dir")))
}

fn layers_from(f: f64, dir: Option<P>) -> Layers {
    let mut l = Layers { on: false, known: false, f: 1.0, n: [0.0, 0.0, 1.0] };
    if !(f > 0.0 && f < 1.0) {
        return l;
    }
    l.on = true;
    l.f = f;
    if let Some(d) = dir {
        let len = norm(d);
        if len > 0.0 {
            l.n = [d[0] / len, d[1] / len, d[2] / len];
            l.known = true;
        }
    }
    l
}

/// von Mises, and what is judged: (vm, eq, sn, tau).
fn judge_values(sig: &[[f64; 3]; 3], l: &Layers) -> (f64, f64, f64, f64) {
    let mean = (sig[0][0] + sig[1][1] + sig[2][2]) / 3.0;
    let mut dd = 0.0;
    for p in 0..3 {
        for q in 0..3 {
            let dv = sig[p][q] - if p == q { mean } else { 0.0 };
            dd += dv * dv;
        }
    }
    let vm = (1.5 * dd).sqrt();
    let (mut sn, mut tau, mut eq) = (0.0, 0.0, vm);
    if l.on {
        if l.known {
            let mut t = [0.0; 3];
            for p in 0..3 {
                for q in 0..3 {
                    t[p] += sig[p][q] * l.n[q];
                }
            }
            sn = t[0] * l.n[0] + t[1] * l.n[1] + t[2] * l.n[2];
            let mut s2 = 0.0;
            for k in 0..3 {
                let d = t[k] - sn * l.n[k];
                s2 += d * d;
            }
            tau = s2.sqrt();
            let sp = sn.max(0.0);
            eq = vm.max((sp * sp + 3.0 * tau * tau).sqrt() / l.f);
        } else {
            eq = vm / l.f;
        }
    }
    (vm, eq, sn, tau)
}

// ------------------------------------------------------------------ material

/// What one part is made of: Lamé's two, the density (t/mm³), the yield (MPa), a print's inside and layers.
#[derive(Clone, Copy)]
struct Own {
    lam: f64,
    mu: f64,
    rho: f64,
    y: f64,
    infill: Infill,
    layers: Layers,
}

struct Mat {
    /// Each part's own, where the parts are meshed apart (crate::glue); otherwise the one.
    own: Vec<Own>,
    skins: Vec<Option<Skin>>,
    /// Each node's part, where the parts are meshed apart.
    nodes: Vec<u16>,
}

impl Mat {
    fn core(&self, part: usize, x: P) -> bool {
        self.own[part].infill.on && self.skins[part].as_ref().is_some_and(|s| !s.within(x))
    }
}

impl Material for Mat {
    fn at(&self, x: P) -> (f64, f64, f64) {
        self.at_in(None, x)
    }
    fn varies(&self) -> bool {
        self.own.iter().any(|o| o.infill.on)
    }
    fn whole(&self, t: &[u32; 10], _xe: &[P; 10]) -> Option<usize> {
        self.nodes.get(t[0] as usize).map(|p| *p as usize)
    }
    fn at_in(&self, part: Option<usize>, x: P) -> (f64, f64, f64) {
        let p = part.unwrap_or(0);
        let o = &self.own[p];
        if self.core(p, x) {
            let ek = o.infill.stiffness_ratio();
            (o.lam * ek, o.mu * ek, o.rho * o.infill.fraction)
        } else {
            (o.lam, o.mu, o.rho)
        }
    }
}

/// The parts' names: the job's, or their numbers.
fn part_names(job: &Job) -> Result<Vec<String>, String> {
    let names: Vec<String> = match job.j.get("parts").and_then(Value::as_array) {
        Some(a) => a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
        None => (0..job.surfaces.len()).map(|i| format!("part{i}")).collect(),
    };
    if names.len() != job.surfaces.len() {
        return Err(format!("{} parts named for {} surfaces", names.len(), job.surfaces.len()));
    }
    Ok(names)
}

/// A part's own material where the parts are joined as `joins` and `screws` say: what `materials` gives
/// it, the job's `material` (and `print_dir`) otherwise, figure by figure.
fn own_material(j: &Value, name: &str) -> Result<Own, String> {
    let body = j.get("material").cloned().unwrap_or(json!({}));
    let own = j.get("materials").and_then(Value::as_array).and_then(|a| a.iter().find(|m| m.get("part").and_then(Value::as_str) == Some(name)));
    let pick = |k: &str, or: f64| own.and_then(|m| m.get(k)).and_then(Value::as_f64).unwrap_or(num(&body, k, or));
    let (e, nu, rho, y) = (pick("e_mpa", 0.0), pick("nu", 0.3), pick("density_g_cm3", 0.0), pick("yield_mpa", 0.0));
    if !(e > 0.0 && nu > -1.0 && nu < 0.5 && rho >= 0.0 && y >= 0.0) {
        return Err(format!("part '{name}': its material needs e_mpa > 0 and nu in (-1, 0.5)"));
    }
    let infill = Infill::from(own.and_then(|m| m.get("infill")).filter(|f| f.is_object()).or(body.get("infill")));
    if infill.on && !(infill.fraction > 0.0) {
        return Err(format!("part '{name}', infill: fraction is the infill's share, above 0 and at most 1 (or a percent)"));
    }
    let layers = layers_from(pick("across_layers_factor", 1.0), own.and_then(|m| arr3(m.get("print_dir"))).or(arr3(j.get("print_dir"))));
    Ok(Own { lam: e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), mu: e / (2.0 * (1.0 + nu)), rho: rho * 1e-9, y, infill, layers })
}

// ------------------------------------------------------------------ bolts and pins holding the part

/// A BOLT OR A PIN HOLDING THE PART. The bore: the surface within a tenth of d of the bore's
/// radius round the axis through `at`. A pin pushes on the bore wall and lets go where the part
/// pulls away (a stiff spring normal to the wall, in compression only). A bolt also clamps the
/// annulus round it on the joint face (the plane through `at`, out to the diameter 2d).
struct Bore {
    name: String,
    kind: String,
    at: P,
    ax: P,
    d: f64,
    half_len: f64,
    faces: Vec<usize>,
    active: HashMap<usize, Vec<bool>>,
    lo_axial: f64,
    hi_axial: f64,
}

/// The pin's push at x: straight at the axis, out of the solid into the bore.
fn radial_normal(b: &Bore, x: P) -> P {
    let mut d = sub(x, b.at);
    let a = d[0] * b.ax[0] + d[1] * b.ax[1] + d[2] * b.ax[2];
    for k in 0..3 {
        d[k] -= a * b.ax[k];
    }
    let r = norm(d);
    if r > 0.0 { [-d[0] / r, -d[1] / r, -d[2] / r] } else { [0.0; 3] }
}

const RTOL_OF: f64 = 0.1;

// ------------------------------------------------------------------ meshing

fn bc_band(r: &Region, j: &Value) -> f64 {
    let over = num(j, "bc_band_mm", 0.0);
    if over > 0.0 { over } else { (0.5 * r.patch_size()).clamp(1.0, 3.0) }
}

/// The refined patches (the earlier solver's region_fields): every support, load, fixed temperature
/// and heat source at a third of its size (0.25 mm at least), a bolt or pin round its bore at a
/// sixth of its diameter; and the stress check's fine spots.
fn sizes_for(job: &Job, fine: &[FineSpot]) -> Result<(f64, Vec<LocalSize>), Refusal> {
    let size = job.size_mm;
    let mut locals = Vec::new();
    let mut hmin = size / 4.0;
    for key in ["supports", "loads", "fixed", "sources"] {
        for rj in job.j.get(key).and_then(Value::as_array).cloned().unwrap_or_default() {
            if rj.get("kind").and_then(Value::as_str).is_some() {
                if let Some(at) = arr3(rj.get("at")) {
                    let d = num(&rj, "d_mm", 6.0);
                    let hf = (d / 6.0).max(0.25);
                    if hf >= size {
                        continue;
                    }
                    hmin = hmin.min(hf);
                    locals.push(LocalSize { region: fieldcraft_mesh::size::Region::Sphere { center: at, radius: 1.2 * d }, size: hf });
                }
                continue;
            }
            let r = Region::parse(&rj, "region").on_faces(&rj, &job.surfaces)?;
            if r.empty {
                continue;
            }
            let hf = (r.patch_size() / 3.0).max(0.25);
            if hf >= size {
                continue; // the mesh already resolves it
            }
            hmin = hmin.min(hf);
            locals.push(LocalSize { region: r.mesh_region(), size: hf });
        }
    }
    for f in fine {
        hmin = hmin.min(f.h);
        locals.push(LocalSize { region: fieldcraft_mesh::size::Region::Sphere { center: f.c, radius: f.r }, size: f.h });
    }
    // Round each point the job asks the stress at. A stress read at one node is as good as the few
    // elements there: at the job's own size it moves 1 to 3 % from one mesh to the next (NAFEMS LE10 at
    // D, seventeen sizes), and with these under 1 %.
    if mesh::resurfacing() {
        for pj in job.j.get("probes").and_then(Value::as_array).into_iter().flatten() {
            if let Some(at) = arr3(Some(pj)).or_else(|| arr3(pj.get("at"))) {
                hmin = hmin.min(size / 3.0);
                locals.push(LocalSize { region: fieldcraft_mesh::size::Region::Sphere { center: at, radius: 1.5 * size }, size: size / 3.0 });
            }
        }
    }
    // round each screw that holds two parts together
    for (c, r, h) in crate::screws::sizes(&job.j) {
        if h < size {
            hmin = hmin.min(h);
            locals.push(LocalSize { region: fieldcraft_mesh::size::Region::Sphere { center: c, radius: r }, size: h });
        }
    }
    for &(c, r, h) in &job.finer {
        hmin = hmin.min(h);
        if h < size {
            locals.push(LocalSize { region: fieldcraft_mesh::size::Region::Sphere { center: c, radius: r }, size: h });
        }
    }
    Ok((hmin, locals))
}

/// The job's mesh, refined at `fine` too, and the ms it took.
pub fn mesh_for(job: &Job, fine: &[FineSpot]) -> Result<(TetMesh, f64), Refusal> {
    crate::watch::stage("meshing")?;
    let t = Instant::now();
    let (hmin, locals) = sizes_for(job, fine)?;
    let size = job.size_mm;
    // developer switch (profiling): MECHFABER_FEM_MESH_REPEAT=n meshes n times more, from scratch
    if let Some(n) = std::env::var("MECHFABER_FEM_MESH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()) {
        for _ in 0..n {
            let soup = crate::join::Soup { positions: job.surfaces[0].positions.clone(), triangles: job.surfaces[0].triangles.clone(), tri_face: job.surfaces[0].tri_face.clone(), weld_distance: job.surfaces[0].weld_distance };
            let _ = mesh::mesh_soup(&soup, &job.surfaces[0].analytic, size, hmin, &locals, &job.how, &[]);
        }
    }
    let m = if job.surfaces.len() == 1 {
        mesh::mesh(&job.surfaces[0], size, hmin, &locals, &job.how)?
    } else {
        let refs: Vec<&FeaSurface> = job.surfaces.iter().collect();
        let parts: Vec<String> = job.j.get("parts").and_then(Value::as_array).map_or(Vec::new(), |a| a.iter().map(|p| p.as_str().unwrap_or("?").to_string()).collect());
        mesh::mesh_bonded(&refs, &parts, size, hmin, &locals, &job.how, crate::glue::apart(&job.j))?.0
    };
    // a host that wants its geometry taken as given or not at all
    if let (Some(rp), false) = (&m.repaired, flag(&job.j, "allow_repair", true)) {
        return Err(format!(
            "the solid's surface could not bound a volume mesh as given and the job does not allow a repair (allow_repair: false): it would have needed {}",
            repair_words(rp)
        )
        .into());
    }
    crate::watch::stage("solving")?;
    Ok((m, ms(t)))
}

fn repair_words(rp: &crate::repair::Repaired) -> String {
    let mut w = Vec::new();
    if rp.flipped > 0 {
        w.push(format!("{} triangles turned over", rp.flipped));
    }
    if rp.pieces_turned > 0 {
        w.push(format!("{} shells turned", rp.pieces_turned));
    }
    if rp.stitched {
        w.push("gaps stitched".to_string());
    }
    if rp.caps_removed > 0 {
        w.push(format!("{} sliver triangles removed", rp.caps_removed));
    }
    if rp.walls_removed > 0 {
        w.push(format!("{} internal walls removed", rp.walls_removed));
    }
    if rp.pinches_parted > 0 {
        w.push(format!("{} edge-to-edge contacts parted", rp.pinches_parted));
    }
    if rp.edges_collapsed + rp.thin_removed > 0 {
        w.push(format!("{} edges shorter than {:.3} mm collapsed and {} edges turned within flat faces", rp.edges_collapsed, rp.collapse_tol, rp.thin_removed));
    }
    w.join(", ")
}

/// WHAT THE ENGINE WAS GIVEN, for the result: whether the solids' surfaces bounded a volume as
/// they came (a surface that does not, and cannot be repaired without changing its volume, is
/// refused before this), what was put right, and the mesh's volume against the B-rep's own.
pub fn input_of(job: &Job, m: &TetMesh) -> Value {
    let exact: Option<f64> = job.surfaces.iter().map(|s| s.volume).sum();
    let mut out = json!({
        "solids": job.surfaces.len(),
        "triangles": job.surfaces.iter().map(|s| s.triangles.len()).sum::<usize>(),
        "valid_as_given": m.repaired.is_none(),
        "repaired": m.repaired.is_some(),
        "mesh_volume_mm3": round_to(m.volume, 3),
        "brep_volume_mm3": exact,
    });
    // (not a repair: the surface was sound; see mesh::prepare)
    if let Some((collapsed, turned, tol)) = m.cleaned {
        out["cleaned"] = json!({"short_edges_collapsed": collapsed, "flat_edges_turned": turned, "to_mm": round_to(tol, 4)});
    }
    if let Some(rp) = &m.repaired {
        out["repair"] = json!({"triangles_turned_over": rp.flipped, "shells_turned": rp.pieces_turned, "gaps_stitched": rp.stitched,
            "slivers_removed": rp.caps_removed, "internal_walls_removed": rp.walls_removed, "pinches_parted": rp.pinches_parted,
            "short_edges_collapsed": rp.edges_collapsed, "flat_edges_turned": rp.thin_removed, "cleaned_to_mm": rp.collapse_tol, "what": repair_words(rp)});
    }
    // a mesh that could only be built on a cleaned surface is often a poor one: said
    let share = m.slivers as f64 / m.tets.len().max(1) as f64;
    out["sliver_share"] = json!(round_to(share, 3));
    if share > 0.25 {
        out["mesh_caution"] = json!(format!("{:.0}% of the elements are slivers: the tessellation's triangles are long and thin, and the stress near them is less sure than on a good mesh. A tessellation with a cap on edge length and no needle triangles is the cure", 100.0 * share));
    }
    if let Some(v) = exact.filter(|v| *v > 0.0) {
        let off = 100.0 * (m.volume - v) / v;
        out["volume_error_pct"] = json!(round_to(off, 3));
        if off.abs() > 1.0 {
            out["caution"] = json!(format!("the mesh's volume is {off:+.1}% off the B-rep's: the tessellation is coarse for this solid, or the solid is not what the B-rep says"));
        }
    }
    out
}

/// A mesh of at least `min_elements` (the earlier solver's mesh_resolved): finer while too few.
pub fn mesh_resolved(job: &mut Job) -> Result<(TetMesh, f64), Refusal> {
    let target = job.j.get("min_elements").and_then(Value::as_i64).unwrap_or(5000).max(0) as f64;
    let (mut m, mut t) = mesh_for(job, &[])?;
    for _ in 0..3 {
        let ne = m.tets.len() as f64;
        if ne >= target || job.size_mm <= 0.25 {
            break;
        }
        job.size_mm = (job.size_mm * (ne / target).cbrt() * 0.9).max(0.25);
        let (m2, t2) = mesh_for(job, &[])?;
        m = m2;
        t += t2;
    }
    Ok((m, t))
}

// ------------------------------------------------------------------ the linear solve

#[derive(Default)]
pub struct SolveInfo {
    pub dofs: usize,
    pub nonzeros: usize,
    pub factor_mb: Option<f64>,
    pub solver: String,
    pub iterations: usize,
    pub modes_skipped: Option<String>,
    /// Why the iterative solve did not run on the GPU (none there, too big for its buffers, ...).
    pub gpu_skipped: Option<String>,
}

/// the earlier solver's solve_spd: direct when the factor fits the budget (or asked), in single precision
/// and corrected when only that fits, conjugate gradients otherwise; the factor kept when `keep`.
pub fn solve_spd(k: &LowerCsc, f: &[f64], nfree: usize, job: &Job, mode: &str, keep: bool, info: &mut SolveInfo) -> Result<(Vec<f64>, Option<Direct>), Refusal> {
    info.dofs = nfree;
    info.nonzeros = k.val.len();
    let budget = job.budget_mb;
    let mut from = vec![0.0; 0];
    let mut how = linsolve::prepare(k, job.threads, budget, heap::live_mb(), mode == "iterative", true)?;
    if let Solver::Single(s) = &how {
        let mut u = vec![0.0; f.len()];
        let (rounds, left, good) = s.solve(k, f, &mut u, 1e-10, 100);
        if good {
            info.factor_mb = Some(s.factor_mb);
            info.iterations = rounds;
            info.solver = "direct in single precision, corrected in double (faer Cholesky)".into();
            return Ok((u, None));
        }
        // (conjugate gradients go on from there, where that is nearer than nothing)
        if left < 1.0 {
            from = u;
        }
        how = Solver::Iterative { why: format!("the single-precision factor stopped at a residual of {left:.1e}") };
    }
    match how {
        Solver::Single(_) => Err("the single-precision factor was not used".to_string().into()),
        Solver::Direct(d) => {
            let mut u = f.to_vec();
            d.solve(&mut u, 1);
            info.factor_mb = Some(d.factor_mb);
            info.solver = "direct (faer Cholesky)".into();
            Ok((u, keep.then_some(d)))
        }
        Solver::Iterative { why } => {
            if mode == "direct" {
                return Err(format!("a direct solve does not fit: {why} - use the iterative solver or raise size_mm").into());
            }
            let mut u = if from.is_empty() { vec![0.0; f.len()] } else { from };
            let maxit = 50000.min(2000.max(nfree / 2));
            let budget_s = std::env::var("MECHFABER_CG_BUDGET_S").ok().and_then(|v| v.parse().ok()).unwrap_or(300.0f64).min(num(&job.j, "iterative_max_s", f64::INFINITY));
            let t = Instant::now();
            // the GPU first where there is one (job "gpu": auto | on | off; MECHFABER_FEM_GPU overrides):
            // single precision on the device inside a double-precision correction, the CPU's
            // conjugate gradients finishing from where it got to if it falls short
            // auto = the CPU: on the hardware measured the GPU was not faster and single precision
            // could not carry these systems (see gpu.rs); "on" runs it for trials
            let gpu_mode = std::env::var("MECHFABER_FEM_GPU").ok().or_else(|| job.j.get("gpu").and_then(Value::as_str).map(String::from)).unwrap_or_else(|| "auto".into());
            let gpu_mode = if gpu_mode == "auto" { "off".to_string() } else { gpu_mode };
            let mut gpu_note: Option<String> = None;
            let mut done = 0usize;
            let mut res = f64::INFINITY;
            let mut needs = None;
            // (the matrix by full rows is quicker and twice its size: only where the budget has room)
            let full = (gpu_mode != "off" || heap::live_mb() + linsolve::FullRows::mb(k) <= budget).then(|| linsolve::FullRows::of(k));
            if let (true, Some(full)) = (gpu_mode != "off", &full) {
                match crate::gpu::pcg(k, full, f, &mut u, 1e-8, maxit, budget_s) {
                    Ok(o) => {
                        done = o.iterations;
                        res = o.residual;
                        gpu_note = Some(format!("{} ({} rounds)", o.device, o.rounds));
                    }
                    Err(why) if gpu_mode == "on" => return Err(format!("the GPU solve was asked for and cannot run: {why}").into()),
                    Err(why) => info.gpu_skipped = Some(why),
                }
            }
            let mut it = done;
            if !(res <= 1e-8) {
                let left_s = (budget_s - t.elapsed().as_secs_f64()).max(1.0);
                let (more, r2, would) = linsolve::cg_with(k, full.as_ref(), f, &mut u, 1e-8, maxit.saturating_sub(done).max(1), left_s);
                it += more;
                res = r2;
                needs = would;
                if gpu_note.is_some() {
                    gpu_note = gpu_note.map(|g| format!("{g}, finished on the CPU"));
                }
            }
            info.iterations = it;
            if let (Some(s), false) = (needs, res <= 1e-8) {
                return Err(format!(
                    "this solve is too big for the memory allowed: its {nfree} unknowns can only be solved iteratively, which would take about {:.0} minutes, so it was stopped after {} s - raise budget_mb or size_mm, or write the surface coarser. It was solved iteratively because {why}",
                    (s / 60.0).ceil(),
                    t.elapsed().as_secs()
                )
                .into());
            }
            if !(res <= 1e-8) {
                return Err(format!(
                    "the iterative solve of {nfree} unknowns did not converge in {it} iterations ({} s) - raise budget_mb or size_mm, or check the supports hold the part. It was solved iteratively because {why}",
                    t.elapsed().as_secs()
                )
                .into());
            }
            info.solver = match &gpu_note {
                Some(g) => format!("conjugate gradients, nodal block Jacobi, on the GPU in mixed precision: {g}"),
                None => "conjugate gradients, nodal block Jacobi".into(),
            };
            Ok((u, None))
        }
    }
}

// ------------------------------------------------------------------ one pass

pub fn fea_pass(job: &Job, fine: &[FineSpot], check_pass: bool, pre: Option<(TetMesh, f64)>) -> Result<Pass, Refusal> {
    pass_on(job, fine, check_pass, pre, None)
}

/// The displacements a solve leaves at nought where they were held at other than that.
fn put_held(u: &mut [f64], held: &[f64], fixed: &[bool]) {
    for (u, (h, _)) in u.iter_mut().zip(held.iter().zip(fixed)).filter(|(_, (h, f))| **f && **h != 0.0) {
        *u = *h;
    }
}

/// [`fea_pass`], of the whole part or of a piece of it.
fn pass_on(job: &Job, fine: &[FineSpot], check_pass: bool, pre: Option<(TetMesh, f64)>, piece: Option<&crate::piece::Held>) -> Result<Pass, Refusal> {
    let j = &job.j;
    let mut timings = Map::new();
    let mat_j = j.get("material").cloned().unwrap_or(json!({}));
    let e = num(&mat_j, "e_mpa", 0.0);
    let nu = mat_j.get("nu").and_then(Value::as_f64).unwrap_or(0.3);
    let rho = num(&mat_j, "density_g_cm3", 0.0) * 1e-9; // t/mm^3
    let yield_ = num(&mat_j, "yield_mpa", 0.0);
    if !(e > 0.0) {
        return Err("material.e_mpa is required (Young's modulus, MPa)".to_string().into());
    }
    let modes = if check_pass { 0 } else { j.get("modes").and_then(Value::as_i64).unwrap_or(0).max(0) as usize };
    let mode = j.get("linear_solver").and_then(Value::as_str).unwrap_or("auto").to_string();

    // ---- mesh
    let (m, mesh_ms) = match pre {
        Some(p) => p,
        None => mesh_for(job, fine)?,
    };
    timings.insert("mesh".into(), json!(round_to(mesh_ms, 1)));
    crate::prof::add("mesh", mesh_ms);
    let np = m.x.len();
    let n = 3 * np;
    let x = &m.x;
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in x {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let bounds = json!([v3(lo, 2), v3(hi, 2)]);
    let refuse = |msg: String| Refusal(msg, Some(json!({"bounds_mm": bounds.clone()})));
    let ta = Instant::now();
    let mut on_boundary = vec![false; np];
    for f in &m.bfaces {
        for &k in f {
            on_boundary[k as usize] = true;
        }
    }
    // PARTS MESHED APART, joined as the job says: where they touch, and what of their faces that hides
    let apart = !m.node_part.is_empty();
    let names = if !apart { Vec::new() } else if let Some(p) = piece { p.names.to_vec() } else { part_names(job)? };
    let screws = if apart { crate::screws::parse(j, &names)? } else { Vec::new() };
    let joins = if apart { crate::glue::parse(j, &names)? } else { Vec::new() };
    let pairs = if apart { crate::glue::pairs(&m, &names, &joins, &screws, reach_of(job))? } else { Vec::new() };
    let hidden = crate::glue::Hidden::of(&m, &pairs);
    on_boundary.iter_mut().zip(&hidden.nodes).for_each(|(b, h)| *b = *b && !h);
    let (rings, columns) = crate::screws::columns(&screws, &names, &m, &|f| m.node_part[m.bfaces[f][0] as usize] as usize)?;

    // ---- supports: the surface nodes inside each region; bolts and pins
    let mut bc: Vec<(Region, f64)> = Vec::new();
    let mut fixed = vec![false; n];
    let mut supports_out = Map::new();
    let mut bores: Vec<Bore> = Vec::new();
    for (s, sj) in j.get("supports").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        if let Some(kind) = sj.get("kind").and_then(Value::as_str) {
            if kind != "bolt" && kind != "pin" {
                return Err(format!("support kind '{kind}' - a support is a region, a bolt or a pin").into());
            }
            let at = arr3(sj.get("at")).ok_or_else(|| format!("{kind} {s}: give 'at' as [x, y, z]"))?;
            let mut ax = arr3(sj.get("axis")).unwrap_or([0.0, 0.0, 1.0]);
            let al = norm(ax);
            for k in 0..3 {
                ax[k] /= if al > 0.0 { al } else { 1.0 };
            }
            let len = num(sj, "length_mm", 0.0);
            bores.push(Bore {
                name: sj.get("name").and_then(Value::as_str).map(String::from).unwrap_or(format!("{kind}{s}")),
                kind: kind.into(),
                at,
                ax,
                d: num(sj, "d_mm", 6.0),
                half_len: if len > 0.0 { 0.5 * len } else { 1e9 },
                faces: Vec::new(),
                active: HashMap::new(),
                lo_axial: 1e300,
                hi_axial: -1e300,
            });
            continue;
        }
        let r = Region::parse(sj, &format!("support{s}")).on_faces(sj, &job.surfaces)?;
        // "fix": [x, y, z] - the directions held (all three when not given). A face held only
        // along its normal slides in its plane: a plane of symmetry, or a roller.
        let hold: [bool; 3] = match sj.get("fix").and_then(Value::as_array) {
            Some(a) if a.len() == 3 => [0, 1, 2].map(|c| a[c].as_bool().unwrap_or(true)),
            Some(_) => return Err(format!("support '{}': fix is [x, y, z], three true/false", r.name).into()),
            None => [true; 3],
        };
        if !hold.iter().any(|h| *h) {
            return Err(format!("support '{}': fix holds no direction", r.name).into());
        }
        let mut count = 0;
        for k in 0..np {
            if on_boundary[k] && r.contains(x[k]) {
                for c in (0..3).filter(|c| hold[*c]) {
                    if !fixed[3 * k + c] {
                        count += 1;
                    }
                    fixed[3 * k + c] = true;
                }
            }
        }
        if count == 0 && piece.is_none() {
            return Err(refuse(format!(
                "support '{}' selects no surface ({}) - a support is a face: give a thin box on it, or a point on it with a radius",
                r.name,
                r.where_()
            )));
        }
        supports_out.insert(r.name.clone(), json!({"dofs": count, "where": r.where_(), "fix": hold}));
        let band = bc_band(&r, j);
        bc.push((r, band));
    }
    // the bores, and a bolt's clamped annulus
    for b in bores.iter_mut() {
        let tol = (RTOL_OF * b.d).max(0.3);
        let mut annulus = 0;
        for (fi, face) in m.bfaces.iter().enumerate() {
            let (p0, p1, p2) = (x[face[0] as usize], x[face[1] as usize], x[face[2] as usize]);
            let nn = cross(sub(p1, p0), sub(p2, p0));
            let nl = norm(nn);
            if nl <= 0.0 {
                continue;
            }
            let nax = (nn[0] * b.ax[0] + nn[1] * b.ax[1] + nn[2] * b.ax[2]).abs() / nl;
            let (mut wall, mut ring) = (nax < 0.35, b.kind == "bolt" && nax > 0.9);
            let (mut amin, mut amax) = (1e300f64, -1e300f64);
            for p in [p0, p1, p2] {
                if !(wall || ring) {
                    break;
                }
                let dd = sub(p, b.at);
                let axl = dd[0] * b.ax[0] + dd[1] * b.ax[1] + dd[2] * b.ax[2];
                let rad = norm([dd[0] - axl * b.ax[0], dd[1] - axl * b.ax[1], dd[2] - axl * b.ax[2]]);
                if wall && ((rad - 0.5 * b.d).abs() > tol || axl.abs() > b.half_len) {
                    wall = false;
                }
                if ring && (axl.abs() > 0.3 || rad < 0.5 * b.d - tol || rad > b.d) {
                    ring = false;
                }
                amin = amin.min(axl);
                amax = amax.max(axl);
            }
            if wall {
                b.faces.push(fi);
                b.lo_axial = b.lo_axial.min(amin);
                b.hi_axial = b.hi_axial.max(amax);
            }
            if ring {
                for &k in face {
                    for c in 0..3 {
                        fixed[3 * k as usize + c] = true;
                    }
                }
                annulus += 1;
            }
        }
        // (a piece may have none of a bore, or some; its zone is the whole bore's)
        if let Some((lo, hi)) = piece.and_then(|p| p.bores.get(&b.name)) {
            (b.lo_axial, b.hi_axial) = (*lo, *hi);
        }
        if b.faces.is_empty() && piece.is_none() {
            return Err(refuse(format!(
                "{} '{}' finds no bore of {} mm round its axis through [{}, {}, {}] - put `at` on the bore's axis and give its diameter as d_mm",
                b.kind,
                b.name,
                fmt(b.d),
                fmt(b.at[0]),
                fmt(b.at[1]),
                fmt(b.at[2])
            )));
        }
        if b.kind == "bolt" && annulus == 0 && piece.is_none() {
            return Err(refuse(format!("bolt '{}' clamps no face: `at` must lie on the joint face the bolt pulls the part against", b.name)));
        }
        let nq = quad::tri6pt().len();
        for &fi in &b.faces {
            b.active.insert(fi, vec![true; nq]);
        }
        let mid = 0.5 * (b.lo_axial + b.hi_axial);
        let c = [b.at[0] + mid * b.ax[0], b.at[1] + mid * b.ax[1], b.at[2] + mid * b.ax[2]];
        let band = Region::cylinder(&b.name, c, b.ax, if b.kind == "bolt" { b.d } else { 0.5 * b.d + tol }, 0.5 * (b.hi_axial - b.lo_axial));
        let bw = bc_band(&band, j);
        bc.push((band, bw));
    }
    let extents: HashMap<String, (f64, f64)> = bores.iter().map(|b| (b.name.clone(), (b.lo_axial, b.hi_axial))).collect();
    if piece.is_some() {
        bores.retain(|b| !b.faces.is_empty());
        // (what pushes on the pin there is known from the whole, but for what the finer mesh changes)
        for b in &mut bores {
            for &fi in &b.faces.clone() {
                let xf: [P; 6] = m.bfaces[fi].map(|k| x[k as usize]);
                let part = m.node_part.get(m.bfaces[fi][0] as usize).copied();
                let on: Vec<bool> = quad::tri6pt()
                    .iter()
                    .map(|(lb, _)| {
                        let at = quad::tri6_at(&xf, *lb).1;
                        let n = radial_normal(b, at);
                        piece.and_then(|p| p.moved(part, at)).is_none_or(|u| u[0] * n[0] + u[1] * n[1] + u[2] * n[2] > 0.0)
                    })
                    .collect();
                b.active.insert(fi, on);
            }
        }
    }
    // a piece is held on its cuts by the whole part's displacements there
    let mut held_at: Vec<f64> = Vec::new();
    if let Some(p) = piece {
        held_at = vec![0.0; n];
        let on = p.nodes(&m);
        let u: Vec<Option<P>> = on.par_iter().map(|&k| p.at(&m, k)).collect();
        for (&k, u) in on.iter().zip(u) {
            let u = u.ok_or("a place on the cut lies off the part's mesh")?;
            for c in 0..3 {
                let d = 3 * k as usize + c;
                if !fixed[d] {
                    fixed[d] = true;
                    held_at[d] = u[c];
                }
            }
        }
    }
    let nfixed = fixed.iter().filter(|f| **f).count();
    if nfixed < 6 && bores.is_empty() {
        return Err("fewer than six fixed degrees of freedom - the part can move as a rigid body; fix a face".to_string().into());
    }
    // ONE AXIS OF PINS HOLDS NOTHING ROUND IT: a part on pins that share one axis turns about it
    let mut one_axis = false;
    if nfixed < 6 && !bores.is_empty() {
        let b0 = &bores[0];
        one_axis = true;
        for b in &bores {
            let sinang = norm(cross(b.ax, b0.ax));
            let d = sub(b.at, b0.at);
            let along = d[0] * b0.ax[0] + d[1] * b0.ax[1] + d[2] * b0.ax[2];
            let off = norm([d[0] - along * b0.ax[0], d[1] - along * b0.ax[1], d[2] - along * b0.ax[2]]);
            if sinang > 1e-3 || off > 0.25 * b.d.min(b0.d) {
                one_axis = false;
                break;
            }
        }
    }

    // ---- loads: traction over the region's own surface
    let samples6 = quad::triangle_samples(6);
    let mut bload = vec![0.0f64; n];
    let mut loads_out = Map::new();
    let mut areas = HashMap::new();
    let mut fsum = 0.0;
    for (l, lj) in j.get("loads").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let r = Region::parse(lj, &format!("load{l}")).on_faces(lj, &job.surfaces)?;
        let f = arr3(lj.get("force_n")).unwrap_or([0.0; 3]);
        let area: f64 = m
            .bfaces
            .par_iter()
            .enumerate()
            .map(|(fi, face)| {
                let xf: [P; 6] = face.map(|k| x[k as usize]);
                samples6.iter().map(|(lb, w)| {
                    let (_, p, a2) = quad::tri6_at(&xf, *lb);
                    if r.contains(p) && !hidden.covers(fi, *lb) { 0.5 * a2 * w } else { 0.0 }
                }).sum::<f64>()
            })
            .sum();
        // (a piece may have only some of a load's faces, and has that share of the load)
        let mine = area;
        let area = piece.and_then(|p| p.areas.get(&r.name).copied()).unwrap_or(area);
        areas.insert(r.name.clone(), area);
        // "pressure_mpa": a pressure on the region's faces, pushing into the solid along each
        // face's own normal (so it follows a curved face); beside or instead of force_n
        let pressure = lj.get("pressure_mpa").and_then(Value::as_f64).filter(|p| *p != 0.0);
        let mut pushed = [0.0f64; 3];
        let mut touched = vec![false; n];
        if mine > 0.0 && area > 0.0 {
            for (fi, face) in m.bfaces.iter().enumerate() {
                let xf: [P; 6] = face.map(|k| x[k as usize]);
                for (lb, w) in &samples6 {
                    let (sh, p, a2) = quad::tri6_at(&xf, *lb);
                    if !r.contains(p) || hidden.covers(fi, *lb) {
                        continue;
                    }
                    let wt = 0.5 * a2 * w / area;
                    let mut t = [wt * f[0], wt * f[1], wt * f[2]];
                    if let Some(pr) = pressure {
                        let nrm = tri6_normal(&xf, *lb);
                        for c in 0..3 {
                            t[c] -= pr * nrm[c] * 0.5 * a2 * w;
                            pushed[c] -= pr * nrm[c] * 0.5 * a2 * w;
                        }
                    }
                    for a in 0..6 {
                        for c in 0..3 {
                            let d = 3 * face[a] as usize + c;
                            if fixed[d] {
                                continue;
                            }
                            bload[d] += sh[a] * t[c];
                            touched[d] = true;
                        }
                    }
                }
            }
        }
        let nd = touched.iter().filter(|t| **t).count();
        if nd == 0 && piece.is_none() {
            return Err(refuse(format!("load '{}' selects no free surface ({}) - move it onto a face, or widen the radius", r.name, r.where_())));
        }
        loads_out.insert(r.name.clone(), json!({"dofs": nd, "force_n": f, "where": r.where_(), "area_mm2": round_to(area, 2)}));
        if let Some(pr) = pressure {
            loads_out[&r.name]["pressure_mpa"] = json!(pr);
            loads_out[&r.name]["pressure_resultant_n"] = json!(v3(pushed, 4));
            fsum += pr.abs() * area;
        }
        fsum += norm(f);
        let band = bc_band(&r, j);
        bc.push((r, band));
    }

    // ---- material: a print's shell and core
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let own: Vec<Own> = if apart {
        names.iter().map(|n| own_material(j, n)).collect::<Result<_, _>>()?
    } else {
        vec![Own { lam, mu, rho, y: yield_, infill: Infill::of(j), layers: layers_of(j) }]
    };
    let infilled = own.iter().any(|o| o.infill.on);
    // (a printed part has its walls on every face, one that another part is glued to included)
    let part_of_face = |f: &[u32; 6]| m.node_part.get(f[0] as usize).map_or(0, |p| *p as usize);
    let skins: Vec<Option<Skin>> = own
        .iter()
        .enumerate()
        .map(|(p, o)| o.infill.on.then(|| Skin::new(x, m.bfaces.iter().filter(|f| part_of_face(f) == p && !piece.is_some_and(|h| h.cuts(&m, f))).map(|f| [f[0], f[1], f[2]]), o.infill.shell_mm)))
        .collect();
    // (whether anything weighs: a part may, where the body's own material says nothing)
    let rho = own.iter().map(|o| o.rho).fold(rho, f64::max);
    if apart {
        if fc_solver(j) || j.get("export_inp").is_some_and(|v| !v.is_null()) || num(j, "temperature_change_c", 0.0) != 0.0 {
            return Err("parts joined as `joins` and `screws` say are solved here under loads: no change of temperature, export_inp or solver fieldcraft yet".to_string().into());
        }
        held(&names, &joins, &screws, &m, &fixed, bores.iter().flat_map(|b| b.faces.iter().copied()))?;
    }
    // a part's stress counts by its share of its own yield: brought to the body's
    let scale: Vec<f64> = own.iter().map(|o| if apart && yield_ > 0.0 { yield_ / o.y } else { 1.0 }).collect();
    let mat = Mat { own, skins, nodes: m.node_part.clone() };
    let own = &mat.own;
    let glue = crate::glue::Glue::new(&m, &mat, &pairs);
    let bolted = crate::screws::Stiff::new(&screws, columns, own.iter().map(|o| 2.6 * o.mu).fold(0.0, f64::max));
    // A UNIFORM CHANGE OF TEMPERATURE (`temperature_change_c`, from the temperature the part is
    // free of stress at) with the material's expansion (`expansion_per_c`, 1/K): the strain
    // alpha dT on every axis, which stresses the part only where something stops it.
    let dtemp = num(j, "temperature_change_c", 0.0);
    let alpha = j.get("material").map(|m| num(m, "expansion_per_c", 0.0)).unwrap_or(0.0);
    if dtemp != 0.0 && !(alpha > 0.0) {
        return Err("temperature_change_c needs the material's expansion_per_c (its coefficient of thermal expansion, 1/K)".to_string().into());
    }
    if dtemp != 0.0 && (layers_of(j).on || !bores.is_empty()) {
        return Err("a change of temperature is solved for a solid held by supports (not with a print's layers, bolts or pins yet)".to_string().into());
    }
    let adt = alpha * dtemp;

    // ---- stiffness, gravity, mass
    let mut b = bload.clone();
    if let (Some(g), true) = (arr3(j.get("gravity_mm_s2")), rho > 0.0) {
        assembly::gravity(&mut b, x, &m.tets, &mat, g, &fixed);
    }
    if piece.is_some() {
        assembly::lift(&mut b, x, &m.tets, &mat, &fixed, &held_at)?;
    }
    if adt != 0.0 {
        thermal_load(&mut b, x, &m.tets, &mat, adt, &fixed);
    }
    // (comparing the engines: FieldCraft assembles its own, so mechfaber-fem's is not made)
    let fc_mode = j.get("solver").and_then(Value::as_str) == Some("fieldcraft");
    let mut kmat = LowerCsc::pattern_with(np, if fc_mode { &[] } else { &m.tets }, 3, &[glue.cliques(), bolted.cliques()].concat());
    // well past what the host allows, a refusal: the host or the system would stop the process
    if let (Some(told), held) = (j.get("budget_mb").and_then(Value::as_f64).filter(|b| *b > 0.0), heap::live_mb())
        && held > 1.3 * told
    {
        return Err(format!("this mesh is too big for the memory allowed: with {} elements the equations alone take {held:.0} MB, over budget_mb ({told:.0}) - raise size_mm or budget_mb, or write the surface coarser", m.tets.len()).into());
    }
    if !fc_mode {
        assembly::stiffness(&mut kmat, x, &m.tets, &mat, &fixed)?;
        glue.add(&mut kmat, &fixed, piece.map(|_| assembly::Pushed { at: &held_at, on: &mut b }))?;
        bolted.add(&mut kmat, &fixed, piece.map(|_| assembly::Pushed { at: &held_at, on: &mut b }));
    }
    let want_mass = rho > 0.0 && modes > 0;
    let mmat = if want_mass {
        let mut mm = kmat.zeros_like();
        assembly::mass(&mut mm, x, &m.tets, &mat, &fixed)?;
        Some(mm)
    } else {
        None
    };
    timings.insert("assemble".into(), json!(ms(ta)));
    crate::prof::add("assemble", ms(ta));

    // ---- solve
    let ts = Instant::now();
    let nfree = n - nfixed;
    let mut info = SolveInfo::default();
    let has_loads = j.get("loads").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
    let want_buckling = !check_pass && flag(j, "buckling", true) && (has_loads || j.get("gravity_mm_s2").is_some());
    let keep = want_mass || want_buckling;
    let kspring = 100.0 * e / job.size_mm;
    let tri = quad::tri6pt();
    let (mut rounds, mut settled) = (0, true);
    let (u, factor, ksys) = if bores.is_empty() && j.get("solver").and_then(Value::as_str) == Some("fieldcraft") {
        // (for comparing the engines: the same mesh, loads and supports solved by FieldCraft's
        // static solver in place of mechfaber-fem's own; no factor is kept)
        if infilled || layers_of(j).on || keep {
            return Err("solver: fieldcraft compares a plain solid's static solve (no infill, layers, modes or buckling)".to_string().into());
        }
        let tf = Instant::now();
        let (u, stats) = crate::largedef::solve_static(x, &m.tets, &b, &fixed, e, nu).map_err(|e| e.to_string())?;
        timings.insert("fieldcraft_solve".into(), json!(ms(tf)));
        info.dofs = stats.equations;
        info.nonzeros = stats.factor_entries;
        (u, None, kmat)
    } else if bores.is_empty() {
        let (u, f) = solve_spd(&kmat, &b, nfree, job, &mode, keep, &mut info)?;
        (u, f, kmat)
    } else {
        // the pins' springs: stiff (100 E per element size) and in compression only: solve, let
        // go where the wall pulls away from the pin, solve again (at most 15 rounds). A point
        // must clearly move to change sides (a dead band of 1e-4 of the bore's largest normal
        // motion), and one that has changed sides twice is let go
        let mut flips: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut last: Option<(Vec<f64>, Option<Direct>, LowerCsc)> = None;
        for r in 1..=15 {
            rounds = r;
            let mut kr = kmat.clone();
            let mut br = b.clone();
            let mut held = piece.map(|_| assembly::Pushed { at: &held_at, on: &mut br });
            for bo in &bores {
                for &fi in &bo.faces {
                    let face = &m.bfaces[fi];
                    let xf: [P; 6] = face.map(|k| x[k as usize]);
                    let act = &bo.active[&fi];
                    let mut ke = vec![0.0; 18 * 18];
                    for (q, (lb, w)) in tri.iter().enumerate() {
                        let (sh, p, a2) = quad::tri6_at(&xf, *lb);
                        let da = 0.5 * a2 * w;
                        // a millionth of it in every direction, everywhere on the bore: a part
                        // held by pins alone stays solvable when its load balances
                        let ws = da * kspring * 1e-6;
                        for i in 0..3 {
                            for a in 0..6 {
                                for c in 0..6 {
                                    ke[(3 * a + i) * 18 + 3 * c + i] += ws * sh[a] * sh[c];
                                }
                            }
                        }
                        if !act[q] {
                            continue;
                        }
                        let nor = radial_normal(bo, p);
                        let wk = da * kspring;
                        for i in 0..3 {
                            for jj in 0..3 {
                                let nn = nor[i] * nor[jj];
                                for a in 0..6 {
                                    for c in 0..6 {
                                        ke[(3 * a + i) * 18 + 3 * c + jj] += wk * nn * sh[a] * sh[c];
                                    }
                                }
                            }
                        }
                    }
                    kr.scatter_held(face, &ke, &fixed, &mut held);
                }
            }
            let (mut u, f) = solve_spd(&kr, &br, nfree, job, &mode, keep, &mut info).map_err(|Refusal(msg, r)| {
                Refusal(
                    format!("{msg} - held only by pins, the part can still turn about them or slide along them: add a bolt (it clamps) or a fixed face"),
                    r,
                )
            })?;
            put_held(&mut u, &held_at, &fixed);
            // which points push on the pin now
            let mut uns = Vec::new();
            let mut umax: f64 = 0.0;
            for bo in &bores {
                for &fi in &bo.faces {
                    let face = &m.bfaces[fi];
                    let xf: [P; 6] = face.map(|k| x[k as usize]);
                    for (lb, _) in &tri {
                        let (sh, p, _) = quad::tri6_at(&xf, *lb);
                        let nor = radial_normal(bo, p);
                        let mut uv = [0.0; 3];
                        for a in 0..6 {
                            for c in 0..3 {
                                uv[c] += sh[a] * u[3 * face[a] as usize + c];
                            }
                        }
                        let un = uv[0] * nor[0] + uv[1] * nor[1] + uv[2] * nor[2];
                        uns.push(un);
                        umax = umax.max(un.abs());
                    }
                }
            }
            let band = 1e-4 * umax;
            let (mut changed, mut on, mut i) = (false, 0, 0);
            for bo in bores.iter_mut() {
                for &fi in &bo.faces.clone() {
                    let act = bo.active.get_mut(&fi).expect("bore face");
                    let fl = flips.entry(fi).or_insert_with(|| vec![0; act.len()]);
                    for q in 0..tri.len() {
                        let un = uns[i];
                        i += 1;
                        let mut now = act[q];
                        if fl[q] >= 2 {
                            now = false;
                        } else if act[q] && un < -band {
                            now = false;
                        } else if !act[q] && un > band {
                            now = true;
                        }
                        if now != act[q] {
                            act[q] = now;
                            fl[q] += 1;
                            changed = true;
                        }
                        on += now as usize;
                    }
                }
            }
            last = Some((u, f, kr));
            if !changed || on == 0 {
                break;
            }
            if r == 15 {
                settled = false;
                break;
            }
        }
        last.expect("at least one round")
    };
    let mut u = u;
    put_held(&mut u, &held_at, &fixed);
    timings.insert("solve".into(), json!(ms(ts)));
    crate::prof::add("solve", ms(ts));

    // ---- natural frequencies
    let mut freqs = json!([]);
    if let Some(mm) = &mmat {
        match &factor {
            Some(fac) => {
                let tm = Instant::now();
                let lams = eigen::lowest_modes(&ksys, fac, mm, modes).map_err(Refusal::from)?;
                freqs = json!(lams.iter().map(|l| round_to(l.max(0.0).sqrt() / (2.0 * std::f64::consts::PI), 2)).collect::<Vec<_>>());
                timings.insert("modes".into(), json!(ms(tm)));
                crate::prof::add("modes", ms(tm));
            }
            None => {
                freqs = Value::Null;
                info.modes_skipped = Some(format!("{nfree} unknowns are too many to factorise for the modes in the memory budget - raise size_mm for the modal run"));
            }
        }
    }
    // ---- buckling: the load factors at which the part buckles under this load
    let mut buckling = Value::Null;
    if want_buckling && adt != 0.0 {
        buckling = json!({"status": "NOT_CHECKED", "why": "with a change of temperature: the compression it causes is not yet in the buckling check"});
    } else if want_buckling && one_axis {
        buckling = json!({"status": "NOT_CHECKED", "why": "held by pins on one axis, the part is free to turn about it, and buckling would read that freedom (a load pushed toward the pin tips it over at almost no load), not the part. Hold it as it is mounted - a second pin on another axis, a bolt or a fixed face - to check buckling"});
    } else if want_buckling {
        match &factor {
            Some(fac) => {
                let tb = Instant::now();
                let mut kg = ksys.zeros_like();
                let r = assembly::geometric(&mut kg, x, &m.tets, &u, &mat, &fixed).map_err(Refusal::from).and_then(|_| eigen::buckling_factors(&ksys, fac, &kg, 1).map_err(Refusal::from));
                buckling = match r {
                    Ok(lf) => {
                        let kd = num(j, "buckling_knockdown", 0.6);
                        json!({"load_factors": lf.iter().map(|v| round_to(*v, 3)).collect::<Vec<_>>(), "knockdown": kd,
                               "safety": lf.first().map(|v| json!(round_to(kd * v, 3))).unwrap_or(Value::Null),
                               "note": if lf.is_empty() { "no buckling under this load (the stress only stiffens it)" } else {
                                   "the load times the first factor buckles the part in theory; real parts, with their imperfections, buckle sooner - the safety is the factor times the knockdown" }})
                    }
                    Err(Refusal(why, _)) => json!({"status": "NOT_CHECKED", "why": why}),
                };
                timings.insert("buckling".into(), json!(ms(tb)));
                crate::prof::add("buckling", ms(tb));
            }
            None => buckling = json!({"status": "SKIPPED", "why": "the mesh was solved iteratively (too big to factorise); buckling needs the factor"}),
        }
    }
    drop(factor);
    drop(mmat);

    // ---- read off
    let tr = Instant::now();
    let disp = |k: usize| -> P { [u[3 * k], u[3 * k + 1], u[3 * k + 2]] };
    let (mut umax2, mut unode) = (-1.0f64, 0usize);
    // (a node of degenerate elements only moves as they do, and that is noise, as their stress is: a
    // speck 0.02 mm long on a printed tibia moved 1190 mm, the part itself 80)
    let mut noise = vec![false; np];
    let flat: Vec<bool> = m.tets.iter().map(|t| tet_quality([0, 1, 2, 3].map(|q| x[t[q] as usize])) <= DEGENERATE).collect();
    for is_flat in [true, false] {
        for (t, _) in m.tets.iter().zip(&flat).filter(|(_, f)| **f == is_flat) {
            t.iter().for_each(|&v| noise[v as usize] = is_flat);
        }
    }
    for k in (0..np).filter(|&k| !noise[k]) {
        let d = disp(k);
        let u2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if u2 > umax2 {
            umax2 = u2;
            unode = k;
        }
    }
    if !bores.is_empty() && nfixed < 6 {
        let diag = norm(sub(hi, lo));
        if umax2.sqrt() > 0.05 * diag {
            return Err(format!(
                "held by pins alone, the part turns about them or slides along them under these loads (it moved {} mm) - add a bolt (it clamps) or a fixed face",
                &format!("{:.6}", umax2.sqrt())[..7.min(format!("{:.6}", umax2.sqrt()).len())]
            )
            .into());
        }
    }

    // bolts read out (the job's `bolts`): the stress round each
    struct Bolt {
        name: String,
        at: P,
        ax: P,
        d: f64,
        r: f64,
    }
    let bolts: Vec<Bolt> = j
        .get("bolts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, bj)| {
            let mut ax = arr3(bj.get("axis")).unwrap_or([0.0, 0.0, 1.0]);
            let al = norm(ax);
            for k in 0..3 {
                ax[k] /= if al > 0.0 { al } else { 1.0 };
            }
            let d = num(bj, "d_mm", 6.0);
            let rr = num(bj, "radius_mm", 0.0);
            Bolt {
                name: bj.get("name").and_then(Value::as_str).map(String::from).unwrap_or(format!("bolt{i}")),
                at: arr3(bj.get("at")).unwrap_or([0.0; 3]),
                ax,
                d,
                r: if rr > 0.0 { rr } else { 3.0f64.max(0.9 * d) },
            }
        })
        .collect();

    let layered = own.iter().any(|o| o.layers.on);
    let pts = quad::keast11();
    let wts = quad::keast11_weights();
    // per element: its judged points (solid parts), its core average, bolt sums, volume, mass, shell
    struct ElOut {
        judged: Vec<(f64, f64, f64, f64, P, f64)>,
        inner: f64,
        /// The largest local rotation (rad) and strain in the element, and where.
        rot: (f64, f64, P),
        core: Option<(P, [f64; 9], f64)>,
        bolts: Vec<([f64; 9], f64, usize)>,
        vol: f64,
        mass: f64,
        shell: f64,
    }
    let part_of = |t: usize| m.node_part.get(m.tets[t][0] as usize).map_or(0, |p| *p as usize);
    let outs: Vec<ElOut> = m
        .tets
        .par_iter()
        .enumerate()
        .map(|(ti, t)| {
            let part = part_of(ti);
            let Own { lam, mu, rho, infill, layers, .. } = own[part];
            let ek = infill.stiffness_ratio();
            let xe: [P; 10] = std::array::from_fn(|a| x[t[a] as usize]);
            let ue: [P; 10] = std::array::from_fn(|a| disp(t[a] as usize));
            let mut first: Vec<[[f64; 3]; 3]> = Vec::with_capacity(5);
            let mut o = ElOut { judged: Vec::new(), inner: 0.0, rot: (0.0, 0.0, [0.0; 3]), core: None, bolts: vec![([0.0; 9], 0.0, 0); bolts.len()], vol: 0.0, mass: 0.0, shell: 0.0 };
            let (mut cx, mut cs, mut cw) = ([0.0; 3], [0.0; 9], 0.0);
            for (qi, l) in pts.iter().enumerate() {
                let Some((g, p, det)) = quad::tet10_gradients(&xe, *l) else { continue };
                let w = wts[qi] * det.abs();
                o.vol += w;
                let core = mat.core(part, p);
                let sl = if core { ek } else { 1.0 };
                o.mass += w * rho * if core { infill.fraction } else { 1.0 };
                if infill.on && !core {
                    o.shell += w;
                }
                let mut gu = [[0.0f64; 3]; 3];
                for a in 0..10 {
                    for i in 0..3 {
                        for jj in 0..3 {
                            gu[i][jj] += ue[a][i] * g[a][jj];
                        }
                    }
                }
                let (rr, ss) = rotation_strain(&gu);
                if rr > o.rot.0 {
                    o.rot.0 = rr;
                    o.rot.2 = p;
                }
                o.rot.1 = o.rot.1.max(ss);
                let trc = gu[0][0] + gu[1][1] + gu[2][2];
                let mut sig = [[0.0f64; 3]; 3];
                for pp in 0..3 {
                    for q in 0..3 {
                        sig[pp][q] = sl * (mu * (gu[pp][q] + gu[q][pp]) + if pp == q { lam * trc - (3.0 * lam + 2.0 * mu) * adt } else { 0.0 });
                    }
                }
                if qi == first.len() && qi < 5 {
                    first.push(sig);
                }
                if !infill.on {
                    let (vm, eq, sn, tau) = judge_values(&sig, &layers);
                    o.judged.push((vm, eq * scale[part], sn, tau, p, w));
                } else if core {
                    for k in 0..3 {
                        cx[k] += w * p[k];
                    }
                    for pp in 0..3 {
                        for q in 0..3 {
                            cs[3 * pp + q] += w * sig[pp][q];
                        }
                    }
                    cw += w;
                }
                for (bi, bt) in bolts.iter().enumerate() {
                    let dd = sub(p, bt.at);
                    if dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2] > bt.r * bt.r {
                        continue;
                    }
                    for pp in 0..3 {
                        for q in 0..3 {
                            o.bolts[bi].0[3 * pp + q] += sig[pp][q] * w;
                        }
                    }
                    o.bolts[bi].1 += w;
                    o.bolts[bi].2 += 1;
                }
            }
            if cw > 0.0 {
                o.core = Some(([cx[0] / cw, cx[1] / cw, cx[2] / cw], cs, cw));
            }
            o.inner = inner_vm(&first);
            o
        })
        .collect();

    // the judging, in element order
    let mut samples: Vec<Sample> = Vec::with_capacity(m.tets.len() * pts.len());
    let (mut emax, mut eat, mut esn, mut etau, mut evm) = (-1.0f64, [0.0; 3], 0.0, 0.0, 0.0);
    let (mut vmax, mut vat, mut rmax, mut rat) = (-1.0f64, [0.0; 3], -1.0f64, [0.0; 3]);
    // each part's: its infill's highest (by its share of the part's yield, brought to the body's) and where; its volume and shell
    let mut cores = vec![(-1.0f64, [0.0; 3]); own.len()];
    let mut bulk = vec![(0.0f64, 0.0f64); own.len()];
    // and its highest von Mises stress and highest judged one
    let mut tops: Vec<[Option<Sample>; 2]> = vec![[None; 2]; own.len()];
    let mut epart = 0usize;
    let mut rim: Option<Sample> = None;
    let zones: Vec<f64> = screws.iter().map(|s| s.zone(job.size_mm)).collect();
    let mut record = |part: usize, vm: f64, eq: f64, sn: f64, tau: f64, p: P, samples: &mut Vec<Sample>| {
        // (the stress round a screw's ring is the tie's own)
        let near_bc = bc.iter().any(|(r, bw)| r.distance(p) < *bw) || screws.iter().zip(&zones).any(|(s, z)| s.off_ring(p) < *z);
        let s = Sample { inner: vm, w: 0.0, vm, eq, x: p, near_bc, sn, tau, part: part as u16 };
        samples.push(s);
        if near_bc {
            if rim.is_none_or(|r| eq > r.eq) {
                rim = Some(s);
            }
            if vm > rmax {
                rmax = vm;
                rat = p;
            }
        } else {
            if vm > vmax {
                vmax = vm;
                vat = p;
            }
            let [t, j] = &mut tops[part];
            if t.is_none_or(|t| vm > t.vm) {
                *t = Some(s);
            }
            if j.is_none_or(|j| eq > j.eq) {
                *j = Some(s);
            }
            if eq > emax {
                emax = eq;
                eat = p;
                esn = sn;
                etau = tau;
                evm = vm;
                epart = part;
            }
        }
    };
    let (mut volume, mut mass_t) = (0.0, 0.0);
    let mut bolt_sum = vec![([0.0f64; 9], 0.0f64, 0usize); bolts.len()];
    let mut core_els: Vec<(P, [f64; 9], f64, usize)> = Vec::new();
    let mut sample_el: Vec<u32> = Vec::new();
    // a degenerate element (a sliver a few thousandths of its own edge thick) reads a stress that
    // is noise, its gradients being the inverse of a near-singular matrix: such a reading is no
    // peak, and is left out of the judging - counted, and its highest value kept to be said
    let (mut degenerate, mut degenerate_max) = (0usize, 0.0f64);
    let mut lin: Vec<(f64, f64, f64, P)> = Vec::new();
    for (oi, o) in outs.iter().enumerate() {
        volume += o.vol;
        mass_t += o.mass;
        let part = part_of(oi);
        bulk[part].0 += o.vol;
        bulk[part].1 += o.shell;
        if !o.judged.is_empty() && tet_quality(std::array::from_fn(|q| x[m.tets[oi][q] as usize])) <= DEGENERATE {
            degenerate += 1;
            degenerate_max = o.judged.iter().map(|s| s.0).fold(degenerate_max, f64::max);
            continue;
        }
        lin.push((o.rot.0, o.rot.1, o.vol, o.rot.2));
        for &(vm, eq, sn, tau, p, w) in &o.judged {
            record(part, vm, eq, sn, tau, p, &mut samples);
            if let Some(s) = samples.last_mut() {
                s.inner = o.inner;
                s.w = w;
            }
            sample_el.push(oi as u32);
        }
        if let Some(c) = o.core {
            core_els.push((c.0, c.1, c.2, part));
        }
        for (bi, bs) in o.bolts.iter().enumerate() {
            for k in 0..9 {
                bolt_sum[bi].0[k] += bs.0[k];
            }
            bolt_sum[bi].1 += bs.1;
            bolt_sum[bi].2 += bs.2;
        }
    }
    drop(outs);
    // the same discrete problem for another solver to check (CalculiX's input format): this
    // mesh, these held freedoms, these nodal loads; and beside it what this solve found
    if let Some(path) = j.get("export_inp").and_then(Value::as_str) {
        if !bores.is_empty() || infilled || sample_el.len() != samples.len() {
            return Err("export_inp: only a plain solid with supports and loads is written (no bolts, pins or infill)".to_string().into());
        }
        let path = std::path::PathBuf::from(path);
        export_inp(&path, x, &m.tets, &fixed, &b, e, nu, rho, if want_mass { modes } else { 0 }).map_err(|e| format!("export_inp: {e}"))?;
        // per element: its highest reading, and whether any of its points is by a support or a
        // load (or it has no sample at all - a degenerate one): such an element is not compared.
        // el_vm_judged: its highest reading among the points that ARE judged, 0 with none - an
        // element that straddles the edge of a support's zone has both.
        let mut el_vm = vec![0.0f64; m.tets.len()];
        let mut el_judged = vec![0.0f64; m.tets.len()];
        let mut el_near = vec![true; m.tets.len()];
        for &el in &sample_el {
            el_near[el as usize] = false;
        }
        for (sm, &el) in samples.iter().zip(&sample_el) {
            el_vm[el as usize] = el_vm[el as usize].max(sm.vm);
            el_near[el as usize] |= sm.near_bc;
            if !sm.near_bc {
                el_judged[el as usize] = el_judged[el as usize].max(sm.vm);
            }
        }
        let side = json!({"nodes": np, "elements": m.tets.len(), "u": u, "el_vm": el_vm, "el_near_bc": el_near, "el_vm_judged": el_judged});
        std::fs::write(path.with_extension("fem.json"), side.to_string()).map_err(|e| format!("export_inp: {e}"))?;
    }
    // THE CORE is judged on its elements' stress averaged over each element and its neighbours
    // within one element size, against its own strength (fraction^strength_exponent of the
    // solid's), and not within an element of a support or load
    if !core_els.is_empty() {
        let rad = job.size_mm;
        let key = |p: P| ((p[0] / rad).floor() as i64, (p[1] / rad).floor() as i64, (p[2] / rad).floor() as i64);
        let mut cells: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (i, c) in core_els.iter().enumerate() {
            cells.entry(key(c.0)).or_default().push(i);
        }
        for c in &core_els {
            let (mut s9, mut wsum) = ([0.0; 9], 0.0);
            let k0 = key(c.0);
            for di in -1..=1 {
                for dj in -1..=1 {
                    for dk in -1..=1 {
                        if let Some(ids) = cells.get(&(k0.0 + di, k0.1 + dj, k0.2 + dk)) {
                            for &o in ids {
                                let nb = &core_els[o];
                                let d = sub(nb.0, c.0);
                                if nb.3 != c.3 || d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > rad * rad {
                                    continue;
                                }
                                for k in 0..9 {
                                    s9[k] += nb.1[k];
                                }
                                wsum += nb.2;
                            }
                        }
                    }
                }
            }
            let sig: [[f64; 3]; 3] = std::array::from_fn(|pp| std::array::from_fn(|q| s9[3 * pp + q] / wsum));
            if bc.iter().any(|(r, bw)| r.distance(c.0) < bw.max(job.size_mm)) {
                continue;
            }
            let o = &own[c.3];
            let uq = judge_values(&sig, &o.layers).1 / o.infill.strength_ratio() * scale[c.3];
            if uq > cores[c.3].0 {
                cores[c.3] = (uq, c.0);
            }
        }
    }
    // A PRINT'S SKIN, READ ON ITS SURFACE: the strain along the outer surface (the surface
    // derivative of its own displacement, P grad(u) P), in plane stress on the tangent plane,
    // averaged over a patch one element across among points facing the same way. (A face glued to
    // another part is no free surface: there it is the whole stress.)
    if infilled {
        let glued = crate::glue::Hidden::of(&m, pairs.iter().filter(|p| p.how == crate::glue::How::Bonded));
        let face_tab = ElementKind::Tet10.faces();
        struct SkinPt {
            x: P,
            n: P,
            s: [f64; 6],
            w: f64,
            size: f64,
            part: usize,
            glued: bool,
        }
        let skin_pts: Vec<SkinPt> = m
            .bfaces
            .par_iter()
            .zip(m.bface_tet.par_iter())
            .enumerate()
            .filter(|(_, (face, _))| own[part_of_face(face)].infill.on)
            .flat_map_iter(|(fi, (face, &(tet, fl)))| {
                let part = part_of_face(face);
                let Own { lam, mu, .. } = own[part];
                let lamp = 2.0 * mu * lam / (lam + 2.0 * mu);
                let t = &m.tets[tet as usize];
                let xe: [P; 10] = std::array::from_fn(|a| x[t[a] as usize]);
                let ue: [P; 10] = std::array::from_fn(|a| disp(t[a] as usize));
                let xf: [P; 6] = face.map(|k| x[k as usize]);
                let corners = [xf[0], xf[1], xf[2]];
                let mut fsize: f64 = 0.0;
                for a in 0..3 {
                    for bb in a + 1..3 {
                        fsize = fsize.max(norm(sub(corners[a], corners[bb])));
                    }
                }
                let loc = face_tab[fl as usize];
                let mut out = Vec::new();
                for (lb, w) in quad::tri6pt() {
                    // the face's tangents, its normal and area at the point
                    let (_, p, a2) = quad::tri6_at(&xf, lb);
                    let [l0, l1, l2] = lb;
                    let dxi = [-(4.0 * l0 - 1.0), 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), 4.0 * l2, -4.0 * l2];
                    let deta = [-(4.0 * l0 - 1.0), 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * l1, 4.0 * (l0 - l2)];
                    let (mut ta, mut tb) = ([0.0; 3], [0.0; 3]);
                    for k in 0..6 {
                        for c in 0..3 {
                            ta[c] += dxi[k] * xf[k][c];
                            tb[c] += deta[k] * xf[k][c];
                        }
                    }
                    let nn = cross(ta, tb);
                    let nl = norm(nn);
                    if nl <= 0.0 {
                        continue;
                    }
                    let nv = [nn[0] / nl, nn[1] / nl, nn[2] / nl];
                    let mut lt = [0.0; 4];
                    lt[loc[0]] = l0;
                    lt[loc[1]] = l1;
                    lt[loc[2]] = l2;
                    let Some((g, _, _)) = quad::tet10_gradients(&xe, lt) else { continue };
                    let mut gu = [[0.0f64; 3]; 3];
                    for a in 0..10 {
                        for i in 0..3 {
                            for jj in 0..3 {
                                gu[i][jj] += ue[a][i] * g[a][jj];
                            }
                        }
                    }
                    let glued = glued.covers(fi, lb);
                    let pm: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|jj| if i == jj { 1.0 } else { 0.0 } - nv[i] * nv[jj]));
                    let mut gt = [[0.0f64; 3]; 3];
                    for i in 0..3 {
                        for jj in 0..3 {
                            for r in 0..3 {
                                for s2 in 0..3 {
                                    gt[i][jj] += pm[i][r] * gu[r][s2] * pm[s2][jj];
                                }
                            }
                        }
                    }
                    let et: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|jj| 0.5 * (gt[i][jj] + gt[jj][i])));
                    let trt = et[0][0] + et[1][1] + et[2][2];
                    let mut sig: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|jj| 2.0 * mu * et[i][jj] + lamp * trt * pm[i][jj]));
                    if glued {
                        let tr = gu[0][0] + gu[1][1] + gu[2][2];
                        sig = std::array::from_fn(|i| std::array::from_fn(|jj| mu * (gu[i][jj] + gu[jj][i]) + if i == jj { lam * tr } else { 0.0 }));
                    }
                    out.push(SkinPt { x: p, n: nv, s: [sig[0][0], sig[1][1], sig[2][2], sig[0][1], sig[0][2], sig[1][2]], w: 0.5 * a2 * w, size: fsize, part, glued });
                }
                out
            })
            .collect();
        let mut sizes: Vec<f64> = skin_pts.iter().map(|p| p.size).collect();
        let mut r = 1e-3;
        if !sizes.is_empty() {
            let mid = sizes.len() / 2;
            sizes.select_nth_unstable_by(mid, f64::total_cmp);
            r = sizes[mid].max(1e-3);
        }
        let key = |p: P, di: i64, dj: i64, dk: i64| ((p[0] / r).floor() as i64 + di, (p[1] / r).floor() as i64 + dj, (p[2] / r).floor() as i64 + dk);
        let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (i, p) in skin_pts.iter().enumerate() {
            grid.entry(key(p.x, 0, 0, 0)).or_default().push(i);
        }
        for p in &skin_pts {
            let Own { infill, layers, .. } = own[p.part];
            let rr = if p.size > infill.shell_mm { p.size } else { 0.0 };
            let sig_of = |s: &[f64; 6]| [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]];
            if rr <= 0.0 {
                let (vm, eq, sn, tau) = judge_values(&sig_of(&p.s), &layers);
                record(p.part, vm, eq * scale[p.part], sn, tau, p.x, &mut samples);
                continue;
            }
            let reach = (rr / r).ceil() as i64;
            let (mut acc, mut ws) = ([0.0f64; 6], 0.0);
            for di in -reach..=reach {
                for dj in -reach..=reach {
                    for dk in -reach..=reach {
                        if let Some(ids) = grid.get(&key(p.x, di, dj, dk)) {
                            for &id in ids {
                                let o = &skin_pts[id];
                                let d = sub(o.x, p.x);
                                if o.part != p.part || o.glued != p.glued || d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > rr * rr || o.n[0] * p.n[0] + o.n[1] * p.n[1] + o.n[2] * p.n[2] < 0.866 {
                                    continue;
                                }
                                for c in 0..6 {
                                    acc[c] += o.w * o.s[c];
                                }
                                ws += o.w;
                            }
                        }
                    }
                }
            }
            if ws <= 0.0 {
                continue;
            }
            for c in acc.iter_mut() {
                *c /= ws;
            }
            let (vm, eq, sn, tau) = judge_values(&sig_of(&acc), &layers);
            record(p.part, vm, eq * scale[p.part], sn, tau, p.x, &mut samples);
        }
    }
    let mut bolts_out = Map::new();
    for (bt, (s, w, cnt)) in bolts.iter().zip(&bolt_sum) {
        if *cnt == 0 {
            bolts_out.insert(
                bt.name.clone(),
                json!({"status": "NO_MATERIAL", "why": format!("nothing within {:.6} mm of [{:.6}, {:.6}, {:.6}] - is the bolt on the solid?", bt.r, bt.at[0], bt.at[1], bt.at[2])}),
            );
            continue;
        }
        let mut trac = [0.0; 3];
        for pp in 0..3 {
            for q in 0..3 {
                trac[pp] += s[3 * pp + q] / w * bt.ax[q];
            }
        }
        let axial = trac[0] * bt.ax[0] + trac[1] * bt.ax[1] + trac[2] * bt.ax[2];
        let shear = norm([trac[0] - axial * bt.ax[0], trac[1] - axial * bt.ax[1], trac[2] - axial * bt.ax[2]]);
        let area = std::f64::consts::PI / 4.0 * ((1.6 * bt.d).powi(2) - (1.1 * bt.d).powi(2));
        bolts_out.insert(
            bt.name.clone(),
            json!({"status": "OK", "at_mm": v3(bt.at, 2), "axis": v3(bt.ax, 4), "d_mm": bt.d, "sampled_points": cnt, "radius_mm": bt.r,
                   "axial_stress_mpa": round_to(axial, 3), "shear_stress_mpa": round_to(shear, 3), "annulus_mm2": round_to(area, 1),
                   "axial_n": round_to(axial * area, 1), "shear_n": round_to(shear * area, 1)}),
        );
    }
    let mut probes_out = Map::new();
    for (i, pj) in j.get("probes").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let bad = || Refusal(format!("probe {i}: give {{\"name\": \"tip\", \"at\": [x, y, z]}} or a bare [x, y, z], in mm"), None);
        let (at, name) = if pj.is_array() {
            (arr3(Some(pj)).ok_or_else(bad)?, format!("probe{i}"))
        } else {
            let at = arr3(pj.get("at")).ok_or_else(bad)?;
            (at, pj.get("name").and_then(Value::as_str).map(String::from).unwrap_or(format!("probe{i}")))
        };
        let (best, bd) = x.iter().enumerate().map(|(k, p)| (k, norm(sub(*p, at)))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0));
        let ud = disp(best);
        // the stress tensor at that node: the mean of its elements' values AT the node, by
        // their size
        let (mut sig, mut wsum) = ([0.0f64; 6], 0.0f64);
        for tet in &m.tets {
            let Some(a) = tet.iter().position(|&k| k as usize == best) else { continue };
            let xe: [P; 10] = std::array::from_fn(|q| x[tet[q] as usize]);
            let mut nl = [0.0f64; 4];
            if a < 4 {
                nl[a] = 1.0;
            } else {
                let (p0, p1) = quad::TET10_EDGES[a - 4];
                nl[p0] = 0.5;
                nl[p1] = 0.5;
            }
            let Some((g, p, det)) = quad::tet10_gradients(&xe, nl) else { continue };
            let (lam_p, mu_p, _) = mat.at_in(mat.whole(tet, &xe), p);
            let mut gu = [[0.0f64; 3]; 3];
            for q in 0..10 {
                let k = tet[q] as usize;
                for r in 0..3 {
                    for c in 0..3 {
                        gu[r][c] += u[3 * k + r] * g[q][c];
                    }
                }
            }
            let tr = gu[0][0] + gu[1][1] + gu[2][2] - 3.0 * adt;
            let s = [2.0 * mu_p * (gu[0][0] - adt) + lam_p * tr, 2.0 * mu_p * (gu[1][1] - adt) + lam_p * tr, 2.0 * mu_p * (gu[2][2] - adt) + lam_p * tr,
                     mu_p * (gu[0][1] + gu[1][0]), mu_p * (gu[0][2] + gu[2][0]), mu_p * (gu[1][2] + gu[2][1])];
            let w = det.abs();
            wsum += w;
            for c in 0..6 {
                sig[c] += w * s[c];
            }
        }
        if wsum > 0.0 {
            sig.iter_mut().for_each(|v| *v /= wsum);
        }
        let (d0, d1, d2) = (sig[0] - sig[1], sig[1] - sig[2], sig[2] - sig[0]);
        let vm_p = (0.5 * (d0 * d0 + d1 * d1 + d2 * d2) + 3.0 * (sig[3] * sig[3] + sig[4] * sig[4] + sig[5] * sig[5])).sqrt();
        probes_out.insert(name, json!({"node_mm": v3(x[best], 2), "off_by_mm": round_to(bd, 2), "u_mm": v3(ud, 5), "u_mag_mm": round_to(norm(ud), 5),
            "stress_mpa": {"xx": round_to(sig[0], 4), "yy": round_to(sig[1], 4), "zz": round_to(sig[2], 4), "xy": round_to(sig[3], 4), "xz": round_to(sig[4], 4), "yz": round_to(sig[5], 4)},
            "von_mises_mpa": round_to(vm_p, 4)}));
    }
    let work: f64 = (0..n).map(|d| bload[d] * u[d]).sum();
    if vmax < 0.0 {
        // all of a small part is within the bands: its peak is the rim's
        vmax = rmax;
        vat = rat;
    }
    if emax < 0.0 {
        if let Some(r) = rim {
            (emax, eat, esn, etau, evm, epart) = (r.eq, r.x, r.sn, r.tau, r.vm, r.part as usize);
        }
    }
    timings.insert("stress".into(), json!(ms(tr)));
    crate::prof::add("stress", ms(tr));

    // ---- BEARING AND TEAR-OUT at each bolt and pin: the force the pin puts on the part, the
    // bearing pressure on the projected bore (d x engaged length) against the yield, and the
    // shear on the two ligaments to the nearest free surface along that force against
    // yield/sqrt(3)
    if !bores.is_empty() {
        let tris: Vec<[P; 3]> = m.bfaces.iter().map(|f| [x[f[0] as usize], x[f[1] as usize], x[f[2] as usize]]).collect();
        for bo in &bores {
            let mut force = [0.0f64; 3];
            let (mut on, mut all) = (0usize, 0usize);
            for &fi in &bo.faces {
                let face = &m.bfaces[fi];
                let xf: [P; 6] = face.map(|k| x[k as usize]);
                let act = &bo.active[&fi];
                for (q, (lb, w)) in tri.iter().enumerate() {
                    all += 1;
                    if !act[q] {
                        continue;
                    }
                    on += 1;
                    let (sh, p, a2) = quad::tri6_at(&xf, *lb);
                    let nor = radial_normal(bo, p);
                    let mut uv = [0.0; 3];
                    for a in 0..6 {
                        for c in 0..3 {
                            uv[c] += sh[a] * u[3 * face[a] as usize + c];
                        }
                    }
                    let un = uv[0] * nor[0] + uv[1] * nor[1] + uv[2] * nor[2];
                    let wq = 0.5 * a2 * w;
                    for k in 0..3 {
                        force[k] -= kspring * un * nor[k] * wq;
                    }
                }
            }
            let t = (bo.hi_axial - bo.lo_axial).max(1e-6);
            let fa = force[0] * bo.ax[0] + force[1] * bo.ax[1] + force[2] * bo.ax[2];
            let fr = [force[0] - fa * bo.ax[0], force[1] - fa * bo.ax[1], force[2] - fa * bo.ax[2]];
            let fr_mag = norm(fr);
            let bearing = fr_mag / (bo.d * t);
            let mut edge = 1e300f64;
            if fr_mag > 0.0 {
                let mid = 0.5 * (bo.lo_axial + bo.hi_axial);
                let o = [bo.at[0] + mid * bo.ax[0], bo.at[1] + mid * bo.ax[1], bo.at[2] + mid * bo.ax[2]];
                let dir = [fr[0] / fr_mag, fr[1] / fr_mag, fr[2] / fr_mag];
                let skip = 0.5 * bo.d + (RTOL_OF * bo.d).max(0.3);
                for tr3 in &tris {
                    let (e1, e2, tv) = (sub(tr3[1], tr3[0]), sub(tr3[2], tr3[0]), sub(o, tr3[0]));
                    let pv = cross(dir, e2);
                    let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
                    if det.abs() < 1e-14 {
                        continue;
                    }
                    let uu = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det;
                    if !(0.0..=1.0).contains(&uu) {
                        continue;
                    }
                    let qv = cross(tv, e1);
                    let vv = (dir[0] * qv[0] + dir[1] * qv[1] + dir[2] * qv[2]) / det;
                    if vv < 0.0 || uu + vv > 1.0 {
                        continue;
                    }
                    let tt = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
                    if tt > skip && tt < edge {
                        edge = tt;
                    }
                }
            }
            let lig = if edge < 1e299 { edge - 0.5 * bo.d } else { 0.0 };
            let tear = if lig > 0.0 { fr_mag / (2.0 * t * lig) } else { 0.0 };
            // (the yield of the part it goes through)
            let yield_ = bo.faces.first().map_or(yield_, |&f| own[part_of(m.bface_tet[f].0 as usize)].y);
            let (allow_b, allow_t) = (yield_, yield_ / 3f64.sqrt());
            let (mut sf, mut decides) = (1e300f64, String::new());
            if yield_ > 0.0 && bearing > 0.0 {
                sf = allow_b / bearing;
                decides = "bearing".into();
            }
            if yield_ > 0.0 && tear > 0.0 && allow_t / tear < sf {
                sf = allow_t / tear;
                decides = "tear-out".into();
            }
            supports_out.insert(
                bo.name.clone(),
                json!({"kind": bo.kind, "d_mm": bo.d, "axis": v3(bo.ax, 4), "engaged_mm": round_to(t, 2),
                       "in_contact": round_to(if all > 0 { on as f64 / all as f64 } else { 0.0 }, 3),
                       "force_on_part_n": v3(force, 2), "radial_n": round_to(fr_mag, 2), "axial_n": round_to(fa, 2),
                       "bearing_mpa": round_to(bearing, 3), "bearing_allow_mpa": round_to(allow_b, 2),
                       "edge_mm": if edge < 1e299 { json!(round_to(edge, 2)) } else { Value::Null },
                       "tear_out_mpa": round_to(tear, 3), "tear_out_allow_mpa": round_to(allow_t, 2),
                       "safety": if sf < 1e299 { json!(round_to(sf, 3)) } else { Value::Null },
                       "decides": if decides.is_empty() { Value::Null } else { json!(decides) },
                       "contact_rounds": rounds, "contact_settled": settled}),
            );
        }
    }

    let mut linear = json!({"dofs": info.dofs, "nonzeros": info.nonzeros, "linear_solver": info.solver});
    if let Some(f) = info.factor_mb {
        linear["factor_mb"] = json!(round_to(f, 1));
    }
    if info.iterations > 0 {
        linear["iterations"] = json!(info.iterations);
    }
    if let Some(s) = &info.modes_skipped {
        linear["modes_skipped"] = json!(s);
    }
    if let Some(s) = &info.gpu_skipped {
        linear["gpu_skipped"] = json!(s);
    }
    let corners = {
        let mut seen = vec![false; np];
        for t in &m.tets {
            for &k in &t[..4] {
                seen[k as usize] = true;
            }
        }
        seen.iter().filter(|s| **s).count()
    };
    // a print's layers and its infill, each told in the part's own stresses
    let layers_told = |p: usize, max: f64, at: P, sn: f64, tau: f64, vm: f64| {
        let l = &own[p].layers;
        json!({"across_layers_factor": if l.on { json!(l.f) } else { Value::Null }, "print_dir": if l.known { v3(l.n, 4) } else { Value::Null },
               "max_equivalent_mpa": round_to(max, 3), "at_mm": v3(at, 2), "normal_mpa": round_to(sn, 3),
               "shear_mpa": round_to(tau, 3), "von_mises_there_mpa": round_to(vm, 3), "governs": max > vm * scale[p] * (1.0 + 1e-9)})
    };
    let infill_told = |p: usize| {
        let (o, (most, at), (vol, shell)) = (&own[p], cores[p], bulk[p]);
        if !o.infill.on {
            return Value::Null;
        }
        let most = most / scale[p];
        json!({"fraction": o.infill.fraction, "shell_mm": o.infill.shell_mm,
               "core_equivalent_mpa": round_to(most.max(0.0), 3), "core_at_mm": v3(at, 2),
               "core_safety": if o.y > 0.0 && most > 0.0 { json!(round_to(o.y / most, 3)) } else { Value::Null },
               "note": "the skin is judged on its surface, the core against its own strength",
               "core_stiffness_ratio": round_to(o.infill.stiffness_ratio(), 4), "core_strength_ratio": round_to(o.infill.strength_ratio(), 4),
               "shell_volume_share": round_to(if vol > 0.0 { shell / vol } else { 0.0 }, 3)})
    };
    let worst_core = (0..own.len()).filter(|p| own[*p].infill.on).max_by(|a, b| cores[*a].0.total_cmp(&cores[*b].0));
    let mut result = json!({
        "status": "OK",
        "nodes": corners,
        "elements": m.tets.len(),
        "dofs": n,
        "fixed_dofs": nfixed,
        "max_displacement_mm": round_to(umax2.max(0.0).sqrt(), 5),
        "max_displacement_at_mm": v3(x[unode], 2),
        "max_von_mises_mpa": round_to(vmax, 3),
        // elements too thin to read a stress from, left out of every peak here
        "degenerate_elements": {"count": degenerate, "highest_reading_mpa": round_to(degenerate_max, 3), "quality_at_most": DEGENERATE},
        "linearity": linearity_of(&lin),
        "max_von_mises_at_mm": v3(vat, 2),
        "safety_factor": if yield_ > 0.0 && emax > 0.0 { json!(round_to(yield_ / emax, 3)) } else { Value::Null },
        "at_supports_and_loads": {"max_von_mises_mpa": round_to(rmax.max(0.0), 3), "at_mm": v3(rat, 2),
            "note": "the rim of a perfectly rigid support or a uniform load: an idealisation whose stress rises as the mesh refines - not used for the safety factor"},
        "layers": if layered { layers_told(epart, emax, eat, esn, etau, evm) } else { Value::Null },
        "probes": probes_out,
        "supports": supports_out,
        "loads": loads_out,
        "bolts": bolts_out,
        "frequencies_hz": freqs,
        "buckling": buckling,
        "load_displacement_mm": if fsum > 0.0 { round_to(work / fsum, 7) } else { 0.0 },
        "mass_kg": if rho > 0.0 { json!(round_to(mass_t * 1000.0, 4)) } else { Value::Null },
        "infill": worst_core.map_or(Value::Null, infill_told),
        "volume_mm3": round_to(volume, 1),
        "bounds_mm": bounds,
        "mesh_size_mm": job.size_mm,
        "input": input_of(job, &m),
        "timings_ms": timings,
        "solvers": {"mesh": "FieldCraft tetrahedral mesher (in process)", "fem": "mechfaber-fem", "linear_algebra": "faer"},
        "linear_solve": linear,
        "mesh": {"elements_across_walls": m.walls, "surface_as_given_because": m.as_given, "min_dihedral_deg": round_to(m.min_dihedral, 2), "slivers": m.slivers, "straightened": m.straightened, "unsnapped": m.unsnapped,
                 "stages_ms": {"surface": round_to(m.stages_ms[0], 1), "cdt": round_to(m.stages_ms[1], 1), "quality": round_to(m.stages_ms[2], 1)},
                 "surface_triangles": m.surface_triangles},
    });
    if let Some(rp) = &m.repaired {
        result["surface_repair"] = json!({"triangles_turned_over": rp.flipped, "shells_turned": rp.pieces_turned, "gaps_stitched": rp.stitched, "slivers_removed": rp.caps_removed, "internal_walls_removed": rp.walls_removed, "pinches_parted": rp.pinches_parted,
            "note": "the host's tessellation could not bound a volume mesh as given; it was put right before meshing"});
        if rp.pinches_parted > 0 {
            result["surface_repair"]["pinch_note"] = json!(format!(
                "the solid's material meets itself only along a line at {} points (two parts touching edge to edge); it was parted there by a slit, since such a contact carries no load. If the parts are meant to be joined, give them a face in common",
                rp.pinches_parted
            ));
        }
    }
    if let Some((pairs, refused)) = m.bonded.as_ref().filter(|_| !apart) {
        result["bonded"] = json!({"solids": job.surfaces.len(), "face_pairs": pairs, "refused": refused,
            "note": "touching faces meshed on one triangulation, their nodes merged: the solids are one part there"});
    }
    if apart {
        result["joins"] = json!(glue.told(&names, &u)?);
        // (a part's safety is the lower of its surface's or solid's, by its layers too, and its infill's)
        result["parts"] = json!((0..names.len()).map(|p| {
            let (o, [t, j]) = (&own[p], &tops[p]);
            let most = j.map_or(0.0, |j| j.eq).max(cores[p].0) / scale[p];
            json!({"part": names[p], "yield_mpa": if o.y > 0.0 { json!(o.y) } else { Value::Null }, "max_von_mises_mpa": t.map(|t| round_to(t.vm, 3)), "at_mm": t.map(|t| v3(t.x, 2)),
                   "safety_factor": if o.y > 0.0 && most > 0.0 { json!(round_to(o.y / most, 3)) } else { Value::Null },
                   "layers": j.filter(|_| o.layers.on).map(|j| { let mut l = layers_told(p, j.eq, j.x, j.sn, j.tau, j.vm); l["max_equivalent_mpa"] = json!(round_to(j.eq / scale[p], 3)); l }),
                   "infill": infill_told(p)})
        }).collect::<Vec<_>>());
        for (key, p) in [("layers", Some(epart)), ("infill", worst_core)] {
            if let (Some(p), true) = (p, result[key].is_object()) {
                result[key]["part"] = json!(names[p]);
            }
        }
        if !screws.is_empty() {
            let mut each = crate::screws::told(&screws, &names, &rings.iter().map(|r| r[0].normal).collect::<Vec<_>>(), &bolted.forces(&u));
            for ((o, r), z) in each.iter_mut().zip(&rings).zip(&zones) {
                o["ring_share"] = json!(r.each_ref().map(|r| round_to(r.share.min(1.0), 3)));
                o["left_out_mm"] = json!(round_to(*z, 3));
            }
            result["screws"] = json!(each);
            result["not_covered"] = json!([crate::screws::NOT_COVERED]);
        }
        if scale.iter().any(|s| (s - 1.0).abs() > 1e-12) {
            result["stress_scaled_to_yield_mpa"] = json!(yield_);
        }
    }
    if one_axis {
        result["held_on_one_axis"] = json!({"pins": bores.iter().map(|b| b.name.clone()).collect::<Vec<_>>(),
            "note": "the part is free to turn about these pins' axis: judged for stress and bearing only - buckling is not run, and displacement and the first mode include that free turn"});
    }
    drop(mat);
    Ok(Pass { result, samples, solved: piece.is_none().then_some((m, u)), areas, bores: extents })
}

/// How far apart two parts' faces can lie and still touch: twice the coarser tessellation's tolerance.
pub fn reach_of(job: &Job) -> f64 {
    job.surfaces.iter().map(|s| 2.0 * s.chordal).fold(1e-6, f64::max)
}

fn fc_solver(j: &Value) -> bool {
    j.get("solver").and_then(Value::as_str) == Some("fieldcraft")
}

/// Every part must hang on a support by bonds and screws.
fn held(names: &[String], joins: &[crate::glue::Join], screws: &[crate::screws::Screw], m: &TetMesh, fixed: &[bool], bores: impl Iterator<Item = usize>) -> Result<(), String> {
    let group = crate::glue::groups(names.len(), crate::glue::bonds(joins).chain(screws.iter().map(|s| s.parts)));
    let mut has = vec![false; names.len()];
    for (k, p) in m.node_part.iter().enumerate() {
        has[group[*p as usize]] |= fixed[3 * k..3 * k + 3].iter().any(|f| *f);
    }
    for f in bores {
        has[group[m.node_part[m.bfaces[f][0] as usize] as usize]] = true;
    }
    let loose: Vec<String> = names.iter().zip(&group).filter(|(_, g)| !has[**g]).map(|(n, _)| format!("'{n}'")).collect();
    if loose.is_empty() { Ok(()) } else { Err(format!("nothing holds {}: no support is on it, and no bond or screw joins it to a part that has one", loose.join(", "))) }
}

// ------------------------------------------------------------------ the checks

fn mesh_check(job: &Job, res: &mut Value) {
    let j = &job.j;
    if !flag(j, "verify_mesh", true) {
        return;
    }
    // the finer mesh is half the size, or as fine as keeps its factor under verify_mesh_max_mb:
    // the factor grows about as the refinement to the 4.8th power
    let dofs = res["dofs"].as_f64().unwrap_or(1.0);
    let cap_mb = num(j, "verify_mesh_max_mb", 1000.0);
    let mut ratio = 2.0f64.min((num(j, "verify_mesh_max_dofs", 2.5e5) / dofs.max(1.0)).cbrt());
    if let Some(f) = res["linear_solve"]["factor_mb"].as_f64() {
        ratio = 2.0f64.min((cap_mb / f.max(1.0)).powf(1.0 / 4.8));
    }
    if res["linear_solve"]["linear_solver"].as_str().unwrap_or("").starts_with("conjugate") {
        res["mesh_check"] = json!({"status": "SKIPPED", "why": "the mesh was solved iteratively (too big to factorise, or asked so); a finer one would be slower still. Displacement and frequencies may read a few percent stiff"});
        return;
    }
    if ratio < 1.25 {
        res["mesh_check"] = json!({"status": "SKIPPED", "why": format!("the mesh already has {} unknowns; a finer one would pass the check's memory cap (verify_mesh_max_mb). Displacement and frequencies may read a few percent stiff", dofs as i64)});
        return;
    }
    let tm = Instant::now();
    let mut jf = job.clone();
    jf.size_mm = job.size_mm / ratio;
    jf.j["buckling"] = json!(false);
    match fea_pass(&jf, &[], false, None) {
        Ok(pf) => {
            let xr = &pf.result;
            let pct = |coarse: f64, fine: f64| if fine != 0.0 { (fine - coarse) / fine.abs() * 100.0 } else { 0.0 };
            let du = pct(res["max_displacement_mm"].as_f64().unwrap_or(0.0), xr["max_displacement_mm"].as_f64().unwrap_or(0.0));
            let mut df = 0.0;
            if let (Some(a), Some(bf)) = (res["frequencies_hz"].as_array(), xr["frequencies_hz"].as_array()) {
                if !a.is_empty() && !bf.is_empty() {
                    df = pct(a[0].as_f64().unwrap_or(0.0), bf[0].as_f64().unwrap_or(0.0));
                }
            }
            let ok = du.abs() <= 3.0 && df.abs() <= 2.0;
            let mut mc = json!({"status": if ok { "CONVERGED" } else { "ESTIMATE" }, "fine_size_mm": round_to(jf.size_mm, 3), "refinement": round_to(ratio, 2),
                                "elements": xr["elements"], "dofs": xr["dofs"],
                                "coarse": {"max_displacement_mm": res["max_displacement_mm"], "frequencies_hz": res["frequencies_hz"]},
                                "displacement_change_pct": round_to(du, 1), "frequency_change_pct": round_to(df, 1), "ms": ms(tm)});
            if !ok {
                mc["note"] = json!(format!("displacement moved {}% and the first frequency {}% when the mesh was refined: the figures are the finer mesh's and may still be off by about as much (displacement low, frequencies high) - a smaller size_mm narrows it",
                    &format!("{:.6}", round_to(du, 1))[..5.min(format!("{:.6}", round_to(du, 1)).len())], &format!("{:.6}", round_to(df, 1))[..5.min(format!("{:.6}", round_to(df, 1)).len())]));
            }
            for key in ["max_displacement_mm", "max_displacement_at_mm", "probes", "bolts", "load_displacement_mm"] {
                res[key] = xr[key].clone();
            }
            if xr["frequencies_hz"].is_array() {
                res["frequencies_hz"] = xr["frequencies_hz"].clone();
            } else if res["frequencies_hz"].as_array().is_some_and(|a| !a.is_empty()) {
                mc["frequencies_from"] = json!("the first mesh - the finer one was too big to factorise for the modes in the memory budget");
            }
            res["mesh_check"] = mc;
            res["timings_ms"]["mesh_check"] = json!(ms(tm));
        }
        Err(Refusal(e, _)) => res["mesh_check"] = json!({"status": "NOT_CHECKED", "why": format!("the finer mesh failed: {e}")}),
    }
}

/// How far from a peak the critical-distance stress round it is looked for, in that distance: the same on
/// every mesh, and refined with the peak.
const AROUND: f64 = 0.75;

/// The error (%) the governing stress is left with, where one more refinement can bring it there.
const CLOSE: f64 = 1.5;

/// How far a piece reaches from its spot, in the job's element size: what the finer mesh changes at the spot
/// must have died out at the cut.
const REACH: f64 = 5.0;

/// The whole part as its first pass left it: pieces of it are cut out, and held by its displacements.
struct Whole<'a> {
    job: &'a Job,
    parts: Vec<crate::mesh::Sound>,
    /// The parts' names, and whether each is a mesh of its own.
    names: Vec<String>,
    apart: bool,
    fields: Vec<crate::piece::Field>,
    areas: HashMap<String, f64>,
    bores: HashMap<String, (f64, f64)>,
}

impl<'a> Whole<'a> {
    /// None where it is asked for the old way, or by another solver.
    fn of(job: &'a Job, first: &mut Pass) -> Option<Whole<'a>> {
        let j = &job.j;
        let some = |k: &str| j.get(k).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()));
        if some("export_inp") || fc_solver(j) || !mesh::resurfacing() || std::env::var("MECHFABER_FEM_PIECES").as_deref() == Ok("0") {
            return None;
        }
        let parts = job.surfaces.par_iter().map(mesh::sound_of).collect::<Result<Vec<_>, _>>().ok()?;
        let names = part_names(job).ok()?;
        let (m, u) = first.solved.take()?;
        Some(Whole { job, parts, names, apart: !m.node_part.is_empty(), fields: crate::piece::Field::each(m, u), areas: first.areas.clone(), bores: first.bores.clone() })
    }

    /// How far a piece round `c` goes down and up each axis: `half`, and on to where no screw is cut through.
    fn reach(&self, c: P, half: f64, give: f64) -> Result<[[f64; 2]; 3], String> {
        let mut out = [[half; 2]; 3];
        if !self.apart {
            return Ok(out);
        }
        let screws = crate::screws::parse(&self.job.j, &self.names)?;
        loop {
            let before = out;
            for s in &screws {
                let off = sub(s.at, c);
                let side = |k: usize| usize::from(off[k] > 0.0);
                if (0..3).any(|k| off[k].abs() > out[k][side(k)] + give + s.r_out) {
                    continue;
                }
                for k in 0..3 {
                    let to = &mut out[k][side(k)];
                    *to = to.max(off[k].abs() + s.r_out + 0.55 * self.job.size_mm);
                }
            }
            if out == before {
                return Ok(out);
            }
        }
    }

    /// The job as a piece has it: the joins of the parts it has, and the screws that are wholly in it.
    fn job_of(&self, kept: &[usize], c: P, planes: &[(usize, f64)]) -> Result<Job, String> {
        let mut job = self.job.clone();
        if !self.apart {
            return Ok(job);
        }
        let has = |v: &Value| v.get("parts").and_then(Value::as_array).is_some_and(|a| a.iter().all(|n| kept.iter().any(|&i| n.as_str() == Some(&self.names[i]))));
        if let Some(Value::Array(a)) = job.j.get_mut("joins") {
            a.retain(&has);
        }
        let mut keep = Vec::new();
        for (s, v) in crate::screws::parse(&self.job.j, &self.names)?.iter().zip(self.job.j.get("screws").and_then(Value::as_array).into_iter().flatten()) {
            // (how far inside each plane it lies)
            let deep = planes.iter().map(|&(k, at)| (at - s.at[k]) * (at - c[k]).signum()).fold(f64::INFINITY, f64::min);
            if deep < -s.r_out {
                continue;
            }
            if deep < s.r_out + 0.5 * self.job.size_mm || !has(v) {
                return Err(format!("the cut runs through screw '{}'", s.id));
            }
            keep.push(v.clone());
        }
        if job.j.get("screws").is_some_and(Value::is_array) {
            job.j["screws"] = Value::Array(keep);
        }
        Ok(job)
    }

    /// The piece round `s`, refined there and solved; and how far from `s.c` its readings are taken.
    fn piece(&self, s: &FineSpot) -> Result<(Pass, f64), Refusal> {
        let size = self.job.size_mm;
        let reach = std::env::var("MECHFABER_FEM_PIECE_REACH").ok().and_then(|v| v.parse().ok()).unwrap_or(REACH);
        let (hmin, locals) = sizes_for(self.job, &[*s])?;
        let mut why = Refusal::from("no piece was cut".to_string());
        for wider in [1.0, 1.35, 1.8] {
            let half = (reach * size).max(4.0 * s.r) * wider;
            let t = Instant::now();
            let mesh_it = || -> Result<_, Refusal> {
                let (cuts, planes) = crate::piece::cut(&self.parts, s.c, self.reach(s.c, half, 0.3 * size)?, 0.3 * size)?.ok_or("the piece is the whole part".to_string())?;
                let kept: Vec<usize> = cuts.iter().map(|c| c.0).collect();
                let mut job = self.job_of(&kept, s.c, &planes)?;
                let names: Vec<String> = kept.iter().map(|&i| self.names[i].clone()).collect();
                let m = if let ([(_, c)], false) = (&cuts[..], self.apart) {
                    mesh::mesh_soup(&c.soup, &c.by_face, size, hmin, &locals, &job.how, &[])?
                } else {
                    let surfaces: Vec<FeaSurface> = cuts
                        .into_iter()
                        .map(|(i, c)| {
                            let x = &c.soup.positions;
                            let end = |f: fn(f64, f64) -> f64| [0, 1, 2].map(|k| x.iter().map(|p| p[k]).reduce(f).unwrap_or(0.0));
                            FeaSurface { bounds: (end(f64::min), end(f64::max)), positions: c.soup.positions, triangles: c.soup.triangles, tri_face: c.soup.tri_face, weld_distance: 0.0, analytic: c.by_face, volume: None, chordal: self.job.surfaces[i].chordal, prepared: Default::default() }
                        })
                        .collect();
                    let refs: Vec<&FeaSurface> = surfaces.iter().collect();
                    match mesh::mesh_bonded(&refs, &names, size, hmin, &locals, &job.how, self.apart) {
                        Ok(m) => m.0,
                        // solids that are one mesh in the whole, and whose cut faces do not go together so
                        Err(e) if !self.apart => {
                            let m = mesh::mesh_bonded(&refs, &names, size, hmin, &locals, &job.how, true).map_err(|_| e)?.0;
                            job.j["joins"] = crate::glue::all_bonded(&m, &names, reach_of(self.job));
                            m
                        }
                        Err(e) => return Err(e),
                    }
                };
                Ok((m, planes, kept, names, job))
            };
            let made = mesh_it();
            let meshed = ms(t);
            let r = made.and_then(|(m, planes, kept, names, job)| {
                let held = crate::piece::Held { planes: &planes, fields: &self.fields, parts: &kept, names: &names, areas: &self.areas, bores: &self.bores };
                let mut p = pass_on(&job, &[], true, Some((m, meshed)), Some(&held))?;
                p.samples.iter_mut().for_each(|q| q.part = if self.apart { kept[q.part as usize] as u16 } else { 0 });
                Ok(p)
            });
            match r {
                Ok(p) => {
                    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                        eprintln!("piece: {:.3} mm at {:?}, {} elements, meshed in {meshed:.0} ms of {:.0}: {} {}", s.h, s.c, p.result["elements"], ms(t), p.result["timings_ms"], p.result["mesh"]);
                    }
                    return Ok((p, 0.6 * half));
                }
                Err(e) => {
                    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                        eprintln!("the piece within {half:.2} mm of {:?}: {}", s.c, e.0.chars().take(300).collect::<String>());
                    }
                    why = e;
                }
            }
        }
        Err(why)
    }
}

/// The part's readings, with each piece's in place of the first mesh's near its spot (its place, how far
/// its readings go, its element size, and they).
fn pieced(first: &Pass, pieces: &[(P, f64, f64, Pass)]) -> Vec<Sample> {
    let d2 = |a: P, b: P| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
    // whose a place is: the finest that reaches so far, and of those the nearest
    let whose = |x: P| (0..pieces.len()).filter(|&i| d2(x, pieces[i].0) <= pieces[i].1 * pieces[i].1).min_by(|&a, &b| pieces[a].2.total_cmp(&pieces[b].2).then(d2(x, pieces[a].0).total_cmp(&d2(x, pieces[b].0))));
    let mut out: Vec<Sample> = first.samples.iter().filter(|s| whose(s.x).is_none()).copied().collect();
    for (i, p) in pieces.iter().enumerate() {
        out.extend(p.3.samples.iter().filter(|s| whose(s.x) == Some(i)));
    }
    out
}

/// Each part's own highest stresses, told again from the readings with the pieces' among them.
fn parts_of(pass: &mut Pass, job: &Job) {
    let yield_ = job.j.get("material").map_or(0.0, |m| num(m, "yield_mpa", 0.0));
    let samples = &pass.samples;
    for (p, told) in pass.result.get_mut("parts").and_then(Value::as_array_mut).into_iter().flatten().enumerate() {
        let most = |key: &dyn Fn(&Sample) -> f64| samples.iter().filter(|s| s.part as usize == p && !s.near_bc).max_by(|a, b| key(a).total_cmp(&key(b)));
        let (Some(t), Some(j)) = (most(&|s| s.vm), most(&|s| s.eq)) else { continue };
        let y = told["yield_mpa"].as_f64().unwrap_or(0.0);
        // (its readings count by its share of its own yield)
        let own = if yield_ > 0.0 && y > 0.0 { j.eq * y / yield_ } else { j.eq };
        told["max_von_mises_mpa"] = json!(round_to(t.vm, 3));
        told["at_mm"] = v3(t.x, 2);
        if y > 0.0 && own > 0.0 {
            told["safety_factor"] = json!(round_to((y / own).min(told["infill"]["core_safety"].as_f64().unwrap_or(f64::INFINITY)), 3));
        }
        if told["layers"].is_object() {
            let l = &mut told["layers"];
            l["max_equivalent_mpa"] = json!(round_to(own, 3));
            l["at_mm"] = v3(j.x, 2);
            l["normal_mpa"] = json!(round_to(j.sn, 3));
            l["shear_mpa"] = json!(round_to(j.tau, 3));
            l["von_mises_there_mpa"] = json!(round_to(j.vm, 3));
            l["governs"] = json!(own > j.vm * (1.0 + 1e-9));
        }
    }
}

fn stress_check(job: &Job, first: &mut Pass, res: &mut Value) {
    let mut whole = if flag(&job.j, "verify_stress", true) { Whole::of(job, first) } else { None };
    // A SHARP INSIDE CORNER is too much for the first mesh, which is too stiff round it: a piece held by that mesh
    // reads the stress at the corner some 3 to 5 % low. Where that could decide, the pieces are held by the whole
    // part refined round its spots: of joined solids always, of one where a corner comes within 15 % of the verdict.
    let joined = whole.as_ref().is_some_and(|w| w.parts.len() > 1);
    let given = res.clone();
    stress_read(job, first, &mut whole, joined, res);
    let near = {
        let c = &res["stress_check"];
        let last = |s: &Value| s["critical_distance"]["readings_mpa"].as_array().and_then(|a| a.last()).and_then(Value::as_f64);
        c["judged"]["mpa"].as_f64().is_some_and(|by| c["spots"].as_array().into_iter().flatten().any(|s| s["state"] == "singular" && last(s).is_some_and(|v| v >= 0.85 * by)))
    };
    if whole.is_some() && !joined && near {
        let ms = res["stress_check"]["ms"].as_f64().unwrap_or(0.0);
        *res = given;
        stress_read(job, first, &mut whole, true, res);
        let all = json!(round_to(ms + res["stress_check"]["ms"].as_f64().unwrap_or(0.0), 1));
        res["stress_check"]["ms"] = all;
    }
}

/// `held_finer`: the pieces are held by the whole part refined round its spots, not by the first pass.
fn stress_read(job: &Job, first: &Pass, whole: &mut Option<Whole>, held_finer: bool, res: &mut Value) {
    let j = &job.j;
    if !flag(j, "verify_stress", true) {
        res["stress_check"] = json!({"status": "SKIPPED"});
        return;
    }
    let tc = Instant::now();
    let h = job.size_mm;
    let rr = (1.5 * h).max(2.0);
    let mut body: Vec<&Sample> = first.samples.iter().filter(|s| !s.near_bc).collect();
    if body.is_empty() {
        body = first.samples.iter().collect();
    }
    let mut spots: Vec<Sample> = Vec::new();
    let mut pick = |key: &dyn Fn(&Sample) -> f64, most: usize| {
        let mut order = body.clone();
        order.sort_by(|a, b| key(b).total_cmp(&key(a)));
        let Some(top) = order.first().map(|s| key(s)) else { return };
        let mut mine: Vec<&Sample> = Vec::new();
        for s in order {
            if key(s) < 0.5 * top || mine.len() == most {
                break;
            }
            let apart = mine.iter().all(|t| {
                let d = sub(s.x, t.x);
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= 4.0 * rr * rr
            });
            if apart {
                mine.push(s);
            }
        }
        for s in mine {
            if !spots.iter().any(|t| t.x == s.x && t.eq == s.eq) {
                spots.push(*s);
            }
        }
    };
    pick(&|s| s.eq, 5);
    let layered = res["layers"].is_object();
    if layered {
        pick(&|s| s.vm, 2);
    }
    // refine round each spot, halving the element size each level, until its peak holds within
    // 10% at two levels in a row (CONVERGED), or until the elements reach the corner radius a
    // print really has while still rising (SINGULAR)
    let rc = num(j, "corner_radius_mm", 0.4).max(0.05);
    struct Spot {
        c: P,
        coarse: f64,
        value: f64,
        at: P,
        hf: f64,
        r: f64,
        done: bool,
        converged: bool,
        singular: bool,
        /// Its last reading is at a sharp inside corner of the part.
        corner: bool,
        /// Refined once more after it had settled.
        closer: bool,
        last_change: f64,
        vm: f64,
        /// Where `vm` was read: not where `value` was, in a print judged by its layers.
        vm_at: P,
        inner: f64,
        /// The highest reading inside a support's or load's zone within two elements of the peak.
        band: f64,
        /// The critical-distance stress round the peak at each level (see CriticalDistance).
        cd: Track,
        /// The same with the zones of supports and loads counted.
        cd_in: Track,
        lvl: u32,
        track: Track,
        track_vm: Track,
    }
    let tol = tolerance_of(j);
    let crit = CriticalDistance::of(j, rc);
    // the part's sharp inside corners: known by its shape, not by how the readings happened to go
    // (of one solid: another may fill a corner of one it is joined to)
    let corners = whole.as_ref().filter(|w| w.parts.len() == 1).map_or_else(Vec::new, |w| w.parts[0].inside_corners());
    let cornered = |p: P, within: f64| {
        corners.iter().any(|&[a, b]| {
            let d = sub(p, fieldcraft_mesh::tet::geometry::closest_on_segment(p, a, b));
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= within * within
        })
    };
    let mut st: Vec<Spot> = spots
        .iter()
        .map(|s| Spot { c: s.x, coarse: s.eq, value: s.eq, at: s.x, hf: h, r: rr, done: false, converged: false, singular: false, corner: false, closer: false, last_change: 0.0, vm: s.vm, vm_at: s.x, inner: s.inner, band: 0.0, cd: Track::default(), cd_in: Track::default(), lvl: 0, track: Track::from(s.eq), track_vm: Track::from(s.vm) })
        .collect();
    let mut last: Option<Pass> = None;
    // every piece so far, and each spot's last: a spot moves with its peak, and where it was the finer readings
    // stand, not the first mesh's
    let mut pieces: Vec<(P, f64, f64, Pass)> = Vec::new();
    let mut latest: Vec<usize> = Vec::new();
    let mut fine_elements = 0usize;
    let mut failed = String::new();
    // the whole part refined round its spots, where the pieces are held by that
    let mut base: Option<Pass> = None;
    for level in 1..=40 {
        let mut pending = false;
        // every spot is settled: is the highest stress at one of them? A higher reading where the
        // mesh was not refined becomes a spot of its own (ten at most)
        if st.iter().all(|s| s.done) {
            // the figure the part is judged by, once finer where that costs only a piece
            if whole.is_some()
                && let Some(s) = st.iter_mut().filter(|s| s.converged).max_by(|a, b| a.value.total_cmp(&b.value))
                && !s.closer
                && s.hf > rc * FLOOR + 1e-9
                && s.track.estimate().1.max(gap_pct(s.vm, s.inner)) > CLOSE
            {
                s.closer = true;
                s.done = false;
                s.converged = false;
            }
        }
        if st.iter().all(|s| s.done) {
            if let Some(p) = &last {
                let top = st.iter().map(|s| s.value).fold(0.0, f64::max);
                let far = p
                    .samples
                    .iter()
                    .filter(|q| !q.near_bc && st.iter().all(|s| {
                        // (from where it was read round, not from where its peak then was)
                        let d = sub(q.x, s.c);
                        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > s.r * s.r
                    }))
                    .max_by(|a, b| a.eq.total_cmp(&b.eq));
                if let Some(q) = far.filter(|q| q.eq > top && st.len() < 10) {
                    st.push(Spot { c: q.x, coarse: q.eq, value: q.eq, at: q.x, hf: h, r: rr, done: false, converged: false, singular: false, corner: false, closer: false, last_change: 0.0, vm: q.vm, vm_at: q.x, inner: q.inner, band: 0.0, cd: Track::default(), cd_in: Track::default(), lvl: 0, track: Track::from(q.eq), track_vm: Track::from(q.vm) });
                }
            }
        }
        for s in st.iter_mut().filter(|s| !s.done) {
            s.lvl += 1;
            s.hf = (h / (1u64 << (s.lvl + 1).min(20)) as f64).max(rc * FLOOR);
            s.r = (6.0 * s.hf).max((1.0 + AROUND) * crit.r);
            s.c = s.at;
            pending = true;
        }
        if !pending {
            break;
        }
        let fine: Vec<FineSpot> = st.iter().map(|s| FineSpot { c: s.c, r: s.r, h: s.hf }).collect();
        // each spot on a piece of its own, all at once; the whole part where one cannot be made
        let mut cut = whole.is_some();
        let mut uncut: Vec<usize> = Vec::new();
        if let Some(w) = whole.as_mut().filter(|_| held_finer && level == 1)
            && let Ok(mut p) = fea_pass(job, &fine, true, None)
            && let Some((m, u)) = p.solved.take()
        {
            w.fields = crate::piece::Field::each(m, u);
            (w.areas, w.bores) = (std::mem::take(&mut p.areas), std::mem::take(&mut p.bores));
            fine_elements = p.result["elements"].as_u64().unwrap_or(0) as usize;
            base = Some(Pass { result: p.result.clone(), samples: p.samples.clone(), solved: None, areas: HashMap::new(), bores: HashMap::new() });
            last = Some(p);
            latest.resize(st.len(), usize::MAX);
        }
        let by_whole = level == 1 && base.is_some();
        if let Some(w) = whole.as_ref().filter(|_| !by_whole) {
            latest.resize(st.len(), usize::MAX);
            let made: Vec<Option<Result<(Pass, f64), Refusal>>> = st.par_iter().zip(&fine).map(|(s, f)| (!s.done).then(|| w.piece(f))).collect();
            for (i, m) in made.into_iter().enumerate() {
                match m {
                    Some(Ok((p, r))) => {
                        latest[i] = pieces.len();
                        pieces.push((fine[i].c, r, fine[i].h, Pass { solved: None, ..p }));
                    }
                    Some(Err(_)) => {
                        cut = false;
                        uncut.push(i);
                    }
                    None => {}
                }
            }
        }
        if !cut && whole.is_some() {
            // (not for ever: past the memory allowed it is solved by iterations, and what does not end soon is
            // left unresolved, the other spots' pieces standing)
            let mut j = job.clone();
            j.j["iterative_max_s"] = json!(60.0);
            match fea_pass(&j, &fine, true, None) {
                Ok(p) => {
                    fine_elements = p.result["elements"].as_u64().unwrap_or(0) as usize;
                    last = Some(Pass { solved: None, ..p });
                }
                Err(Refusal(e, _)) => {
                    failed = e;
                    cut = true;
                    uncut.iter().for_each(|&i| st[i].done = true);
                }
            }
        }
        if by_whole {
            cut = false;
        } else if cut && !pieces.is_empty() {
            fine_elements = latest.iter().filter_map(|&i| pieces.get(i)).map(|p| p.3.result["elements"].as_u64().unwrap_or(0) as usize).sum();
            last = Some(Pass { result: first.result.clone(), samples: pieced(base.as_ref().unwrap_or(first), &pieces), solved: None, areas: HashMap::new(), bores: HashMap::new() });
        } else if whole.is_none() {
            match fea_pass(job, &fine, true, None) {
                Ok(p) => {
                    fine_elements = p.result["elements"].as_u64().unwrap_or(0) as usize;
                    last = Some(Pass { solved: None, ..p });
                }
                Err(Refusal(e, _)) => {
                    failed = e;
                    break;
                }
            }
        }
        let all = last.as_ref();
        // where a spot was read to its end: another found beside it is read for the rest, or it would go to that
        // spot's peak and its own place would be found again
        let read: Vec<(P, f64, f64, bool)> = st.iter().filter(|s| s.done).map(|s| (s.c, s.r, s.hf, s.converged)).collect();
        for (i, s) in st.iter_mut().enumerate().filter(|(_, s)| !s.done) {
            let Some(pass) = (if cut { pieces.get(latest[i]).map(|p| &p.3) } else { all }) else { continue };
            let (mut fmax, mut fvm, mut fat, mut fvm_at, mut finner, mut fpart) = (-1.0f64, -1.0f64, s.c, s.c, 0.0f64, 0u16);
            // (a thin body held over a whole face has no point clear of its supports: all count then)
            let any_clear = pass.samples.iter().any(|q| !q.near_bc);
            for q in &pass.samples {
                if q.near_bc && any_clear {
                    continue;
                }
                let d = sub(q.x, s.c);
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > s.r * s.r {
                    continue;
                }
                if !s.closer && read.iter().any(|(c, r, hf, settled)| {
                    let d = sub(q.x, *c);
                    (*settled || *hf <= s.hf * (1.0 + 1e-9)) && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r * r
                }) {
                    continue;
                }
                if q.eq > fmax {
                    fmax = q.eq;
                    fat = q.x;
                    fpart = q.part;
                }
                // (the interior reading of the element that holds the peak, and of no other)
                if q.vm > fvm {
                    fvm = q.vm;
                    fvm_at = q.x;
                    finner = q.inner;
                }
            }
            if fmax < 0.0 {
                s.done = true;
                s.converged = true;
                continue;
            }
            s.last_change = (fmax - s.value) / s.value.max(1e-12) * 100.0;
            s.value = fmax;
            s.vm = fvm;
            s.vm_at = fvm_at;
            s.at = fat;
            s.track.values.push(fmax);
            s.track_vm.values.push(fvm);
            s.inner = finner;
            s.band = pass
                .samples
                .iter()
                .filter(|q| q.near_bc && any_clear)
                .filter(|q| {
                    let d = sub(q.x, fat);
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= 4.0 * s.hf * s.hf
                })
                .map(|q| q.eq)
                .fold(0.0, f64::max);
            let floor = s.hf <= rc * FLOOR + 1e-9 || s.lvl >= 6;
            // the stress averaged over the part within the critical distance of the peak; where a bond has another
            // part that near, each part's own, and the higher: the peak goes from one to the other as the mesh changes
            let any_clear_cd = pass.samples.iter().any(|q| !q.near_bc);
            let around = AROUND * crit.r;
            let mean = |p: u16, zones: bool| {
                let near = |q: &Sample| { let d = sub(q.x, fat); d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= (around + 2.0 * crit.r).powi(2) };
                let pts: Vec<(P, f64, f64)> = pass.samples.iter().filter(|q| q.part == p && !(q.near_bc && any_clear_cd && !zones) && near(q)).map(|q| (q.x, q.w, q.eq)).collect();
                crit.highest(&pts, fat, around)
            };
            let parts = first.result["parts"].as_array().map_or(0, Vec::len) as u16;
            let both = |zones: bool| mean(fpart, zones).map(|v| (0..parts).filter(|p| *p != fpart).filter_map(|p| mean(p, zones)).fold(v, f64::max));
            if let Some(v) = both(false) {
                s.cd.values.push(v);
                s.cd_in.values.push(if s.band > 0.0 { both(true).unwrap_or(v) } else { v });
            }
            // settled is not resolved: the reading must also agree with the stress inside its own elements
            let resolved = gap_pct(fvm, finner) <= tol;
            // (at a sharp inside corner readings that agree do so by chance)
            s.corner = cornered(fat, s.hf);
            match (s.track.judge(tol, floor), s.track_vm.judge(tol, floor)) {
                _ if s.corner => {}
                (Trend::Converged, Trend::Converged) if !resolved => {
                    if floor {
                        s.done = true;
                    }
                }
                (Trend::Converged, Trend::Converged) => {
                    s.done = true;
                    s.converged = true;
                }
                (Trend::Singular, _) | (_, Trend::Singular) => s.singular = true,
                (Trend::Going, _) | (_, Trend::Going) if !floor => {}
                _ => s.done = true,
            }
            // a sharp corner has no peak to converge to: it is refined on until the stress over
            // the critical distance round it settles instead (or the finest mesh is reached)
            if (s.singular || s.corner) && !s.done {
                s.done = floor || s.cd.judge(tol, floor) == Trend::Converged;
            }
        }
    }
    if let Some(l) = last.as_mut().filter(|_| !pieces.is_empty()) {
        parts_of(l, job);
    }
    let Some(last) = last.filter(|_| !st.is_empty() && fine_elements > 0) else {
        res["stress_check"] = json!({"status": "NOT_CHECKED", "why": if failed.is_empty() { "no spot to check".to_string() } else { format!("the finer mesh failed: {failed}") }});
        return;
    };
    // A SPOT ON THE WAY UP TO ANOTHER'S PEAK is that peak's: each mesh reads it nearer the peak and so higher, and
    // it looks like a corner that rises for ever. Where the other settled with this place in what it read, and
    // this one is no higher on a mesh as fine, there is nothing here that the other's figure does not cover.
    let covered: Vec<bool> = st
        .iter()
        .map(|s| {
            !s.converged
                && st.iter().any(|t| {
                    let d = sub(s.at, t.c);
                    t.converged && s.hf <= t.hf * (1.0 + 1e-9) && s.value <= t.value && s.band <= t.value && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= t.r * t.r
                })
        })
        .collect();
    for (s, _) in st.iter_mut().zip(&covered).filter(|(_, c)| **c) {
        s.converged = true;
    }
    let mut out = Vec::new();
    let mut verdicts: Vec<SpotVerdict> = Vec::new();
    let mut all_ok = true;
    let mut any_singular = false;
    let mut at_band_edge = false;
    let mut peak_error = 0.0f64;
    let (mut peak, mut pat) = (-1.0f64, [0.0; 3]);
    // the highest spot that keeps rising, and where
    let mut worst: Option<(f64, P)> = None;
    let top = st.iter().map(|s| s.value).fold(0.0, f64::max);
    for (s, covered) in st.iter().zip(&covered) {
        let ok = s.converged;
        let (extrapolated, error) = s.track.estimate();
        let error = error.max(gap_pct(s.vm, s.inner));
        if s.value >= 0.9 * top {
            all_ok = all_ok && ok;
            // (one that rose at first and then settled has a peak: it is not singular)
            if !ok && (s.corner || s.singular && s.track.climbs(tol)) {
                any_singular = true;
                if worst.is_none_or(|w| s.value > w.0) {
                    worst = Some((s.value, s.at));
                }
            }
        }
        if s.value > peak {
            peak = s.value;
            pat = s.at;
            peak_error = error;
            at_band_edge = clearly_over(s.band, s.value);
        }
        out.push(json!({"at_mm": v3(s.at, 2), "coarse_mpa": round_to(s.coarse, 3), "fine_mpa": round_to(s.value, 3),
                        "fine_size_mm": round_to(s.hf, 3), "last_change_pct": round_to(s.last_change, 1), "converged": ok,
                        "state": if ok { "converged" } else if s.corner || s.singular && s.track.climbs(tol) { "singular" } else { "unresolved" },
                        "at_band_edge": clearly_over(s.band, s.value),
                        "error_pct": round_to(error, 1), "extrapolated_mpa": round_to(extrapolated, 3),
                        "interior_mpa": round_to(s.inner, 3), "interior_gap_pct": round_to(gap_pct(s.vm, s.inner), 1),
                        "critical_distance": crit.json(&s.cd, tol),
                        "readings_mpa": s.track.values.iter().map(|v| round_to(*v, 3)).collect::<Vec<_>>()}));
        if !covered {
            verdicts.push(SpotVerdict { peak: s.value, converged: ok && !clearly_over(s.band, s.value), peak_error: error, band_edge: clearly_over(s.band, s.value), singular: (s.corner || s.singular) && !ok, cd: &s.cd, cd_in: Some(&s.cd_in) });
        }
    }
    // elsewhere the fine mesh is the coarse one again; its peak there counts too
    let mut elsewhere = false;
    let checked = peak;
    // (what a spot read round itself is checked, though a coarser mesh made for another spot reads higher there)
    let read = |x: P| st.iter().any(|s| { let d = sub(x, s.c); d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= s.r * s.r });
    for q in last.samples.iter().filter(|q| !q.near_bc) {
        if q.eq > peak && clearly_over(q.eq, checked) && !read(q.x) {
            peak = q.eq;
            pat = q.x;
            elsewhere = true;
            at_band_edge = false;
        }
    }
    // (a peak that lies where the mesh was not refined is not a checked one)
    all_ok = all_ok && !elsewhere;
    let at_peak = last.samples.iter().filter(|q| !q.near_bc).min_by(|a, b| {
        let da = sub(a.x, pat);
        let db = sub(b.x, pat);
        // (two parts' faces can have a point in common: the one that is judged highest)
        (da[0] * da[0] + da[1] * da[1] + da[2] * da[2]).total_cmp(&(db[0] * db[0] + db[1] * db[1] + db[2] * db[2])).then(b.eq.total_cmp(&a.eq))
    });
    let yield_ = j.get("material").map(|m| num(m, "yield_mpa", 0.0)).unwrap_or(0.0);
    if !layered {
        res["max_von_mises_mpa"] = json!(round_to(peak, 3));
        res["max_von_mises_at_mm"] = v3(pat, 2);
    } else {
        // (a figure and its place are one reading's)
        let all = st.iter().map(|s| (s.vm, s.vm_at)).chain(last.samples.iter().filter(|q| !q.near_bc).map(|q| (q.vm, q.x)));
        if let Some((vm, at)) = all.max_by(|a, b| a.0.total_cmp(&b.0)) {
            res["max_von_mises_mpa"] = json!(round_to(vm, 3));
            res["max_von_mises_at_mm"] = v3(at, 2);
        }
        res["layers"]["max_equivalent_mpa"] = json!(round_to(peak, 3));
        res["layers"]["at_mm"] = v3(pat, 2);
        if let Some(q) = at_peak {
            res["layers"]["normal_mpa"] = json!(round_to(q.sn, 3));
            res["layers"]["shear_mpa"] = json!(round_to(q.tau, 3));
            res["layers"]["von_mises_there_mpa"] = json!(round_to(q.vm, 3));
            res["layers"]["governs"] = json!(q.eq > q.vm * (1.0 + 1e-9));
            // (which part's layers: the finest mesh's own answer has each part's)
            if let Some(p) = last.result["parts"].get(q.part as usize) {
                res["layers"]["part"] = p["part"].clone();
                for k in ["across_layers_factor", "print_dir"] {
                    res["layers"][k] = p["layers"][k].clone();
                }
                res["layers"]["governs"] = json!(p["layers"].is_object() && q.eq * last.result["parts"][q.part as usize]["yield_mpa"].as_f64().unwrap_or(1.0) > q.vm * if yield_ > 0.0 { yield_ } else { 1.0 } * (1.0 + 1e-9));
            }
        }
    }
    if last.result.get("parts").is_some() {
        // (each part's highest, and what goes through the joints, on the finest mesh; the body's highest
        // is the one nearest its own part's yield, as it reads there)
        for key in ["parts", "joins", "screws", "infill"] {
            if let Some(v) = last.result.get(key) {
                res[key] = v.clone();
            }
        }
        if let (Some(q), false) = (at_peak, layered) {
            res["max_von_mises_mpa"] = json!(round_to(q.vm, 3));
        }
    }
    res["safety_factor"] = if yield_ > 0.0 && peak > 0.0 { json!(round_to(yield_ / peak, 3)) } else { Value::Null };
    // CONVERGED: every governing spot settled within the tolerance. SINGULAR: one keeps rising as
    // the mesh is halved. UNSETTLED: neither - still moving at the finest mesh tried, or the peak
    // lies where the mesh was not refined
    let status = if all_ok { "CONVERGED" } else if any_singular { "SINGULAR" } else { "UNSETTLED" };
    let mut chk = json!({"status": status, "tolerance_pct": tol, "peak_error_pct": if elsewhere { Value::Null } else { json!(round_to(peak_error, 1)) }, "corner_radius_mm": rc, "elements": fine_elements, "spots": out, "ms": ms(tc)});
    if !failed.is_empty() {
        chk["why"] = json!(format!("a finer mesh failed: {failed}"));
    }
    chk["peak_at_band_edge"] = json!(at_band_edge);
    chk["critical_distance_mm"] = json!(crit.r);
    chk["critical_distance_assumed"] = json!(crit.assumed);
    let judged = judge(&verdicts, tol, elsewhere, &crit);
    if let Some(v) = judged["mpa"].as_f64() {
        res["safety_factor_judged"] = if yield_ > 0.0 && v > 0.0 { json!(round_to(yield_ / v, 3)) } else { Value::Null };
    }
    chk["judged"] = judged;
    if at_band_edge {
        chk["band_edge_note"] = json!("the peak lies at the edge of the zone left out round a support or a load, and the stress is higher inside that zone: a support that holds a face rigidly is stiffer than anything that holds a real part, and the stress at its edge depends on that idealisation, not on the mesh. Hold the part as it is held: a bolt support where it is bolted (it clamps round the hole), a pin support where it turns on a pin (the pin presses the loaded side of the bore only)");
    }
    if !all_ok && !any_singular {
        chk["note"] = json!(format!("the peak stress did not settle within {tol}% at the finest mesh tried ({:.2} mm): the figure is the last reading, and its error is not known to be within the tolerance", st.iter().map(|s| s.hf).fold(h, f64::min)));
    }
    if let Some((_, w)) = worst {
        let g = |v: f64| format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string();
        let worst = format!("[{}, {}, {}]", g(w[0]), g(w[1]), g(w[2]));
        chk["note"] = json!(format!("the stress near {worst} keeps rising as the mesh gets finer: a sharp inside corner or edge. The figure is for the corner a print really has (radius about {} mm, corner_radius_mm); a fillet there lowers it - model one and run it again.", &format!("{rc:.6}")[..4]));
    }
    res["stress_check"] = chk;
    res["timings_ms"]["stress_check"] = json!(ms(tc));
}

// ------------------------------------------------------------------ the op

pub fn run_fea(asked: &Job) -> Result<Value, Refusal> {
    let mut res = run_fea_inner(asked)?;
    // the part's safety is the lowest of its body's, each bolt's and pin's, the infill core's and
    // buckling's; safety_governed_by says which
    let mut by = "body".to_string();
    let mut sf = res["safety_factor"].as_f64().unwrap_or(1e300);
    if let Some(sups) = res["supports"].as_object() {
        for (name, s) in sups {
            if let Some(v) = s.get("safety").and_then(Value::as_f64) {
                if v < sf {
                    sf = v;
                    by = format!("{} at {name}", s["decides"].as_str().unwrap_or(""));
                }
            }
        }
    }
    if let Some(v) = res["infill"].get("core_safety").and_then(Value::as_f64) {
        if v < sf {
            sf = v;
            by = "infill core".into();
        }
    }
    if let Some(v) = res["buckling"].get("safety").and_then(Value::as_f64) {
        if v < sf {
            sf = v;
            by = "buckling".into();
        }
    }
    if sf < 1e299 {
        res["safety_factor"] = json!(round_to(sf, 3));
        res["safety_governed_by"] = json!(by);
    }
    Ok(res)
}

/// Whether the job's solids may be meshed apart and bonded: it says nothing of how they are joined, and asks for
/// nothing that is not solved so.
fn can_bond(job: &Job) -> bool {
    !crate::glue::apart(&job.j) && num(&job.j, "temperature_change_c", 0.0) == 0.0 && job.j.get("export_inp").is_none_or(Value::is_null) && !fc_solver(&job.j)
}

fn run_fea_inner(asked: &Job) -> Result<Value, Refusal> {
    let mut job = asked.clone();
    if crate::glue::apart(&job.j) {
        let names = part_names(&job)?;
        crate::glue::parse(&job.j, &names)?;
        let screws = crate::screws::parse(&job.j, &names)?;
        crate::screws::before_mesh(&screws, &names, &job.surfaces)?;
        for m in job.j.get("materials").and_then(Value::as_array).into_iter().flatten() {
            let part = m.get("part").and_then(Value::as_str).unwrap_or("");
            if !names.iter().any(|n| n == part) {
                return Err(format!("materials: there is no part '{part}' (there are {names:?})").into());
            }
            if let Some(k) = ["interlayer_e_mpa", "interlayer_g_mpa", "interlayer_tensile_mpa", "interlayer_shear_mpa"].iter().find(|k| m.get(**k).is_some_and(|v| !v.is_null())) {
                return Err(format!("part '{part}': {k} is not read by this op: here a print is as stiff across its layers as along them, and its strength across them is across_layers_factor (their strength over yield_mpa), with print_dir").into());
            }
        }
        // (the stresses are set against one yield: the body's, or the first part's where the body has none)
        let yields = names.iter().map(|n| Ok(own_material(&job.j, n)?.y)).collect::<Result<Vec<f64>, String>>()?;
        if yields.iter().any(|y| *y > 0.0) {
            if let Some(p) = yields.iter().position(|y| !(*y > 0.0)) {
                return Err(format!("part '{}' has no yield_mpa and others have: give every part its own, or none", names[p]).into());
            }
            if num(job.j.get("material").unwrap_or(&Value::Null), "yield_mpa", 0.0) <= 0.0 {
                job.j["material"]["yield_mpa"] = json!(yields[0]);
            }
        }
    }
    let mut first = {
        let pre = match mesh_resolved(&mut job) {
            Ok(m) => m,
            // solids that touch are bonded where nothing else is said of them: where their faces cannot be meshed as
            // one, each keeps its own mesh and a bond holds them as `joins` do
            Err(Refusal(why, Some(told))) if told.get("unbonded").is_some() && can_bond(asked) => {
                let mut job = asked.clone();
                let names = part_names(&job)?;
                let refs: Vec<&FeaSurface> = job.surfaces.iter().collect();
                let (hmin, locals) = sizes_for(&job, &[])?;
                let Ok((m, ..)) = mesh::mesh_bonded(&refs, &names, job.size_mm, hmin, &locals, &job.how, true) else { return Err(Refusal(why, Some(told))) };
                job.j["joins"] = crate::glue::all_bonded(&m, &names, reach_of(&job));
                drop(m);
                let mut res = run_fea_inner(&job)?;
                res["bonded"] = json!({"solids": names.len(), "face_pairs": res["joins"].as_array().map_or(0, Vec::len), "refused": told["unbonded"],
                    "note": "the touching faces could not be meshed on one triangulation: each solid keeps its own mesh, bonded to the others wherever they touch"});
                return Ok(res);
            }
            Err(e) => return Err(e),
        };
        fea_pass(&job, &[], false, Some(pre))?
    };
    let mut res = first.result.clone();
    if job.size_mm != asked.size_mm {
        res["mesh_size_asked_mm"] = json!(asked.size_mm);
    }
    // BOTH CHECKS AT ONCE: each is a whole pass; they read the first pass and nothing of each
    // other's, and write disjoint keys. The stress pass's budget keeps back the most the mesh
    // check's factor may take; when that leaves it under half the budget they run in turn.
    let (mut mesh_res, mut stress_res) = (res.clone(), res.clone());
    let mut stress_job = job.clone();
    let mesh_reserve_mb = num(&job.j, "verify_mesh_max_mb", 1000.0) * 1.25 + 40.0;
    let together = flag(&job.j, "verify_mesh", true) && flag(&job.j, "verify_stress", true) && job.budget_mb - mesh_reserve_mb >= job.budget_mb / 2.0;
    if together {
        stress_job.budget_mb = job.budget_mb - mesh_reserve_mb;
        std::thread::scope(|s| {
            let h = s.spawn(|| mesh_check(&job, &mut mesh_res));
            stress_check(&stress_job, &mut first, &mut stress_res);
            let _ = h.join();
        });
    } else {
        mesh_check(&job, &mut mesh_res);
        stress_check(&job, &mut first, &mut stress_res);
    }
    for key in ["mesh_check", "max_displacement_mm", "max_displacement_at_mm", "probes", "bolts", "load_displacement_mm", "frequencies_hz"] {
        if mesh_res.get(key).is_some() {
            res[key] = mesh_res[key].clone();
        }
    }
    for key in ["stress_check", "max_von_mises_mpa", "max_von_mises_at_mm", "layers", "safety_factor", "safety_factor_judged", "parts", "joins", "screws", "infill"] {
        if stress_res.get(key).is_some() {
            res[key] = stress_res[key].clone();
        }
    }
    for from in [&mesh_res, &stress_res] {
        if let Some(t) = from["timings_ms"].as_object() {
            for (k, v) in t {
                res["timings_ms"][k] = v.clone();
            }
        }
    }
    Ok(res)
}

/// A static problem as a CalculiX input deck: 10-node tetrahedra (C3D10, whose node order this
/// mesh shares; an element wound the other way is turned), the held freedoms, the nodal loads.
#[allow(clippy::too_many_arguments)]
pub fn export_inp(path: &std::path::Path, x: &[P], tets: &[[u32; 10]], fixed: &[bool], b: &[f64], e: f64, nu: f64, rho: f64, modes: usize) -> std::io::Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "*NODE, NSET=NALL")?;
    for (k, p) in x.iter().enumerate() {
        writeln!(w, "{}, {:.12e}, {:.12e}, {:.12e}", k + 1, p[0], p[1], p[2])?;
    }
    writeln!(w, "*ELEMENT, TYPE=C3D10, ELSET=EALL")?;
    for (t, tet) in tets.iter().enumerate() {
        let p = |q: usize| x[tet[q] as usize];
        let (a, bb, c) = (sub(p(1), p(0)), sub(p(2), p(0)), sub(p(3), p(0)));
        let vol = (a[1] * bb[2] - a[2] * bb[1]) * c[0] + (a[2] * bb[0] - a[0] * bb[2]) * c[1] + (a[0] * bb[1] - a[1] * bb[0]) * c[2];
        let order: [usize; 10] = if vol > 0.0 { [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] } else { [0, 2, 1, 3, 6, 5, 4, 7, 9, 8] };
        let ids: Vec<String> = order.iter().map(|&q| (tet[q] + 1).to_string()).collect();
        writeln!(w, "{}, {}", t + 1, ids.join(", "))?;
    }
    writeln!(w, "*BOUNDARY")?;
    for (d, _) in fixed.iter().enumerate().filter(|(_, f)| **f) {
        writeln!(w, "{}, {}, {}", d / 3 + 1, d % 3 + 1, d % 3 + 1)?;
    }
    writeln!(w, "*MATERIAL, NAME=M
*ELASTIC
{e:.9e}, {nu}")?;
    if rho > 0.0 {
        writeln!(w, "*DENSITY
{rho:.9e}")?;
    }
    writeln!(w, "*SOLID SECTION, ELSET=EALL, MATERIAL=M")?;
    // the natural frequencies first, as held (before any output is asked for: only the
    // frequencies are then written)
    if modes > 0 && rho > 0.0 {
        writeln!(w, "*STEP\n*FREQUENCY\n{modes}\n*END STEP")?;
    }
    writeln!(w, "*STEP\n*STATIC\n*CLOAD")?;
    for (d, v) in b.iter().enumerate().filter(|(d, v)| !fixed[*d] && **v != 0.0) {
        writeln!(w, "{}, {}, {:.12e}", d / 3 + 1, d % 3 + 1, v)?;
    }
    writeln!(w, "*NODE PRINT, NSET=NALL
U
*EL PRINT, ELSET=EALL
S
*NODE FILE
U
*EL FILE
S
*END STEP")?;
    w.flush()
}

/// Below this shape quality an element's stress is not read (see `tet_quality`).
pub const DEGENERATE: f64 = 0.01;

/// A tetrahedron's shape quality: its volume over that of the regular tetrahedron on its longest
/// edge. 1: regular; near 0: a sliver or a needle.
pub fn tet_quality(c: [P; 4]) -> f64 {
    let (a, b, d) = (sub(c[1], c[0]), sub(c[2], c[0]), sub(c[3], c[0]));
    let vol = ((a[1] * b[2] - a[2] * b[1]) * d[0] + (a[2] * b[0] - a[0] * b[2]) * d[1] + (a[0] * b[1] - a[1] * b[0]) * d[2]).abs() / 6.0;
    let mut long = 0.0f64;
    for i in 0..4 {
        for j in i + 1..4 {
            long = long.max(norm(sub(c[i], c[j])));
        }
    }
    if long > 0.0 { vol / (long * long * long / (6.0 * std::f64::consts::SQRT_2)) } else { 0.0 }
}

// ------------------------------------------------------------------ convergence of a peak

/// How far below the corner radius the mesh round a hot spot may be refined while its peak is
/// still settling (a quarter: 0.1 mm at the default 0.4).
pub const FLOOR: f64 = 0.25;

/// The tolerance a peak must settle within to be called converged: `converge_pct`, 5 by default.
pub fn tolerance_of(j: &Value) -> f64 {
    num(j, "converge_pct", 5.0).clamp(0.5, 25.0)
}

/// What a spot's peak is doing as the mesh round it is halved.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Trend {
    /// Not yet known: refine again.
    Going,
    /// Settled within the tolerance, by its last change and by its estimated error.
    Converged,
    /// Rising by as much at each halving: a sharp corner or edge, with no limit to find.
    Singular,
    /// The finest mesh allowed was reached and it is neither.
    Unresolved,
}

/// A spot's readings, coarsest mesh first.
#[derive(Clone, Default, Debug)]
pub struct Track {
    pub values: Vec<f64>,
}

impl Track {
    pub fn from(v: f64) -> Track {
        Track { values: vec![v] }
    }

    /// The limit the readings head for and the last reading's error against it (%), by
    /// Richardson's extrapolation of the last three where their steps shrink the same way;
    /// otherwise the last reading and the size of its last change.
    pub fn estimate(&self) -> (f64, f64) {
        let v = &self.values;
        let n = v.len();
        if n < 2 {
            return (v.first().copied().unwrap_or(0.0), 100.0);
        }
        let last = v[n - 1];
        let change = (last - v[n - 2]).abs() / last.abs().max(1e-12) * 100.0;
        if n >= 3 {
            let (d1, d2) = (v[n - 2] - v[n - 3], last - v[n - 2]);
            if d1 * d2 > 0.0 && d2.abs() < 0.9 * d1.abs() {
                let rho = d2 / d1;
                let rest = d2 * rho / (1.0 - rho);
                return (last + rest, rest.abs() / last.abs().max(1e-12) * 100.0);
            }
        }
        (last, change)
    }

    /// The readings never fell by more than `tol` %. A peak that climbs without a limit is a sharp
    /// corner's; one that went up and down is not known to be anything, and is reported as unresolved
    /// (the verdict takes both alike: see [`judge`]).
    pub fn climbs(&self, tol: f64) -> bool {
        self.values.windows(2).all(|w| (w[1] - w[0]) / w[1].abs().max(1e-12) * 100.0 >= -tol)
    }

    /// Converged: two halvings at least, the last change and the estimated error both within
    /// `tol` %. Singular: rising, by more than `tol` %, and by no less than 0.6 of the halving
    /// before (a smooth peak's changes shrink by half or more each time). `floor`: the mesh may
    /// not be refined further.
    pub fn judge(&self, tol: f64, floor: bool) -> Trend {
        let v = &self.values;
        let n = v.len();
        if n < 3 {
            return if floor { Trend::Unresolved } else { Trend::Going };
        }
        let pct = |a: f64, b: f64| (b - a) / b.abs().max(1e-12) * 100.0;
        let (c1, c2) = (pct(v[n - 3], v[n - 2]), pct(v[n - 2], v[n - 1]));
        let (_, error) = self.estimate();
        if c2.abs() <= tol && error <= tol {
            return Trend::Converged;
        }
        if c2 > tol && c1 > 0.0 && c2 >= 0.6 * c1 {
            return Trend::Singular;
        }
        if floor { if c2 > tol { Trend::Singular } else { Trend::Unresolved } } else { Trend::Going }
    }
}

#[cfg(test)]
mod trend_tests {
    use super::*;

    fn track(v: &[f64]) -> Track {
        Track { values: v.to_vec() }
    }

    #[test]
    fn a_smooth_peak_converges_and_its_error_is_estimated() {
        // 100 (1 - 0.5^k 0.2): heads for 100, the steps halving
        let t = track(&[80.0, 90.0, 95.0, 97.5]);
        let (limit, error) = t.estimate();
        assert!((limit - 100.0).abs() < 1e-9, "{limit}");
        assert!((error - 2.5 / 97.5 * 100.0).abs() < 1e-9);
        assert_eq!(t.judge(5.0, false), Trend::Converged);
        // within 5% by its last change, but not after one halving only
        assert_eq!(track(&[95.0, 97.5]).judge(5.0, false), Trend::Going);
        // and not when the last change is within the tolerance but the error left is not
        assert_eq!(track(&[80.0, 86.0, 90.5]).judge(5.0, false), Trend::Going);
    }

    #[test]
    fn a_corner_that_keeps_rising_is_singular() {
        // 2^(0.3 k): 23% at every halving
        let t = track(&[100.0, 123.1, 151.6]);
        assert_eq!(t.judge(5.0, false), Trend::Singular);
        let (limit, error) = t.estimate();
        assert_eq!(limit, 151.6);
        assert!(error > 15.0);
    }

    #[test]
    fn a_peak_that_falls_is_not_singular() {
        assert_eq!(track(&[45.7, 22.0, 18.4]).judge(5.0, false), Trend::Going);
        assert_eq!(track(&[45.7, 22.0, 18.4]).judge(5.0, true), Trend::Unresolved);
        assert_eq!(track(&[45.7, 19.0, 18.4, 18.3]).judge(5.0, false), Trend::Converged);
    }

    #[test]
    fn readings_that_went_up_and_down_are_not_called_a_climb() {
        assert!(track(&[100.0, 123.1, 151.6]).climbs(5.0));
        assert!(track(&[100.0, 98.0, 120.0]).climbs(5.0));
        // a thigh's sharp corner, its last step up by 5.1%
        assert!(!track(&[653.0, 685.1, 690.0, 595.2, 627.5]).climbs(5.0));
        assert!(!track(&[574.0, 587.7, 633.5, 477.9]).climbs(5.0));
    }
}

/// How far a peak reading stands above the stress inside its own elements, % of the reading: the
/// stress's variation across one element at the peak. Small where the mesh resolves the peak.
pub fn gap_pct(reading: f64, inner: f64) -> f64 {
    if reading > 0.0 { ((reading - inner) / reading * 100.0).max(0.0) } else { 0.0 }
}

/// The stress at an element's four interior integration points, from its readings at the centre
/// and at Keast's four points towards the corners (the stress of a straight 10-node tetrahedron
/// is linear in it): the highest von Mises of the four.
pub fn inner_vm(first: &[[[f64; 3]; 3]]) -> f64 {
    if first.len() < 5 {
        return 0.0;
    }
    // along centre -> corner: Keast's point at (11/14 - 1/4) / (3/4), the integration point at (0.5854 - 1/4) / (3/4)
    let t = (0.585_410_196_624_968_5 - 0.25) / (11.0 / 14.0 - 0.25);
    let mut most = 0.0f64;
    for i in 1..5 {
        let mut s = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] = first[0][a][b] + t * (first[i][a][b] - first[0][a][b]);
            }
        }
        let (d1, d2, d3) = (s[0][0] - s[1][1], s[1][1] - s[2][2], s[2][2] - s[0][0]);
        most = most.max((0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (s[0][1] * s[0][1] + s[0][2] * s[0][2] + s[1][2] * s[1][2])).sqrt());
    }
    most
}

// ------------------------------------------------------------------ the stress a part is judged by

/// THE THEORY OF CRITICAL DISTANCES (volume method; D. Taylor, *The Theory of Critical
/// Distances*, Elsevier 2007): at a sharp corner the elastic stress has no finite peak, but the
/// stress averaged over a small volume of the material round it does, and that average is what
/// a notched part's strength and fatigue follow. Here: the equivalent stress averaged over the
/// body within `critical_distance_mm` of the peak (integration-weighted), read at every level of
/// refinement and judged like a peak (CONVERGED within the tolerance, or not).
///
/// The radius is a material property, the job's `critical_distance_mm` (on the material, or
/// the job). Without it the corner radius is used (`corner_radius_mm`, 0.4 by default: about a
/// nozzle's width, the sharpest inside corner a print really has), and the result says the
/// figure rests on an assumed radius.
pub struct CriticalDistance {
    pub r: f64,
    pub assumed: bool,
}

impl CriticalDistance {
    pub fn of(j: &Value, rc: f64) -> CriticalDistance {
        let given = j.get("material").map(|m| num(m, "critical_distance_mm", 0.0)).filter(|v| *v > 0.0).or_else(|| Some(num(j, "critical_distance_mm", 0.0)).filter(|v| *v > 0.0));
        match given {
            Some(r) => CriticalDistance { r, assumed: false },
            None => CriticalDistance { r: rc, assumed: true },
        }
    }

    /// The weighted average of `value` over the points within `r` of `at`; None with no weight.
    pub fn average(&self, pts: impl Iterator<Item = (P, f64, f64)>, at: P) -> Option<f64> {
        let (mut sw, mut sv) = (0.0f64, 0.0f64);
        for (x, w, v) in pts {
            let d = sub(x, at);
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= self.r * self.r && w != 0.0 {
                sw += w;
                sv += w * v;
            }
        }
        (sw > 1e-12).then(|| sv / sw)
    }

    /// The highest such average round any of the high readings within `reach` of `at`. A sharp edge's
    /// highest reading is at another of its points on every mesh, and the average round that one point goes
    /// up and down with it; the highest along the edge is the edge's own.
    pub fn highest(&self, pts: &[(P, f64, f64)], at: P, reach: f64) -> Option<f64> {
        const MOST: usize = 150;
        let d2 = |a: P, b: P| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
        let mut high: Vec<&(P, f64, f64)> = pts.iter().filter(|p| d2(p.0, at) <= reach * reach).collect();
        high.sort_by(|a, b| b.2.total_cmp(&a.2));
        let top = high.first()?.2;
        let (cell, apart) = (self.r, 0.25 * self.r);
        let key = |p: P, c: f64| p.map(|v| (v / c).floor() as i64);
        let mut cells: HashMap<[i64; 3], Vec<(P, f64, f64)>> = HashMap::new();
        for p in pts.iter().filter(|p| d2(p.0, at) <= (reach + 2.0 * self.r).powi(2)) {
            cells.entry(key(p.0, cell)).or_default().push(*p);
        }
        let mut round: Vec<P> = Vec::new();
        for p in high.iter().take_while(|p| p.2 >= 0.4 * top) {
            if round.iter().all(|q| d2(*q, p.0) >= apart * apart) {
                round.push(p.0);
                if round.len() == MOST {
                    break;
                }
            }
        }
        round
            .par_iter()
            .filter_map(|&c| {
                let k = key(c, cell);
                let near = (-1..=1).flat_map(|i| (-1..=1).flat_map(move |j| (-1..=1).map(move |l| [k[0] + i, k[1] + j, k[2] + l])));
                self.average(near.filter_map(|k| cells.get(&k)).flatten().copied(), c)
            })
            .reduce_with(f64::max)
    }

    pub fn json(&self, t: &Track, tol: f64) -> Value {
        if t.values.is_empty() {
            return Value::Null;
        }
        let (_, err) = t.estimate();
        let state = match t.judge(tol, false) {
            Trend::Converged => "converged",
            _ => "unresolved",
        };
        json!({"mpa": round_to(*t.values.last().unwrap_or(&0.0), 3), "state": state, "error_pct": round_to(err, 1),
               "radius_mm": self.r, "readings_mpa": t.values.iter().map(|v| round_to(*v, 3)).collect::<Vec<_>>()})
    }
}

/// What one refined spot offers the verdict.
pub struct SpotVerdict<'a> {
    pub peak: f64,
    /// Its peak converged (and is not the edge of a support's zone).
    pub converged: bool,
    pub peak_error: f64,
    pub band_edge: bool,
    /// Its peak keeps rising as the mesh is refined (a sharp corner): the reading itself is no
    /// stress the part has, and the critical-distance stress round it is what could govern.
    pub singular: bool,
    pub cd: &'a Track,
    /// The critical-distance stress with what is read inside the supports' and loads' zones counted too.
    pub cd_in: Option<&'a Track>,
}

/// The most a sharp corner's critical-distance stress can be, by its readings so far: never under either
/// of the last two, and, where the last did not fall, with its estimated error on top. None with fewer
/// than two readings (no error to go by).
fn cd_bound(cd: &Track) -> Option<f64> {
    let v = &cd.values;
    if v.len() < 2 {
        return None;
    }
    let (before, last) = (v[v.len() - 2], v[v.len() - 1]);
    Some(if last < before { before } else { last * (1.0 + cd.estimate().1 / 100.0) })
}

/// Whether stress `a` is over `b` by more than ROUNDING. In a part loaded evenly many places have
/// the same stress and the highest of them is chance: compared to the last digit, a bar at 80.0 MPa
/// throughout went unjudged because the 80.0 beside a support came out on top of the others (by
/// parts in 1e12). No wider than rounding: beside a support's zone a stress that truly rises into it
/// is only parts in a thousand higher two fine elements on, and less the finer they are.
pub fn clearly_over(a: f64, b: f64) -> bool {
    a > b * (1.0 + 1e-6)
}

/// THE STRESS TO JUDGE THE PART BY, and how it was found: the highest of the spots' converged
/// figures - a converged peak where there is one, the converged critical-distance stress at a
/// sharp corner. None ("by": "none", with why) where a spot that could govern has neither, where
/// the governing figure is the edge of a support's zone, or where a higher stress was left
/// where the mesh was not refined.
pub fn judge(spots: &[SpotVerdict], tol: f64, elsewhere: bool, crit: &CriticalDistance) -> Value {
    if elsewhere {
        return json!({"by": "none", "why": "a higher stress lies where the mesh was not refined"});
    }
    let mut best: Option<(f64, f64, &str)> = None;
    let mut blocked: Option<(f64, &str)> = None;
    for s in spots {
        let mine = if s.converged {
            Some((s.peak, s.peak_error, "peak"))
        } else if !s.band_edge && s.cd.judge(tol, false) == Trend::Converged {
            let v = *s.cd.values.last().unwrap_or(&0.0);
            Some((v, s.cd.estimate().1, "critical_distance"))
        } else {
            None
        };
        match mine {
            Some(m) if best.map_or(true, |b| m.0 > b.0) => best = Some(m),
            Some(_) => {}
            None => {
                let why = if s.band_edge { "the governing stress is the edge of a support's zone: it depends on how the part is held there" } else { "a hot spot's stress settled neither as a peak nor over the critical distance" };
                // what it could govern with: its reading - or, at a sharp corner, whose reading is
                // no stress the part has, the most its critical-distance stress can be (so the
                // verdict does not hang on how far a corner's reading happened to climb)
                // (at a zone's edge that stress is taken with the zone counted, where the higher readings are)
                let over = if s.band_edge { s.cd_in.and_then(cd_bound) } else { cd_bound(s.cd) };
                let could = match (s.singular, over) {
                    (true, Some(b)) if s.band_edge => b,
                    (true, Some(b)) => b.min(s.peak),
                    _ => s.peak,
                };
                if blocked.map_or(true, |b| could > b.0) {
                    blocked = Some((could, why));
                }
            }
        }
    }
    // a spot with no figure could govern if its raw reading is above the best figure found
    if let Some((p, why)) = blocked {
        if best.map_or(true, |b| clearly_over(p, b.0)) {
            return json!({"by": "none", "why": why});
        }
    }
    match best {
        Some((v, e, by)) => {
            let mut o = json!({"by": by, "mpa": round_to(v, 3), "error_pct": round_to(e, 1)});
            if by == "critical_distance" {
                o["radius_mm"] = json!(crit.r);
                o["radius_assumed"] = json!(crit.assumed);
            }
            o
        }
        None => json!({"by": "none", "why": "no spot was checked"}),
    }
}

#[cfg(test)]
mod piece_tests {
    use super::*;
    use fieldcraft_mesh::tet::geometry::AnalyticSurface;

    /// The bar of 100 x 10 x 10, and as many more on top of it as asked for; each slides on the planes x = 0
    /// and y = 0, and the first on z = 0.
    fn stack(more: usize, extra: Value) -> Job {
        let surfaces: Vec<FeaSurface> = (0..=more)
            .map(|i| {
                let mut s = crate::surface::fixture::bar();
                let up = 10.0 * i as f64;
                s.positions.iter_mut().for_each(|p| p[2] += up);
                s.bounds.0[2] += up;
                s.bounds.1[2] += up;
                for a in s.analytic.iter_mut().flatten() {
                    if let AnalyticSurface::Plane { point, .. } = a {
                        point[2] += up;
                    }
                }
                s
            })
            .collect();
        let face = |f: usize| (0..=more).map(|i| json!([i, f])).collect::<Vec<_>>();
        let mut j = json!({"material": {"e_mpa": 70000.0, "nu": 0.33, "yield_mpa": 200.0, "expansion_per_c": 2e-5}, "buckling": false,
            "supports": [{"name": "x", "faces": face(0), "fix": [true, false, false]}, {"name": "y", "faces": face(2), "fix": [false, true, false]}, {"name": "z", "faces": [[0, 4]], "fix": [false, false, true]}],
            "loads": [{"name": "pull", "faces": face(1), "pressure_mpa": -30.0}]});
        for (k, v) in extra.as_object().into_iter().flatten() {
            j[k] = v.clone();
        }
        Job { j, size_mm: 5.0, budget_mb: 4000.0, threads: 2, surfaces: Arc::new(surfaces), how: Meshing::default(), finer: Vec::new(), meshes: None }
    }

    /// The lowest and highest von Mises stress in the piece round the middle of the first bar's top.
    fn read(job: &Job) -> (f64, f64) {
        let mut first = fea_pass(job, &[], false, None).unwrap_or_else(|e| panic!("{}", e.0));
        let whole = Whole::of(job, &mut first).expect("a job for pieces");
        let (p, _) = whole.piece(&FineSpot { c: [50.0, 5.0, 10.0], r: 2.0, h: 1.0 }).unwrap_or_else(|e| panic!("{}", e.0));
        p.samples.iter().fold((f64::INFINITY, 0.0), |(lo, hi), s| (s.vm.min(lo), s.vm.max(hi)))
    }

    /// The cut goes through the bond: what holds its nodes pulls through the bond as through the elements.
    #[test]
    fn an_even_pull_stays_even_in_a_piece_cut_through_a_bond() {
        let (lo, hi) = read(&stack(1, json!({"parts": ["under", "over"], "joins": [{"parts": ["under", "over"], "how": "bonded"}]})));
        assert!((lo - 30.0).abs() < 0.01 && (hi - 30.0).abs() < 0.01, "{lo} to {hi}");
    }

    /// Half a bar on the end of a whole one: where the two cannot be meshed as one, they are bonded as `joins`
    /// would have them, and move as they do.
    #[test]
    fn solids_that_cannot_be_meshed_as_one_are_bonded_where_they_touch() {
        let job = |joins: Value| {
            let mut j = stack(1, json!({"parts": ["under", "over"], "verify_mesh": false, "verify_stress": false, "min_elements": 0, "joins": joins,
                "loads": [{"name": "pull", "faces": [[0, 1]], "pressure_mpa": -30.0}]}));
            let short = &mut Arc::get_mut(&mut j.surfaces).unwrap()[1];
            short.positions.iter_mut().for_each(|p| p[0] *= 0.5);
            short.bounds.1[0] *= 0.5;
            short.volume = Some(5000.0);
            if let Some(AnalyticSurface::Plane { point, .. }) = &mut short.analytic[1] {
                point[0] *= 0.5;
            }
            j
        };
        let said = run_fea(&job(json!([{"parts": ["under", "over"], "how": "bonded"}]))).unwrap_or_else(|e| panic!("{}", e.0));
        let unsaid = run_fea(&job(Value::Null)).unwrap_or_else(|e| panic!("{}", e.0));
        assert!(said["bonded"].is_null() && unsaid["bonded"].is_object(), "{}", unsaid["bonded"]);
        let (a, b) = (said["max_displacement_mm"].as_f64().unwrap(), unsaid["max_displacement_mm"].as_f64().unwrap());
        assert!((a - b).abs() < 0.02 * a, "{a} and {b}");
        assert_eq!(all_pairs(&unsaid), 1);
    }

    fn all_pairs(r: &Value) -> u64 {
        r["bonded"]["face_pairs"].as_u64().unwrap_or(0)
    }

    #[test]
    fn a_piece_that_grows_freely_with_heat_has_only_the_loads_stress() {
        let (lo, hi) = read(&stack(0, json!({"temperature_change_c": 50.0})));
        assert!((lo - 30.0).abs() < 0.01 && (hi - 30.0).abs() < 0.01, "{lo} to {hi}");
    }
}

#[cfg(test)]
mod judge_tests {
    use super::*;

    #[test]
    fn an_even_stress_is_judged_though_its_highest_place_is_at_a_support() {
        let none = Track::default();
        let crit = CriticalDistance { r: 0.4, assumed: true };
        let at = |edge: f64| {
            let s = [SpotVerdict { peak: edge, converged: false, peak_error: 0.0, band_edge: true, singular: false, cd: &none, cd_in: None }, SpotVerdict { peak: 80.0, converged: true, peak_error: 0.1, band_edge: false, singular: false, cd: &none, cd_in: None }];
            judge(&s, 5.0, false, &crit)
        };
        assert_eq!((at(80.0 + 1e-9)["by"].clone(), at(80.0 + 1e-9)["mpa"].clone()), (json!("peak"), json!(80.0)));
        // one that is higher in earnest leaves it unjudged, however little: a held bar's stress is
        // 0.4 % higher just inside its support's zone, and that zone is what governs it
        assert_eq!(at(80.3)["by"], "none");
    }

    #[test]
    fn a_sharp_corner_is_judged_by_its_critical_distance_stress() {
        let cd = Track { values: vec![50.0, 54.0, 55.0, 55.2] };
        let none = Track::default();
        let crit = CriticalDistance { r: 0.4, assumed: true };
        // the corner's peak keeps rising; the stress over 0.4 mm round it settles at 55
        let s = [SpotVerdict { peak: 120.0, converged: false, peak_error: 30.0, band_edge: false, singular: false, cd: &cd, cd_in: None }, SpotVerdict { peak: 40.0, converged: true, peak_error: 1.0, band_edge: false, singular: false, cd: &none, cd_in: None }];
        let v = judge(&s, 5.0, false, &crit);
        assert_eq!(v["by"], "critical_distance");
        assert_eq!(v["mpa"], 55.2);
        assert_eq!(v["radius_assumed"], true);
        // a converged peak above it governs instead
        let s = [SpotVerdict { peak: 120.0, converged: false, peak_error: 30.0, band_edge: false, singular: false, cd: &cd, cd_in: None }, SpotVerdict { peak: 60.0, converged: true, peak_error: 1.0, band_edge: false, singular: false, cd: &none, cd_in: None }];
        assert_eq!(judge(&s, 5.0, false, &crit)["by"], "peak");
        // a support's edge with a reading above every figure: no verdict
        let s = [SpotVerdict { peak: 90.0, converged: false, peak_error: 0.0, band_edge: true, singular: false, cd: &cd, cd_in: None }, SpotVerdict { peak: 60.0, converged: true, peak_error: 1.0, band_edge: false, singular: false, cd: &none, cd_in: None }];
        assert_eq!(judge(&s, 5.0, false, &crit)["by"], "none");
    }

    #[test]
    fn a_corner_whose_stress_cannot_reach_a_settled_one_does_not_block_the_verdict() {
        // a printed robot body: a corner's reading climbed to 35.15 MPa; over 0.4 mm
        // round it 18.80, 19.42, 17.58 (not settled, 10.5%); elsewhere a peak settled at 31.665
        let corner = Track { values: vec![18.798, 19.42, 17.578] };
        let none = Track::default();
        let crit = CriticalDistance { r: 0.4, assumed: true };
        let s = [
            SpotVerdict { peak: 31.665, converged: true, peak_error: 2.5, band_edge: false, singular: false, cd: &none, cd_in: None },
            SpotVerdict { peak: 35.15, converged: false, peak_error: 37.0, band_edge: false, singular: true, cd: &corner, cd_in: None },
        ];
        let v = judge(&s, 5.0, false, &crit);
        assert_eq!(v["by"], "peak");
        assert_eq!(v["mpa"], 31.665);
        // a corner that could reach it still blocks it
        let near = Track { values: vec![28.0, 30.0, 33.0] };
        let s = [
            SpotVerdict { peak: 31.665, converged: true, peak_error: 2.5, band_edge: false, singular: false, cd: &none, cd_in: None },
            SpotVerdict { peak: 50.0, converged: false, peak_error: 37.0, band_edge: false, singular: true, cd: &near, cd_in: None },
        ];
        assert_eq!(judge(&s, 5.0, false, &crit)["by"], "none");
        // and a spot that is not a corner blocks by its reading, as before
        let s = [
            SpotVerdict { peak: 31.665, converged: true, peak_error: 2.5, band_edge: false, singular: false, cd: &none, cd_in: None },
            SpotVerdict { peak: 35.15, converged: false, peak_error: 37.0, band_edge: false, singular: false, cd: &corner, cd_in: None },
        ];
        assert_eq!(judge(&s, 5.0, false, &crit)["by"], "none");
    }

    #[test]
    fn the_average_is_weighted_and_bounded() {
        let crit = CriticalDistance { r: 1.0, assumed: false };
        let pts = vec![([0.0, 0.0, 0.0], 1.0, 100.0), ([0.5, 0.0, 0.0], 3.0, 20.0), ([2.0, 0.0, 0.0], 5.0, 1000.0)];
        let v = crit.average(pts.into_iter(), [0.0; 3]).unwrap();
        assert!((v - 40.0).abs() < 1e-12);
    }
}

// ------------------------------------------------------------------ is a linear answer valid

/// The rotation (rad: the size of the displacement gradient's skew part) and the strain (the
/// largest principal strain's size, bounded above by the symmetric part's norm) at a point.
pub fn rotation_strain(gu: &[[f64; 3]; 3]) -> (f64, f64) {
    let w = [0.5 * (gu[2][1] - gu[1][2]), 0.5 * (gu[0][2] - gu[2][0]), 0.5 * (gu[1][0] - gu[0][1])];
    let mut e2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let e = 0.5 * (gu[i][j] + gu[j][i]);
            e2 += e * e;
        }
    }
    ((w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt(), e2.sqrt())
}

/// Rotations below this (rad, about 3 degrees) leave a linear answer within about the 5% the
/// stress is checked to; above GEOMETRY_INVALID (about 9 degrees) the shape it was solved on is
/// not the shape that carries the load, and a linear answer is not a figure to judge by.
pub const GEOMETRY_CAUTION: f64 = 0.05;
pub const GEOMETRY_INVALID: f64 = 0.15;
/// Strain above which most plastics are past their linear range (and many past yield).
pub const STRAIN_CAUTION: f64 = 0.02;

/// The rotation and the strain exceeded over at least 1% of the body's volume (and where the
/// rotation is): a sharp corner's own gradient has no limit, and one corner element must not
/// decide whether the part as a whole moved too far for a linear solve. Per element: (rotation,
/// strain, volume, where).
pub fn linearity_of(els: &[(f64, f64, f64, P)]) -> Value {
    let total: f64 = els.iter().map(|e| e.2).sum();
    let over = |key: &dyn Fn(&(f64, f64, f64, P)) -> f64| -> (f64, P) {
        let mut v: Vec<&(f64, f64, f64, P)> = els.iter().collect();
        v.sort_by(|a, b| key(b).total_cmp(&key(a)));
        let mut acc = 0.0;
        for e in v {
            acc += e.2;
            if acc >= 0.01 * total {
                return (key(e), e.3);
            }
        }
        (0.0, [0.0; 3])
    };
    let (rot, at) = over(&|e| e.0);
    let (strain, _) = over(&|e| e.1);
    let peak = els.iter().map(|e| e.0).fold(0.0, f64::max);
    let mut o = linearity(rot, strain, at);
    o["peak_rotation_deg"] = json!(round_to(peak.to_degrees(), 2));
    o["over_share_of_volume"] = json!(0.01);
    o
}

/// THE LINEAR ANSWER'S OWN LIMIT, for the result: the largest local rotation and strain, and
/// whether a linear solve was a fair model. A small-displacement solve assumes the part keeps its
/// shape; where it turns a few degrees, loads that follow it (a lever arm, a membrane pulled
/// straight) change, and the stress with them.
pub fn linearity(rot: f64, strain: f64, at: P) -> Value {
    let status = if rot > GEOMETRY_INVALID { "NOT_VALID" } else if rot > GEOMETRY_CAUTION || strain > STRAIN_CAUTION { "CAUTION" } else { "OK" };
    let mut o = json!({"status": status, "max_rotation_rad": round_to(rot, 4), "max_rotation_deg": round_to(rot.to_degrees(), 2),
                       "max_strain": round_to(strain, 5), "at_mm": v3(at, 2)});
    let mut why = Vec::new();
    if rot > GEOMETRY_CAUTION {
        why.push(format!(
            "the part turns {:.1} degrees locally under the load: a linear solve assumes it keeps its shape, and the stress can be off by about as much as that angle in radians{}",
            rot.to_degrees(),
            if rot > GEOMETRY_INVALID { " - here more than the tolerance, so the figures are not a verdict; it needs a large-deflection solve" } else { "" }
        ));
    }
    if strain > STRAIN_CAUTION {
        why.push(format!("the strain reaches {:.1}%: past the linear range of most plastics (and past yield for many), where the stress-strain line bends", 100.0 * strain));
    }
    if !why.is_empty() {
        o["note"] = json!(why.join("; "));
    }
    o
}

#[cfg(test)]
mod linearity_tests {
    use super::*;

    #[test]
    fn a_rotation_and_a_stretch_are_told_apart() {
        // a small rigid turn of 0.1 rad about z, no strain
        let g = [[0.0, -0.1, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let (r, s) = rotation_strain(&g);
        assert!((r - 0.1).abs() < 1e-12 && s.abs() < 1e-12);
        assert_eq!(linearity(r, s, [0.0; 3])["status"], "CAUTION");
        // a pure stretch of 1%
        let (r, s) = rotation_strain(&[[0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        assert!(r.abs() < 1e-12 && (s - 0.01).abs() < 1e-12);
        assert_eq!(linearity(r, s, [0.0; 3])["status"], "OK");
        assert_eq!(linearity(0.2, 0.0, [0.0; 3])["status"], "NOT_VALID");
    }
}

/// The nodal forces of a free thermal strain alpha dT (the same on every axis): f = integral of
/// B^T D eps_th, which for an isotropic material is (3 lambda + 2 mu) alpha dT times each shape
/// function's gradient.
fn thermal_load(f: &mut [f64], x: &[P], tets: &[[u32; 10]], mat: &dyn Material, adt: f64, fixed: &[bool]) {
    let pts = quad::keast11();
    let wts = quad::keast11_weights();
    let per: Vec<[f64; 30]> = tets
        .par_iter()
        .map(|t| {
            let xe: [P; 10] = std::array::from_fn(|a| x[t[a] as usize]);
            let mut fe = [0.0; 30];
            for (l, w) in pts.iter().zip(wts) {
                let Some((g, p, det)) = quad::tet10_gradients(&xe, *l) else { continue };
                let (lam, mu, _) = mat.at(p);
                let c = (3.0 * lam + 2.0 * mu) * adt * w * det.abs();
                for a in 0..10 {
                    for i in 0..3 {
                        fe[3 * a + i] += c * g[a][i];
                    }
                }
            }
            fe
        })
        .collect();
    for (t, fe) in tets.iter().zip(&per) {
        for a in 0..10 {
            for i in 0..3 {
                let d = 3 * t[a] as usize + i;
                if !fixed[d] {
                    f[d] += fe[3 * a + i];
                }
            }
        }
    }
}
