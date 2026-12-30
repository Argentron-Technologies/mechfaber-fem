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

//! The volume mesh: FieldCraft's constrained Delaunay tetrahedralization of the FEA surface,
//! refined to the size field and made quadratic with the mid-edge nodes on the exact faces.

use fieldcraft_mesh::cdt::{CdtOptions, tetrahedralize};
use fieldcraft_mesh::size::LocalSize;
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::canonical::CanonicalSoup;
use fieldcraft_mesh::tet::{Order, QualityOptions, quality_mesh_on};
use fieldcraft_model::ElementKind;

use crate::quad::P;
use crate::join::{self, Body, Soup};
use crate::surface::FeaSurface;
use crate::{Refusal, v3};
use serde_json::json;
use fieldcraft_mesh::tet::geometry::AnalyticSurface;

/// How the mesh is made. The defaults are the engine's, chosen against the earlier solver
/// (no curvature or thin-wall refinement beyond what the size asks, a bounded improvement).
#[derive(Clone, Debug)]
pub struct Meshing {
    pub curvature_angle: f64,
    pub proximity: f64,
    pub grading: f64,
    pub improve: bool,
    pub improve_passes: Option<usize>,
    pub rounds: Option<usize>,
    pub odt_passes: Option<usize>,
    /// Improvement leaves alone elements whose smallest dihedral angle is at least this (degrees).
    /// 20 by default: no slivers, the results of 40 (FieldCraft's) at a third of the work.
    pub quality_target: Option<f64>,
}

impl Default for Meshing {
    fn default() -> Self {
        Meshing { curvature_angle: 0.0, proximity: 0.0, grading: 1.0, improve: true, improve_passes: Some(1), rounds: Some(3), odt_passes: Some(1), quality_target: Some(20.0) }
    }
}

pub struct TetMesh {
    pub x: Vec<P>,
    pub tets: Vec<[u32; 10]>,
    /// Boundary faces: 6 nodes (corners, then mid-edges 01 12 20), outward.
    pub bfaces: Vec<[u32; 6]>,
    /// Per boundary face: its tetrahedron and that one's local face (an index into
    /// ElementKind::Tet10.faces()).
    pub bface_tet: Vec<(u32, u8)>,
    pub size: f64,
    /// Elements asked for across a wall's thickness (0: the job's size alone); none: not looked at.
    pub walls: Option<f64>,
    /// Why the surface was filled as given and not at the elements' size first, where it was tried.
    pub as_given: Option<String>,
    pub min_dihedral: f64,
    pub slivers: usize,
    pub volume: f64,
    pub straightened: usize,
    pub unsnapped: usize,
    pub stopped: Vec<String>,
    /// surface preparation, constrained Delaunay, quality stage (ms); surface triangles in
    pub stages_ms: [f64; 3],
    pub surface_triangles: usize,
    pub improve: fieldcraft_mesh::tet::improve::ImproveStats,
    pub refine_rounds: usize,
    /// Bonded solids: the face pairs shared, and the touching faces refused (with why).
    pub bonded: Option<(usize, Vec<String>)>,
    /// The routine cleaning of a sound surface: short edges collapsed, flat edges turned, to (mm).
    pub cleaned: Option<(usize, usize, f64)>,
    /// What had to be put right in the host's tessellation.
    pub repaired: Option<crate::repair::Repaired>,
    /// Each node's part, where the parts are meshed apart (crate::screws); else empty.
    pub node_part: Vec<u16>,
}

/// What does not depend on the element size: the surface in canonical order, welded and
/// checked, and its constrained Delaunay tetrahedralization. Made once per surface and job, and
/// taken by every pass (the first, the stress check's levels, the mesh check).
pub struct Prepared {
    soup: CanonicalSoup,
    surface: BoundarySurface,
    cdt: fieldcraft_mesh::cdt::TetMesh,
    analytic: Vec<Option<AnalyticSurface>>,
    triangles: usize,
    /// What had to be put right in the host's tessellation first (crate::repair), if anything.
    pub repaired: Option<crate::repair::Repaired>,
    /// The routine cleaning of a sound surface: short edges collapsed, flat edges turned, to (mm).
    pub cleaned: Option<(usize, usize, f64)>,
}

/// The most a sound surface is moved by its routine cleaning (mm), whatever its tolerance says.
pub const CLEAN_AT_MOST: f64 = 0.1;

/// The surface checked and welded; when it is refused, repaired (orientation, then small gaps
/// within \`gap\`) and checked again - a good surface is taken exactly as given.
fn boundary(s: &Soup, by_face: &[Option<AnalyticSurface>], gap: f64, exact_volume: Option<f64>) -> Result<(CanonicalSoup, BoundarySurface, Vec<Option<AnalyticSurface>>, Option<crate::repair::Repaired>), String> {
    let attempt = |s: &Soup| -> Result<(CanonicalSoup, BoundarySurface, Vec<Option<AnalyticSurface>>), String> {
        let soup = CanonicalSoup::new(&s.positions, &s.triangles, &s.tri_face).map_err(|e| format!("surface: {e}"))?;
        let options = SurfaceOptions { weld_distance: s.weld_distance, ..SurfaceOptions::default() };
        let analytic = soup.analytic(by_face);
        let surface = BoundarySurface::new(&soup.positions, &soup.triangles, &soup.tri_face, &options)
            .map_err(|e| format!("the solid's surface cannot bound a volume mesh: {e}"))?
            .smooth_inside(&analytic.iter().map(Option::is_some).collect::<Vec<_>>());
        Ok((soup, surface, analytic))
    };
    let ((a, b, c), done) = heal(s, gap, exact_volume, attempt)?;
    Ok((a, b, c, done))
}

/// What `attempt` makes of the surface `s` as given; when it refuses, of `s` repaired (the winding
/// first, then small gaps within `gap` too), so long as the repair keeps the host's exact volume.
pub fn heal<T>(s: &Soup, gap: f64, exact_volume: Option<f64>, attempt: impl Fn(&Soup) -> Result<T, String>) -> Result<(T, Option<crate::repair::Repaired>), String> {
    let first = match attempt(s) {
        Ok(t) => return Ok((t, None)),
        Err(e) => e,
    };
    let mut last = first.clone();
    for gap_tol in [0.0, gap] {
        let (fixed, done) = crate::repair::repair(s, gap_tol)?;
        if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
            eprintln!("repair (gaps {gap_tol}): {done:?}");
        }
        if let Some(path) = std::env::var_os("MECHFABER_FEM_DUMP") {
            let j = serde_json::json!({"positions": fixed.positions, "triangles": fixed.triangles, "tri_face": fixed.tri_face, "weld_distance": fixed.weld_distance});
            let _ = std::fs::write(format!("{}.{gap_tol}.json", path.to_string_lossy()), j.to_string());
        }
        if !done.any() {
            continue;
        }
        // a repair must not change the shape: it may not take the volume further from the host's
        // exact one than the surface as given already was (its size, whichever way it was turned),
        // by more than 1% of it. (A host's tessellation can itself be a few percent off its
        // exact volume - seen: 3.2% on a leg - so it is judged against that, not against zero.)
        if let Some(v) = exact_volume.filter(|v| *v > 0.0) {
            let got = crate::repair::volume(&fixed);
            let given = crate::repair::volume(s).abs();
            if (got - v).abs() > (given - v).abs() + VOLUME_AGREEMENT * v {
                last = format!("repairing it changed the volume ({got:.1} mm³; as given {given:.1} mm³, exact {v:.1} mm³), so it was not used");
                continue;
            }
        }
        match attempt(&fixed) {
            Ok(t) => return Ok((t, Some(done))),
            Err(e) => {
                if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                    eprintln!("repaired, still refused: {}", e.chars().take(300).collect::<String>());
                }
                last = e
            }
        }
    }
    Err(if last == first { first } else { format!("{first}; repairing it did not help: {last}") })
}

/// How closely a repaired surface's volume must match the host's exact volume.
const VOLUME_AGREEMENT: f64 = 0.01;

/// Points on edges allowed when every way of meshing a surface has stopped at the mesher's usual
/// limit. That limit is a fixed count, and a long part with fine detail all along it (an extruded
/// profile) honestly needs more: 84 000 and 182 000 for two tessellations of a 500 mm one. The
/// need follows length over closeness, not the vertex count, so only the floor is fixed.
const MANY_POINTS: usize = 500_000;

fn many_points(s: &Soup) -> CdtOptions {
    CdtOptions { max_steiner: MANY_POINTS.max(2 * s.positions.len()), ..CdtOptions::default() }
}

/// Where the mesher stopped at its limit of points on edges: the place, how close the surface comes
/// to itself there and how long its triangles are there, mm.
fn too_fine(e: &fieldcraft_mesh::Error, s: &Soup) -> Option<([f64; 3], f64, f64)> {
    use fieldcraft_mesh::{Error, Kind, message::Part};
    let Error::Measured(Kind::Limit, m) = e else { return None };
    let at = m.0.iter().find_map(|p| match p {
        Part::Point(p) => <[f64; 3]>::try_from(p.as_slice()).ok(),
        _ => None,
    })?;
    let tri = |t: &[u32; 3]| t.map(|k| s.positions[k as usize]);
    let reach = s.positions.iter().flatten().fold(1.0f64, |a, v| a.max(v.abs())) * 1e-9;
    // the triangles the place lies on, and the nearest of the others: what the surface comes that close to
    let (mut long, mut near) = (0.0f64, f64::INFINITY);
    for t in &s.triangles {
        let [a, b, c] = tri(t);
        let d = crate::infill::tri_dist2(at, a, b, c).sqrt();
        if d > reach {
            near = near.min(d);
        } else {
            for (p, q) in [(a, b), (b, c), (c, a)] {
                long = long.max((0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt());
            }
        }
    }
    (long > 0.0 && near.is_finite()).then_some((at, near, long))
}

/// Why a surface could not be filled with tetrahedra. Where detail far finer than the triangles beside it is the
/// reason, the place, how fine it is and how long they are.
fn not_filled(e: &fieldcraft_mesh::Error, s: &Soup, limit: usize) -> String {
    let Some((at, near, long)) = too_fine(e, s) else { return format!("tetrahedralization failed: {e}") };
    format!(
        "the surface near [{:.3}, {:.3}, {:.3}] mm is too fine to mesh beside faces this long: it comes within {near:.4} mm of itself there (a thin wall, a narrow gap, a lip or a small fillet), and its triangles there are up to {long:.0} mm long. Thicken that detail or leave it out of the solid; or write the surface with shorter triangles there (more than {} Steiner points)",
        at[0], at[1], at[2],
        limit
    )
}

pub fn prepare(s: &Soup, by_face: &[Option<AnalyticSurface>], gap: f64, exact_volume: Option<f64>) -> Result<Prepared, String> {
    prepare_within(s, by_face, gap, exact_volume, CdtOptions::default().max_steiner)
}

/// [`prepare`], with the points on edges the first attempts are allowed.
fn prepare_within(s: &Soup, by_face: &[Option<AnalyticSurface>], gap: f64, exact_volume: Option<f64>, usual: usize) -> Result<Prepared, String> {
    let within = CdtOptions { max_steiner: usual, ..CdtOptions::default() };
    let t0 = std::time::Instant::now();
    let (soup, surface, analytic, repaired) = boundary(s, by_face, gap, exact_volume)?;
    crate::prof::add("mesh.surface", t0.elapsed().as_secs_f64() * 1e3);
    let t1 = std::time::Instant::now();
    let fine = |e: &str| e.contains("Steiner points");
    // gap is twice the chordal tolerance; a file that states none is judged by its size
    let diag = {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &s.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt()
    };
    let most = if gap > 0.0 { gap / 2.0 } else { 1e-3 * diag };
    let given = crate::repair::volume(s).abs();
    // A SOUND SURFACE IS CLEANED FIRST, BY NO MORE THAN ITS OWN TOLERANCE: a tessellation's
    // needle triangles and edges a few microns long are followed by the tetrahedra point for
    // point, and leave elements of no volume that read noise for stress and spoil the system's
    // conditioning. Edges shorter than the tessellation's chordal tolerance are made a point (the
    // shape moves by less than the tessellation is already off the true one). Where that
    // changes nothing, changes the volume or does not mesh, the surface is taken as given.
    // (MECHFABER_FEM_CLEAN=0: never; MECHFABER_FEM_CLEAN=<mm>: to that instead.)
    let ahead: Option<f64> = match std::env::var("MECHFABER_FEM_CLEAN").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(v) if v <= 0.0 => None,
        Some(v) => Some(v),
        None => Some(most.min(CLEAN_AT_MOST)),
    };
    // the cleaned surface, where the mesher's limit is all that stopped it
    let mut cleaned_fine = None;
    if let Some(tol) = ahead {
        let (fixed, collapsed, thin) = crate::repair::condition(s, tol);
        let got = crate::repair::volume(&fixed).abs();
        let target = exact_volume.filter(|v| *v > 0.0).unwrap_or(given);
        if collapsed + thin > 0 && (got - target).abs() <= (given - target).abs() + VOLUME_AGREEMENT * target {
            let made = boundary(&fixed, by_face, gap, exact_volume).and_then(|(soup, surface, analytic, rep)| {
                let cdt = tetrahedralize(&surface, &within).map_err(|e| not_filled(&e, &fixed, usual))?;
                Ok((soup, surface, analytic, rep, cdt))
            });
            match made {
                Ok((soup, surface, analytic, rep, cdt)) => {
                    crate::prof::add("mesh.cdt", t1.elapsed().as_secs_f64() * 1e3);
                    return Ok(Prepared { soup, surface, cdt, analytic, triangles: s.triangles.len(), repaired: rep.or(repaired), cleaned: Some((collapsed, thin, tol)) });
                }
                Err(e) if fine(&e) => cleaned_fine = Some((fixed, (collapsed, thin, tol))),
                Err(_) => {}
            }
        }
    }
    let hopeless;
    let first = match tetrahedralize(&surface, &within) {
        Ok(cdt) => {
            crate::prof::add("mesh.cdt", t1.elapsed().as_secs_f64() * 1e3);
            return Ok(Prepared { soup, surface, cdt, analytic, triangles: s.triangles.len(), repaired, cleaned: None });
        }
        Err(e) => {
            // one edge alone would need more points than are ever allowed: not worth minutes of trying
            hopeless = too_fine(&e, s).is_some_and(|(_, near, long)| long / near > many_points(s).max_steiner as f64);
            not_filled(&e, s, usual)
        }
    };
    // THE SURFACE IS SOUND BUT TOO FINE IN PLACES TO MESH FROM (needle triangles, strips a few
    // microns wide: a tessellator's leavings). Its short edges are collapsed and its thin
    // triangles taken out, a little more each try and never by more than a third of the
    // tessellation's own tolerance, and it is tried again; what was done goes in the result.
    let mut last = String::new();
    for tol in [most, most / 3.0, most / 10.0] {
        crate::watch::stage("cleaning the surface")?;
        let (fixed, collapsed, thin) = crate::repair::condition(s, tol);
        if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
            eprintln!("clean to {tol}: {collapsed} collapsed, {thin} turned, {} triangles left", fixed.triangles.len());
        }
        if let Some(path) = std::env::var_os("MECHFABER_FEM_DUMP") {
            let j = serde_json::json!({"format": "mechfaber-fea-surface", "version": 1, "units": "mm", "positions": fixed.positions, "triangles": fixed.triangles, "tri_face": fixed.tri_face, "weld_distance": fixed.weld_distance});
            let _ = std::fs::write(format!("{}.clean{tol:.3}.json", path.to_string_lossy()), j.to_string());
        }
        if collapsed + thin == 0 {
            continue;
        }
        let got = crate::repair::volume(&fixed).abs();
        let target = exact_volume.filter(|v| *v > 0.0).unwrap_or(given);
        if (got - target).abs() > (given - target).abs() + VOLUME_AGREEMENT * target {
            last = format!("cleaning it to {tol:.3} mm changed the volume ({got:.1} mm³ from {given:.1} mm³), so it was not used");
            continue;
        }
        let made = boundary(&fixed, by_face, gap, exact_volume).and_then(|(soup, surface, analytic, rep)| {
            let cdt = tetrahedralize(&surface, &within).map_err(|e| not_filled(&e, &fixed, usual))?;
            Ok((soup, surface, analytic, rep, cdt))
        });
        match made {
            Ok((soup, surface, analytic, rep, cdt)) => {
                let mut done = rep.or(repaired).unwrap_or_default();
                done.edges_collapsed = collapsed;
                done.thin_removed = thin;
                done.collapse_tol = tol;
                crate::prof::add("mesh.cdt", t1.elapsed().as_secs_f64() * 1e3);
                return Ok(Prepared { soup, surface, cdt, analytic, triangles: s.triangles.len(), repaired: Some(done), cleaned: None });
            }
            Err(e) => {
                if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                    eprintln!("  still: {}", e.chars().take(600).collect::<String>());
                }
                last = format!("cleaned to {tol:.3} mm ({collapsed} short edges, {thin} edges turned), still: {e}");
            }
        }
    }
    // EVERY WAY STOPPED AT THE USUAL LIMIT: the surface is long and finely detailed rather than bad,
    // so it is meshed once more with many more points allowed. Last, so that a surface which meshes
    // within the limit, as given or cleaned, keeps the mesh it always had.
    if fine(&first) && !hopeless {
        crate::watch::stage("meshing a long, finely detailed surface")?;
        let from = cleaned_fine.as_ref().map_or(s, |(fixed, _)| fixed);
        let (soup, surface, analytic, repaired, cleaned) = match cleaned_fine {
            Some((_, how)) => {
                let (soup, surface, analytic, rep) = boundary(from, by_face, gap, exact_volume)?;
                (soup, surface, analytic, rep.or(repaired), Some(how))
            }
            None => (soup, surface, analytic, repaired, None),
        };
        let more = many_points(s);
        let cdt = tetrahedralize(&surface, &more).map_err(|e| not_filled(&e, from, more.max_steiner))?;
        crate::prof::add("mesh.cdt", t1.elapsed().as_secs_f64() * 1e3);
        return Ok(Prepared { soup, surface, cdt, analytic, triangles: s.triangles.len(), repaired, cleaned });
    }
    Err(match (last.is_empty(), fine(&first) && fine(&last)) {
        (true, _) => first,
        (_, true) => format!("{first}. Cleaning the surface, by {most:.3} mm at most, did not help"),
        _ => format!("{first}; cleaning the surface did not help: {last}"),
    })
}

/// Whether surfaces are brought to the elements' size before they are filled (crate::resurface).
/// `MECHFABER_FEM_SKIN=0`: never, every surface is filled as given (as to 0.24).
pub fn resurfacing() -> bool {
    std::env::var("MECHFABER_FEM_SKIN").as_deref() != Ok("0")
}

/// How far the surface at the elements' size may lie from the one given, over that size.
const OFF_SURFACE: f64 = 0.02;

pub fn mesh(s: &FeaSurface, size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing) -> Result<TetMesh, String> {
    let mut refused = None;
    if resurfacing() {
        let soup = Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance };
        match resurfaced(&soup, &s.analytic, 2.0 * s.chordal, s.volume, size, hmin, locals, how, &[]) {
            Ok(m) => return Ok(m),
            Err(e) => refused = Some(e),
        }
    }
    let p = s
        .prepared
        .get_or_init(|| {
            let soup = Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance };
            prepare(&soup, &s.analytic, 2.0 * s.chordal, s.volume).map(std::sync::Arc::new)
        })
        .clone()?;
    Ok(TetMesh { as_given: refused, ..mesh_prepared(&p, size, hmin, locals, how, &[])? })
}

/// One body's mesh; frozen: the faces (original tags) whose triangles are kept exactly, shared with
/// a bonded neighbour.
pub fn mesh_soup(s: &Soup, by_face: &[Option<AnalyticSurface>], size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing, frozen: &[u32]) -> Result<TetMesh, String> {
    let mut refused = None;
    if resurfacing() {
        match resurfaced(s, by_face, 0.0, None, size, hmin, locals, how, frozen) {
            Ok(m) => return Ok(m),
            Err(e) => refused = Some(e),
        }
    }
    Ok(TetMesh { as_given: refused, ..mesh_prepared(&prepare(s, by_face, 0.0, None)?, size, hmin, locals, how, frozen)? })
}

/// The mesh from the surface at the elements' size, or why it cannot be made (the surface as given is
/// then meshed, as before).
#[allow(clippy::too_many_arguments)]
fn resurfaced(s: &Soup, by_face: &[Option<AnalyticSurface>], gap: f64, volume: Option<f64>, size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing, frozen: &[u32]) -> Result<TetMesh, String> {
    let t = std::time::Instant::now();
    let ready = sound(s, by_face, gap, volume);
    crate::prof::add("mesh.surface", t.elapsed().as_secs_f64() * 1e3);
    let mut ready = ready?;
    let mut geometry = fieldcraft_mesh::tet::geometry::Tessellation::new(&ready.surface, ready.analytic.clone());
    // THIN WALLS: a wall that bends is too stiff with elements wider than it is thick (a robot's thigh at
    // 12 mm: 11 % too stiff, and 1 % with these), so the elements are held to the walls' thickness, or as
    // near it as keeps the mesh to WALLS_MOST. A job that says (`fem_mesh.proximity`) has what it says.
    let steps: Vec<f64> = if how.proximity > 0.0 { vec![how.proximity] } else { WALL_STEPS.to_vec() };
    let last = steps.len() - 1;
    let held = holes(&ready.surface, &ready.analytic, size);
    let (mut tried, mut why) = (0, String::new());
    for (i, &share) in steps.iter().enumerate() {
        let how = Meshing { proximity: share, ..how.clone() };
        let field_of = |s: &BoundarySurface, g: &fieldcraft_mesh::tet::geometry::Tessellation| fieldcraft_mesh::tet::size_field(s, g, size, &QualityOptions { held: held.clone(), ..quality_options(size, hmin, locals, &how) });
        let mut field = field_of(&ready.surface, &geometry);
        let looks = skin_triangles(&ready.surface, &field);
        if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
            eprintln!("walls at {share} elements to their thickness: about {looks:.0} triangles");
        }
        if i < last && looks > WALLS_MOST {
            continue;
        }
        // the facets no coarser than the elements can follow the exact faces by (crate::exact)
        let t = std::time::Instant::now();
        let kept: Vec<u32> = frozen.iter().filter_map(|&f| ready.soup.canonical_tag(f)).collect();
        // (only where the job asks for elements finer than its own size: others are no smaller than the facets)
        let asked = fieldcraft_mesh::size::RegionSize::new(size, how.grading.max(1e-3), locals.to_vec()).ok();
        let tol = |q: P| {
            let h = asked.as_ref().map_or(size, |a| fieldcraft_mesh::size::SizeField::size(a, q));
            if h < 0.5 * size { OFF_SURFACE * h } else { f64::INFINITY }
        };
        if !locals.is_empty()
            && let Some((x, triangles, tags)) = crate::exact::closer(&ready.surface, &ready.analytic, &tol, &kept)
            && let Ok(s) = BoundarySurface::new(&x, &triangles, &tags, &SurfaceOptions { weld_distance: 0.0, ..SurfaceOptions::default() }).inspect_err(|e| if std::env::var("MECHFABER_FEM_DEBUG").is_ok() { eprintln!("not brought onto the exact faces: {e}") })
        {
            if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                eprintln!("brought onto the exact faces: {} triangles -> {} in {:.0} ms", ready.surface.triangles().len(), triangles.len(), t.elapsed().as_secs_f64() * 1e3);
            }
            ready.surface = s.smooth_inside(&ready.analytic.iter().map(Option::is_some).collect::<Vec<_>>());
            geometry = fieldcraft_mesh::tet::geometry::Tessellation::new(&ready.surface, ready.analytic.clone());
            field = field_of(&ready.surface, &geometry);
        }
        crate::prof::add("mesh.exact", t.elapsed().as_secs_f64() * 1e3);
        match mesh_resurfaced(&ready, &field, size, hmin, locals, &how, frozen) {
            Ok(m) => return Ok(TetMesh { walls: Some(share), ..m }),
            Err(e) => why = e.chars().take(300).collect(),
        }
        tried += 1;
        if tried == 2 {
            break;
        }
    }
    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
        eprintln!("resurfacing refused: {why}");
    }
    Err(why)
}

/// Elements to a wall's thickness, the best first; 0: the job's size alone.
const WALL_STEPS: [f64; 4] = [1.0, 0.7, 0.5, 0.0];
/// The surface triangles up to which walls are refined: some 70 000 elements, meshed in about 5 s. Past
/// it, on the long extrusions tried, one element across a wall changed the displacement by under 1 %.
const WALLS_MOST: f64 = 11_000.0;

/// The most an element's edge may be of a hole's radius. A 4.2 mm hole through 6 mm elements had
/// three or four edges round it, some straight across: bent onto the hole they turned the elements
/// behind them inside out, so they were left straight and the hole came out a sixth too small.
const HOLE_EDGE: f64 = 1.2;
/// The least of a turn a hollow round face covers to be a hole's (a fillet covers a quarter).
const HOLE_TURN: f64 = 1.0 / 3.0;

/// Places along the walls of the holes that are narrow for the elements, with the size wanted there.
fn holes(surface: &BoundarySurface, analytic: &[Option<AnalyticSurface>], size: f64) -> Vec<(P, f64)> {
    let x = surface.points();
    let sub = |a: P, b: P| [0, 1, 2].map(|k| a[k] - b[k]);
    let dot = |a: P, b: P| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: P, b: P| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut of_face: std::collections::BTreeMap<u32, Vec<[P; 3]>> = Default::default();
    for (t, &f) in surface.triangles().iter().zip(surface.tri_face()) {
        if matches!(analytic.get(f as usize), Some(Some(AnalyticSurface::Cylinder { radius, .. })) if HOLE_EDGE * radius < size) {
            of_face.entry(f).or_default().push(t.map(|v| x[v as usize]));
        }
    }
    let mut out = Vec::new();
    for (f, tris) in of_face {
        let Some(Some(AnalyticSurface::Cylinder { origin, axis, radius })) = analytic.get(f as usize) else { continue };
        let long = dot(*axis, *axis).sqrt().max(1e-300);
        let w = axis.map(|c| c / long);
        // two directions across the axis
        let k = (0..3).min_by(|&a, &b| w[a].abs().total_cmp(&w[b].abs())).unwrap_or(0);
        let mut e = [0.0; 3];
        e[k] = 1.0;
        let u = cross(w, e);
        let v = cross(w, u);
        let (mut hollow, mut seen) = (0.0, [false; 72]);
        for c in &tris {
            let mid = sub([0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0), *origin);
            hollow -= dot(cross(sub(c[1], c[0]), sub(c[2], c[0])), sub(mid, w.map(|q| q * dot(mid, w))));
            // (every step of the turn from the facet's first corner to its last)
            let at = c.map(|p| dot(sub(p, *origin), v).atan2(dot(sub(p, *origin), u)));
            let turn = |a: f64| (a - at[0] + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            let (lo, hi) = (turn(at[1]).min(turn(at[2])).min(0.0), turn(at[1]).max(turn(at[2])).max(0.0));
            let n = ((hi - lo) / std::f64::consts::TAU * 144.0).ceil() as usize;
            for s in 0..=n {
                let a = at[0] + lo + (hi - lo) * s as f64 / n.max(1) as f64;
                seen[((a / std::f64::consts::TAU).rem_euclid(1.0) * 72.0) as usize % 72] = true;
            }
        }
        if hollow <= 0.0 || (seen.iter().filter(|s| **s).count() as f64) < HOLE_TURN * 72.0 {
            continue;
        }
        let h = HOLE_EDGE * radius;
        for c in tris {
            // (a long facet has corners only at its ends)
            let mut left = vec![(c, 0u32)];
            while let Some((c, deep)) = left.pop() {
                let len = |i: usize| dot(sub(c[(i + 1) % 3], c[i]), sub(c[(i + 1) % 3], c[i]));
                let i = (0..3).max_by(|&a, &b| len(a).total_cmp(&len(b))).unwrap_or(0);
                if len(i) > h * h && deep < 20 {
                    let m = [0, 1, 2].map(|k| 0.5 * (c[i][k] + c[(i + 1) % 3][k]));
                    left.extend([([c[i], m, c[(i + 2) % 3]], deep + 1), ([m, c[(i + 1) % 3], c[(i + 2) % 3]], deep + 1)]);
                } else {
                    out.extend(c.map(|p| (p, h)));
                }
            }
        }
    }
    out
}

/// The most a speck measures, over the elements' size.
const SPECK: f64 = 0.05;

/// Take out the SPECKS: degenerate elements far smaller than the rest that stand on the surface by one
/// face, the other three bare. They are no part of the shape (parts in 1e14 of its volume), and one on a
/// loaded face bends as a hair does. Not on a face shared with a neighbour, whose triangles are fixed.
fn drop_specks(q: &mut fieldcraft_mesh::tet::QualityMesh, size: f64, frozen: &[u32]) -> usize {
    use fieldcraft_mesh::tet::TaggedFace;
    let face_of = |e: &[u32], k: usize| {
        let mut f: Vec<u32> = (0..4).filter(|&i| i != k).map(|i| e[i]).collect();
        f.sort_unstable();
        f
    };
    let mut gone = vec![false; q.elements.len()];
    // (one may stand on another)
    for _ in 0..8 {
        let mut bare: std::collections::BTreeMap<u32, Vec<TaggedFace>> = Default::default();
        q.boundary.iter().for_each(|f| bare.entry(f.tet).or_default().push(*f));
        let mut stands: std::collections::BTreeMap<Vec<u32>, (u32, u32)> = Default::default();
        for (&t, f) in bare.iter().filter(|(_, f)| f.len() == 3) {
            let e = &q.elements[t as usize];
            let c = [0, 1, 2, 3].map(|i| q.points[e[i] as usize]);
            let long = (0..4).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| (0..3).map(|k| (c[i][k] - c[j][k]).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
            if long > SPECK * size || crate::fea::tet_quality(c) > crate::fea::DEGENERATE || f.iter().any(|b| b.face != f[0].face || frozen.contains(&b.face)) {
                continue;
            }
            if let Some(k) = (0..4).find(|&k| f.iter().all(|f| usize::from(f.opposite) != k)) {
                stands.insert(face_of(e, k), (t, f[0].face));
            }
        }
        if stands.is_empty() {
            break;
        }
        let mut under = Vec::new();
        for (t, e) in q.elements.iter().enumerate().filter(|(t, _)| !gone[*t]) {
            for k in 0..4 {
                if let Some(&(on, face)) = stands.get(&face_of(e, k)).filter(|s| s.0 as usize != t) {
                    under.push((on, TaggedFace { tet: t as u32, opposite: k as u8, face }));
                }
            }
        }
        // (two that stand on each other alone are left: nothing holds them)
        let out: std::collections::BTreeSet<u32> = under.iter().map(|u| u.0).collect();
        under.retain(|u| !out.contains(&u.1.tet));
        if under.is_empty() {
            break;
        }
        let out: std::collections::BTreeSet<u32> = under.iter().map(|u| u.0).collect();
        out.iter().for_each(|&t| gone[t as usize] = true);
        q.boundary.retain(|f| !out.contains(&f.tet));
        q.boundary.extend(under.into_iter().map(|u| u.1));
    }
    let n = gone.iter().filter(|g| **g).count();
    if n == 0 {
        return 0;
    }
    let mut at = vec![0u32; gone.len()];
    let mut next = 0;
    for (a, g) in at.iter_mut().zip(&gone) {
        *a = next;
        next += u32::from(!g);
    }
    q.boundary.iter_mut().for_each(|f| f.tet = at[f.tet as usize]);
    let mut it = gone.iter();
    q.elements.retain(|_| it.next() == Some(&false));
    let mut used = vec![false; q.points.len()];
    q.elements.iter().flatten().for_each(|&v| used[v as usize] = true);
    let mut to = vec![0u32; used.len()];
    let mut next = 0;
    for (a, u) in to.iter_mut().zip(&used) {
        *a = next;
        next += u32::from(*u);
    }
    q.elements.iter_mut().flatten().for_each(|v| *v = to[*v as usize]);
    let mut it = used.iter();
    q.points.retain(|_| it.next() == Some(&true));
    n
}

#[cfg(test)]
mod speck_tests {
    use super::*;
    use fieldcraft_mesh::tet::{QualityMesh, QualityReport, TaggedFace};

    #[test]
    fn a_speck_on_the_surface_is_taken_out_and_nothing_else() {
        // a tetrahedron, one on its slanted face with a tiny corner cut from it, and a needle on that
        let h = 1e-4;
        let points = vec![[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.02]];
        let elements = vec![vec![0, 2, 1, 3], vec![0, 1, 2, 4]];
        let on = |tet: u32, bare: [u8; 3], face: u32| bare.map(|opposite| TaggedFace { tet, opposite, face });
        let whole = QualityMesh { points, elements, kind: ElementKind::Tet4, boundary: [on(0, [0, 1, 2], 4), on(1, [0, 1, 2], 7)].concat(), report: QualityReport::default() };
        let mut q = whole.clone();
        assert_eq!(drop_specks(&mut q, 1.0, &[]), 1);
        assert_eq!((q.points.len(), q.elements.clone()), (4, vec![vec![0, 2, 1, 3]]));
        // the face it stood on is bare now, and of the face it lay on
        assert_eq!(q.boundary.len(), 4);
        assert!(q.boundary.contains(&TaggedFace { tet: 0, opposite: 3, face: 7 }));
        // not on a face whose triangles a neighbour shares, nor one the size of the elements
        assert_eq!(drop_specks(&mut whole.clone(), 1.0, &[7]), 0);
        assert_eq!(drop_specks(&mut whole.clone(), 0.1, &[]), 0);
    }
}

/// About how many triangles of the sizes `field` asks for cover the surface.
fn skin_triangles(surface: &BoundarySurface, field: &(dyn fieldcraft_mesh::size::SizeField + Sync)) -> f64 {
    let x = surface.points();
    let mut sum = 0.0;
    for t in surface.triangles() {
        // (halved across its longest side until it is no larger than the size there)
        let mut left = vec![(t.map(|v| x[v as usize]), 0u32)];
        while let Some((c, deep)) = left.pop() {
            let mid = |a: P, b: P| [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
            let len = |a: P, b: P| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
            let h = field.size([0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0));
            let k = (0..3).max_by(|&i, &j| len(c[i], c[(i + 1) % 3]).total_cmp(&len(c[j], c[(j + 1) % 3]))).unwrap_or(0);
            let (a, b, o) = (c[k], c[(k + 1) % 3], c[(k + 2) % 3]);
            if len(a, b) > 2.0 * h && deep < 24 {
                let m = mid(a, b);
                left.extend([([a, m, o], deep + 1), ([m, b, o], deep + 1)]);
                continue;
            }
            let (u, v) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| o[k] - a[k]));
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            sum += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() / (0.433 * h * h);
        }
    }
    sum
}

/// What the volume mesher is asked for, and the sizes the surface is brought to before it.
fn quality_options(size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing) -> QualityOptions {
    let d = QualityOptions::default();
    QualityOptions {
        size: Some(size),
        // (a wall's elements no smaller than an eighth of the job's: where two faces meet at a sharp
        // edge the wall between them has no thickness at all)
        min_size: if how.proximity > 0.0 { 0.125 } else { (hmin / size).min(d.min_size) },
        curvature_angle: how.curvature_angle,
        proximity: how.proximity,
        grading: how.grading,
        locals: locals.to_vec(),
        ..d
    }
}

/// The surface brought to the elements' size first (crate::resurface), and the mesh from that.
fn mesh_resurfaced(p: &Sound, field: &(dyn fieldcraft_mesh::size::SizeField + Sync), size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing, frozen: &[u32]) -> Result<TetMesh, String> {
    use fieldcraft_mesh::tet::geometry::Tessellation;
    let t = std::time::Instant::now();
    let geometry = Tessellation::new(&p.surface, Vec::new());
    let h = |q: P| field.size(q);
    let tol = |q: P| OFF_SURFACE * field.size(q);
    let (x, triangles, tags, done, ready) = crate::resurface::resurface(&p.surface, &geometry, &h, &tol, &frozen.iter().filter_map(|&f| p.soup.canonical_tag(f)).collect::<Vec<_>>());
    crate::prof::add("mesh.resurface", t.elapsed().as_secs_f64() * 1e3);
    let t = std::time::Instant::now();
    let skin = BoundarySurface::new(&x, &triangles, &tags, &SurfaceOptions { weld_distance: 0.0, ..SurfaceOptions::default() })
        .map_err(|e| format!("the surface at the mesh size: {e}"))?
        .smooth_inside(&p.analytic.iter().map(Option::is_some).collect::<Vec<_>>());
    crate::prof::add("mesh.skin_check", t.elapsed().as_secs_f64() * 1e3);
    let t = std::time::Instant::now();
    let cdt = fieldcraft_mesh::cdt::tetrahedralize_from(&skin, &CdtOptions::default(), ready).map_err(|e| format!("filling the surface at the mesh size: {e}"))?;
    crate::prof::add("mesh.cdt", t.elapsed().as_secs_f64() * 1e3);
    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
        eprintln!("resurfaced: {} triangles -> {} ({done:?}), {} Steiner points, volume {:.3} -> {:.3}", p.surface.triangles().len(), triangles.len(), cdt.steiner.len(), p.surface.volume(), skin.volume());
    }
    mesh_from(&p.soup, &p.surface, Some(&skin), &cdt, &p.analytic, (p.triangles, &p.repaired, p.cleaned), size, hmin, locals, how, frozen)
}

/// The cosine of the turn at which an inside edge is a sharp corner (20 degrees: at less, a facet's).
const INSIDE: f64 = 0.94;

/// A surface checked and cleaned, not filled.
pub struct Sound {
    soup: CanonicalSoup,
    surface: BoundarySurface,
    analytic: Vec<Option<AnalyticSurface>>,
    triangles: usize,
    repaired: Option<crate::repair::Repaired>,
    cleaned: Option<(usize, usize, f64)>,
}

impl Sound {
    /// Its points, triangles, their tags and the tags' surfaces.
    pub fn parts(&self) -> (&[P], &[[u32; 3]], &[u32], &[Option<AnalyticSurface>]) {
        (self.surface.points(), self.surface.triangles(), self.surface.tri_face(), &self.analytic)
    }

    /// Its sharp inside corners: the edges at which the surface turns in by more than INSIDE. No mesh has a
    /// highest stress there: by linear elasticity it is infinite (M. L. Williams, *J. Appl. Mech.* 19, 1952).
    pub fn inside_corners(&self) -> Vec<[P; 2]> {
        let (x, tris) = (self.surface.points(), self.surface.triangles());
        let sub = |a: P, b: P| [0, 1, 2].map(|k| a[k] - b[k]);
        let dot = |a: P, b: P| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let normal = |t: [u32; 3]| {
            let c = t.map(|v| x[v as usize]);
            let (u, v) = (sub(c[1], c[0]), sub(c[2], c[0]));
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let l = dot(n, n).sqrt().max(1e-300);
            n.map(|v| v / l)
        };
        let mut out = Vec::new();
        for e in self.surface.feature_edges() {
            let [s, t] = e.triangles.map(|t| tris[t as usize]);
            let (n, m) = (normal(s), normal(t));
            let [a, b] = e.vertices.map(|v| x[v as usize]);
            let Some(far) = t.iter().find(|v| !e.vertices.contains(v)) else { continue };
            if dot(n, m) < INSIDE && dot(sub(x[*far as usize], a), n) > 0.0 {
                out.push([a, b]);
            }
        }
        out
    }
}

/// A body's surface as its meshes are made from it.
pub fn sound_of(s: &FeaSurface) -> Result<Sound, String> {
    let soup = Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance };
    sound(&soup, &s.analytic, 2.0 * s.chordal, s.volume)
}

/// The first of [`prepare`]'s surfaces: cleaned where that keeps its volume, else as given.
fn sound(s: &Soup, by_face: &[Option<AnalyticSurface>], gap: f64, exact_volume: Option<f64>) -> Result<Sound, String> {
    let given = crate::repair::volume(s).abs();
    let target = exact_volume.filter(|v| *v > 0.0).unwrap_or(given);
    if gap > 0.0 {
        let tol = (gap / 2.0).min(CLEAN_AT_MOST);
        let (fixed, collapsed, thin) = crate::repair::condition(s, tol);
        let got = crate::repair::volume(&fixed).abs();
        if collapsed + thin > 0 && (got - target).abs() <= (given - target).abs() + VOLUME_AGREEMENT * target {
            if let Ok((soup, surface, analytic, repaired)) = boundary(&fixed, by_face, gap, exact_volume) {
                return Ok(Sound { soup, surface, analytic, triangles: s.triangles.len(), repaired, cleaned: Some((collapsed, thin, tol)) });
            }
        }
    }
    let (soup, surface, analytic, repaired) = boundary(s, by_face, gap, exact_volume)?;
    Ok(Sound { soup, surface, analytic, triangles: s.triangles.len(), repaired, cleaned: None })
}

fn mesh_prepared(p: &Prepared, size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing, frozen: &[u32]) -> Result<TetMesh, String> {
    mesh_from(&p.soup, &p.surface, None, &p.cdt, &p.analytic, (p.triangles, &p.repaired, p.cleaned), size, hmin, locals, how, frozen)
}

#[allow(clippy::too_many_arguments)]
fn mesh_from(
    soup: &CanonicalSoup,
    surface: &BoundarySurface,
    skin: Option<&BoundarySurface>,
    cdt: &fieldcraft_mesh::cdt::TetMesh,
    analytic: &[Option<AnalyticSurface>],
    of: (usize, &Option<crate::repair::Repaired>, Option<(usize, usize, f64)>),
    size: f64,
    hmin: f64,
    locals: &[LocalSize],
    how: &Meshing,
    frozen: &[u32],
) -> Result<TetMesh, String> {
    let analytic = analytic.to_vec();
    let (ms_surface, ms_cdt) = (0.0, 0.0);
    let t2 = std::time::Instant::now();
    let d = QualityOptions::default();
    let mut improve_options = d.improve_options.clone();
    if let Some(p) = how.improve_passes {
        improve_options.max_passes = p;
    }
    if let Some(t) = how.quality_target {
        improve_options.good = t.to_radians().sin();
    }
    let qo = QualityOptions {
        order: Order::Quadratic,
        improve: how.improve,
        improve_options,
        rounds: how.rounds.unwrap_or(d.rounds),
        odt_passes: how.odt_passes.unwrap_or(d.odt_passes),
        held: holes(surface, &analytic, size),
        frozen_faces: frozen.iter().filter_map(|&f| soup.canonical_tag(f)).collect(),
        ..quality_options(size, hmin, locals, how)
    };
    let mut q = quality_mesh_on(surface, skin.unwrap_or(surface), cdt, analytic, &qo).map_err(|e| format!("meshing failed at {size} mm: {e}"))?;
    soup.restore_tags(&mut q);
    drop_specks(&mut q, size, frozen);
    // A face shared with a bonded neighbour has the neighbour's triangles, or the two do not meet: one
    // point more on it (the filling may have needed it) and this mesh is not taken.
    if skin.is_some() && !frozen.is_empty() {
        let given = (0..surface.triangles().len()).filter(|&t| surface.tri_face().get(t).is_some_and(|f| qo.frozen_faces.contains(f))).count();
        let got = q.boundary.iter().filter(|f| frozen.contains(&f.face)).count();
        if got != given {
            return Err(format!("the faces shared with a neighbour came out with {got} triangles, not their {given}"));
        }
    }
    let ms_quality = t2.elapsed().as_secs_f64() * 1e3;
    crate::prof::add("mesh.quality", ms_quality);
    for &(name, t) in &q.report.stage_ms.0 {
        let key = match name {
            "setup" => "q.setup",
            "coarsen" => "q.coarsen",
            "refine" => "q.refine",
            "odt" => "q.odt",
            "improve" => "q.improve",
            "between" => "q.between",
            "snap" => "q.snap",
            "compact+gate" => "q.compact+gate",
            "quadratic" => "q.quadratic",
            _ => "q.other",
        };
        crate::prof::add(key, t);
    }
    let face_tab = ElementKind::Tet10.faces();
    let tets: Vec<[u32; 10]> = q.elements.iter().map(|e| std::array::from_fn(|k| e[k])).collect();
    let mut bfaces = Vec::with_capacity(q.boundary.len());
    let mut bface_tet = Vec::with_capacity(q.boundary.len());
    for f in &q.boundary {
        let Some(n) = f.element_face() else { continue };
        let el = &q.elements[f.tet as usize];
        let nodes = face_tab[usize::from(n) - 1];
        bfaces.push(std::array::from_fn(|k| el[nodes[k]]));
        bface_tet.push((f.tet, n - 1));
    }
    let r = &q.report;
    let m = TetMesh {
        x: q.points,
        tets,
        bfaces,
        bface_tet,
        size,
        walls: None,
        as_given: None,
        min_dihedral: r.output.min_dihedral,
        slivers: r.output.slivers,
        volume: r.volume,
        straightened: r.straightened,
        unsnapped: r.unsnapped,
        stopped: r.stopped.clone(),
        stages_ms: [ms_surface, ms_cdt, ms_quality],
        surface_triangles: of.0,
        improve: r.improve.clone(),
        refine_rounds: r.refine.len(),
        bonded: None,
        repaired: of.1.clone(),
        cleaned: of.2,
        node_part: Vec::new(),
    };
    Ok(m)
}

/// Several solids bonded into one (the earlier solver's gmsh BooleanFragments): their touching faces
/// shared on one triangulation ([`join::share`]), each body meshed with those faces frozen, the
/// nodes the bodies then have in common merged, and the outer boundary found again (a shared face
/// is inside the one solid). Returns the mesh, the face pairs bonded and the touching faces
/// refused, with why.
/// The bodies meshed as one solid, when fusing their surfaces ([`crate::repair::fuse`]) leaves a
/// surface that bounds a volume equal to theirs together; `None` to bond them the other way.
fn mesh_fused(surfaces: &[&FeaSurface], size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing) -> Option<(TetMesh, usize, Vec<String>)> {
    let debug = std::env::var("MECHFABER_FEM_DEBUG").is_ok();
    let soups: Vec<Soup> = surfaces
        .iter()
        .map(|s| Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance })
        .collect();
    let counts: Vec<usize> = surfaces
        .iter()
        .map(|s| s.analytic.len().max(s.tri_face.iter().map(|f| *f as usize + 1).max().unwrap_or(0)))
        .collect();
    let chordal = surfaces.iter().map(|s| s.chordal).fold(0.0, f64::max);
    let (fused, pairs) = crate::repair::fuse(&soups.iter().zip(&counts).map(|(s, c)| (s, *c)).collect::<Vec<_>>(), 2.0 * chordal);
    if pairs == 0 {
        if debug {
            eprintln!("fuse: no touching faces coincide");
        }
        return None;
    }
    let mut analytic = Vec::new();
    for (s, c) in surfaces.iter().zip(&counts) {
        let mut a = s.analytic.clone();
        a.resize(*c, None);
        analytic.extend(a);
    }
    let volume: Option<f64> = surfaces.iter().map(|s| s.volume).sum();
    let r = Ok(()).and_then(|()| {
        // the fused surface must enclose what the bodies did together
        if let Some(v) = volume.filter(|v| *v > 0.0) {
            let got = crate::repair::volume(&fused);
            let given: f64 = soups.iter().map(|s| crate::repair::volume(s).abs()).sum();
            if (got - v).abs() > (given - v).abs() + VOLUME_AGREEMENT * v {
                return Err(format!("the fused surface encloses {got:.1} mm³, the bodies {v:.1} mm³"));
            }
        }
        let refused = match resurfacing().then(|| resurfaced(&fused, &analytic, 0.0, volume, size, hmin, locals, how, &[])) {
            Some(Ok(m)) => return Ok(m),
            Some(Err(e)) => Some(e),
            None => None,
        };
        Ok(TetMesh { as_given: refused, ..mesh_prepared(&prepare(&fused, &analytic, 0.0, volume)?, size, hmin, locals, how, &[])? })
    });
    match r {
        Ok(mut m) => {
            m.bonded = Some((pairs, Vec::new()));
            Some((m, pairs, Vec::new()))
        }
        Err(e) => {
            if debug {
                eprintln!("fuse: {pairs} face pairs taken out, but: {e}");
            }
            None
        }
    }
}

/// The refusal of solids whose touching faces were not all bonded: every pair, in words and as `unbonded`.
fn unbonded(refused: &[join::Unbonded], parts: &[String]) -> Refusal {
    let named = |(b, f): (usize, u32)| parts.get(b).map_or(format!("face {f} of solid {b}"), |p| format!("face {f} of solid {b} ('{p}')"));
    let face = |(b, f): (usize, u32)| json!({"solid": b, "part": parts.get(b), "face": f});
    let at = |p: Option<P>| p.map(|p| v3(p, 3));
    let said: Vec<String> = refused
        .iter()
        .take(20)
        .map(|u| {
            let place = u.at.map_or(String::new(), |p| format!(" at [{:.3}, {:.3}, {:.3}] mm", p[0], p[1], p[2]));
            format!("{} and {}{place}: {}", named(u.first), named(u.second), u.why)
        })
        .collect();
    let more = if refused.len() > said.len() { format!("; and {} more", refused.len() - said.len()) } else { String::new() };
    Refusal(
        format!(
            "the solids touch but {} of their touching face pairs could not be bonded, so they would be held together only at a few points: {}{more}. Say how the parts are joined (`joins`, `screws`), and each keeps its own mesh; or unite the bodies (a boolean union) before writing the FEA surfaces",
            refused.len(),
            said.join("; ")
        ),
        Some(json!({"unbonded": refused.iter().map(|u| json!({"first": face(u.first), "second": face(u.second), "at_mm": at(u.at), "reason": u.reason, "why": u.why, "fault_mm": at(u.fault)})).collect::<Vec<_>>()})),
    )
}

/// `apart`: each part stays a mesh of its own, joined to none, whatever it touches (crate::screws).
/// `parts`: the solids' names, for a refusal.
pub fn mesh_bonded(surfaces: &[&FeaSurface], parts: &[String], size: f64, hmin: f64, locals: &[LocalSize], how: &Meshing, apart: bool) -> Result<(TetMesh, usize, Vec<String>), Refusal> {
    // first, the bodies fused into one solid where their touching faces coincide (as gmsh's
    // boolean fragments make them one): exact, and one mesh; the joint remesh below otherwise
    if !apart && std::env::var("MECHFABER_FEM_FUSE").as_deref() != Ok("0") {
        if let Some(done) = mesh_fused(surfaces, size, hmin, locals, how) {
            return Ok(done);
        }
    }
    // bodies that overlap cannot be bonded face to face: the host unites them (solidcore's
    // boolean) before writing the surfaces
    let soup = |s: &FeaSurface| Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance };
    for i in 0..surfaces.len() {
        for j in 0..surfaces.len() {
            if i != j {
                let f = crate::repair::overlap_fraction(&soup(surfaces[i]), &soup(surfaces[j]));
                if f > 0.05 {
                    return Err(format!(
                        "solids {i} and {j} overlap ({:.0}% of solid {j}'s skin lies inside solid {i}): they are one part held as overlapping bodies; unite them (a boolean union) before writing the FEA surfaces",
                        100.0 * f
                    )
                    .into());
                }
            }
        }
    }
    let t0 = std::time::Instant::now();
    let mut repaired: Option<crate::repair::Repaired> = None;
    let mut bodies: Vec<Body> = surfaces
        .iter()
        .enumerate()
        .map(|(i, s)| -> Result<(Body, Option<crate::repair::Repaired>), String> {
            let soup = Soup { positions: s.positions.clone(), triangles: s.triangles.clone(), tri_face: s.tri_face.clone(), weld_distance: s.weld_distance };
            // each body's surface must bound a volume, repaired as a single body's is if not
            let (soup, done) = heal(&soup, 2.0 * s.chordal, s.volume, |t: &Soup| {
                let c = CanonicalSoup::new(&t.positions, &t.triangles, &t.tri_face).map_err(|e| format!("surface: {e}"))?;
                BoundarySurface::new(&c.positions, &c.triangles, &c.tri_face, &SurfaceOptions { weld_distance: t.weld_distance, ..SurfaceOptions::default() })
                    .map_err(|e| format!("body `solid {i}`: {e}"))?;
                Ok(t.clone())
            })?;
            Ok((Body { name: format!("solid {i}"), soup, analytic: s.analytic.clone() }, done))
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .map(|(b, done)| {
            if let Some(d) = done {
                let r = repaired.get_or_insert_with(crate::repair::Repaired::default);
                r.flipped += d.flipped;
                r.pieces_turned += d.pieces_turned;
                r.stitched |= d.stitched;
                r.caps_removed += d.caps_removed;
                r.walls_removed += d.walls_removed;
                r.pinches_parted += d.pinches_parted;
            }
            b
        })
        .collect();
    let chordal = surfaces.iter().map(|s| s.chordal).fold(0.0, f64::max);
    let shared = if apart { Default::default() } else { join::share(&mut bodies, size, chordal)? };
    // touching faces that could not be bonded leave the solids held together only where a few
    // nodes happen to coincide - a hinge, not the part (seen: a display 11 times too flexible).
    // A wrong answer is worse than none, so this is refused.
    if !shared.refused.is_empty() {
        return Err(unbonded(&shared.refused, parts));
    }
    let ms_share = t0.elapsed().as_secs_f64() * 1e3;
    // (side by side: no body's mesh depends on another's any more)
    let names = parts;
    let parts: Vec<TetMesh> = {
        use rayon::prelude::*;
        bodies
            .par_iter()
            .enumerate()
            .map(|(i, b)| mesh_soup(&b.soup, &b.analytic, size, hmin, locals, how, shared.frozen.get(i).map_or(&[][..], |v| v.as_slice())).map_err(|e| format!("solid {i}{}: {e}", names.get(i).map_or(String::new(), |n| format!(" ('{n}')")))))
            .collect::<Result<_, String>>()?
    };
    // all the bodies' nodes and elements; nodes that coincide (the shared faces') merged
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for m in &parts {
        for p in &m.x {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    let weld = surfaces.iter().map(|s| s.weld_distance).fold(0.0, f64::max);
    let tol = (1e-7 * diag).max(weld);
    let mut x: Vec<P> = Vec::new();
    let mut tets: Vec<[u32; 10]> = Vec::new();
    let mut grid: std::collections::BTreeMap<[i64; 3], Vec<u32>> = std::collections::BTreeMap::new();
    let cell = |p: P| p.map(|c| (c / tol.max(1e-12)).floor() as i64);
    let mut merged = 0usize;
    let mut node_part: Vec<u16> = Vec::new();
    for (own, m) in parts.iter().enumerate() {
        let on_boundary: std::collections::BTreeSet<u32> = m.bfaces.iter().flatten().copied().collect();
        let mut map = vec![0u32; m.x.len()];
        for (k, p) in m.x.iter().enumerate() {
            let mut found = None;
            if !apart && on_boundary.contains(&(k as u32)) {
                let c = cell(*p);
                'look: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            for &j in grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]).into_iter().flatten() {
                                let q = x[j as usize];
                                if (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2) <= tol * tol {
                                    found = Some(j);
                                    break 'look;
                                }
                            }
                        }
                    }
                }
            }
            map[k] = match found {
                Some(j) => {
                    merged += 1;
                    j
                }
                None => {
                    let j = x.len() as u32;
                    x.push(*p);
                    if on_boundary.contains(&(k as u32)) {
                        grid.entry(cell(*p)).or_default().push(j);
                    }
                    j
                }
            };
        }
        if apart {
            node_part.resize(x.len(), own as u16);
        }
        tets.extend(m.tets.iter().map(|t| t.map(|v| map[v as usize])));
    }
    // the outer boundary: element faces on one element only
    let face_tab = ElementKind::Tet10.faces();
    let mut count: std::collections::BTreeMap<[u32; 3], (u32, u8, usize)> = std::collections::BTreeMap::new();
    for (e, t) in tets.iter().enumerate() {
        for (fl, f) in face_tab.iter().enumerate() {
            let mut key = [t[f[0]], t[f[1]], t[f[2]]];
            key.sort_unstable();
            let entry = count.entry(key).or_insert((e as u32, fl as u8, 0));
            entry.2 += 1;
        }
    }
    let mut bfaces = Vec::new();
    let mut bface_tet = Vec::new();
    for (_, (e, fl, n)) in count {
        if n != 1 {
            continue;
        }
        let t = &tets[e as usize];
        let f = face_tab[fl as usize];
        bfaces.push(std::array::from_fn(|k| t[f[k]]));
        bface_tet.push((e, fl));
    }
    let first = &parts[0];
    let mesh = TetMesh {
        x,
        tets,
        bfaces,
        bface_tet,
        size,
        walls: parts.iter().map(|m| m.walls).min_by(|a, b| a.unwrap_or(0.0).total_cmp(&b.unwrap_or(0.0))).flatten(),
        as_given: parts.iter().find_map(|m| m.as_given.clone()),
        min_dihedral: parts.iter().map(|m| m.min_dihedral).fold(f64::INFINITY, f64::min),
        slivers: parts.iter().map(|m| m.slivers).sum(),
        volume: parts.iter().map(|m| m.volume).sum(),
        straightened: parts.iter().map(|m| m.straightened).sum(),
        unsnapped: parts.iter().map(|m| m.unsnapped).sum(),
        stopped: parts.iter().flat_map(|m| m.stopped.clone()).collect(),
        stages_ms: [ms_share + parts.iter().map(|m| m.stages_ms[0]).sum::<f64>(), parts.iter().map(|m| m.stages_ms[1]).sum(), parts.iter().map(|m| m.stages_ms[2]).sum()],
        surface_triangles: parts.iter().map(|m| m.surface_triangles).sum(),
        improve: first.improve.clone(),
        refine_rounds: first.refine_rounds,
        bonded: Some((shared.pairs, Vec::new())),
        repaired,
        cleaned: None,
        node_part,
    };
    let _ = merged;
    Ok((mesh, shared.pairs, Vec::new()))
}

#[cfg(test)]
mod too_fine_tests {
    use super::*;

    /// A prism twisted by 30 degrees, `high` high: it cannot be filled without a point of the mesher's own.
    fn twisted(high: f64) -> Soup {
        let ring = |z: f64, turn: f64| (0..3).map(move |k| (f64::from(k) * 120.0 + turn).to_radians()).map(move |a| [100.0 * a.cos(), 100.0 * a.sin(), z]);
        let positions: Vec<P> = ring(0.0, 0.0).chain(ring(high, 30.0)).collect();
        let mut triangles = vec![[0, 2, 1], [3, 4, 5]];
        for k in 0..3u32 {
            let n = (k + 1) % 3;
            triangles.extend([[k, n, 3 + k], [n, 3 + n, 3 + k]]);
        }
        Soup { positions, tri_face: (0..triangles.len() as u32).collect(), triangles, weld_distance: 0.0 }
    }

    #[test]
    fn a_surface_too_fine_to_fill_is_told_by_place_and_size() {
        let turned = |s: Soup| {
            // (the diagonals that lean inwards: the other way round it is convex)
            let mut t = s.clone();
            for k in 0..3usize {
                let (a, b) = (k as u32, (k as u32 + 1) % 3);
                t.triangles[2 + 2 * k] = [a, b, 3 + b];
                t.triangles[3 + 2 * k] = [a, 3 + b, 3 + a];
            }
            [s, t]
        };
        let mut told = Vec::new();
        for s in turned(twisted(150.0)) {
            let surface = BoundarySurface::new(&s.positions, &s.triangles, &s.tri_face, &SurfaceOptions::default()).unwrap();
            if let Err(e) = tetrahedralize(&surface, &CdtOptions { max_steiner: 0, ..CdtOptions::default() }) {
                told.push(not_filled(&e, &s, 0));
                // and meshed all the same, by the last way: with more points allowed
                let p = prepare_within(&s, &[], 0.0, None, 0).unwrap();
                assert!(!p.cdt.steiner.is_empty() && p.repaired.is_none());
            }
        }
        assert_eq!(told.len(), 1, "{told:?}");
        assert!(told[0].starts_with("the surface near [") && told[0].contains("Steiner points"), "{told:?}");
    }

    #[test]
    fn the_detail_and_the_triangles_beside_it_are_measured() {
        use fieldcraft_mesh::{Error, message::{Message, Part}};
        // two triangles of a long edge, and a face 0.04 mm under it
        let s = Soup {
            positions: vec![[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 50.0], [0.0, -5.0, -0.04], [300.0, -5.0, -0.04], [0.0, 400.0, -0.04]],
            triangles: vec![[0, 1, 2], [0, 3, 1], [4, 6, 5]],
            tri_face: vec![0, 1, 2],
            weld_distance: 0.0,
        };
        let text = not_filled(&Error::limit(Message(vec![Part::Text("the last near ".into()), Part::Point(vec![120.0, 0.0, 0.0])])), &s, 9);
        assert!(text.contains("[120.000, 0.000, 0.000]") && text.contains("0.0400 mm") && text.contains("up to 500 mm"), "{text}");
        assert!(not_filled(&Error::Limit("more than 9 tetrahedra".into()), &s, 9).starts_with("tetrahedralization failed: "));
    }
}
