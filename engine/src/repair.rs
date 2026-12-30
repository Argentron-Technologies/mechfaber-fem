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

//! Repairing a host's tessellation that cannot bound a volume mesh, as the earlier solver's gmsh heals
//! a B-rep before meshing it. Only run when the surface is refused, so a good surface is meshed
//! exactly as given; what was done is reported with the result.
//!
//! 0. **Shared corners and slivers.** Points within the weld distance are made one (so triangles
//!    of different faces are seen to meet), and a triangle with no area whose third corner lies on
//!    its long edge (a "cap") is taken out by splitting the triangle across that edge at that
//!    corner - the surface keeps its shape. Seen on a forearm part: one cap among 7000 triangles.
//!    And an **internal wall** - two flat faces in one plane, facing each other, with the same
//!    boundary (two bosses fused end to end, each keeping its end cap) - is taken out, both faces,
//!    leaving the solid they divided; where such faces only overlap in part, the overlap is cut
//!    out of both ([`crate::coplanar`]).
//! 1. **Orientation.** Across an edge two triangles share, a consistent surface lists the edge in
//!    opposite directions. Each connected piece is walked from its first triangle (breadth first,
//!    in index order), marking the triangles that list a shared edge the same way as the one they
//!    were reached from; the winding most of the piece's triangles have is kept and the others are
//!    turned over. (A tessellator that winds one triangle of a face backwards - seen on a turret
//!    part: one triangle against its three neighbours - is put right by this.)
//!    Then each shell is turned to face as its nesting says: out for a body's outside (inside an
//!    even number of other shells), in for a void's (an odd number), by ray crossings.
//!    Last, a **pinch** - material meeting material only along a line (a boss's rim on a bore's
//!    rim of the same radius: seen on a wrist part), its edges shared by four triangles - is
//!    parted by a slit a hundredth of the mean edge wide ([`crate::pinch`]).
//! 2. **Gaps.** Open edges closer than the tolerance are closed (points merged, T-junctions split:
//!    [`crate::join::stitch`]).
//! 3. **A check.** Repairing must not change the shape: the repaired surface's volume has to agree
//!    with the exact volume the host reports (`volume_mm3`) to 1%, or the repair is not used.

use std::collections::{BTreeMap, VecDeque};

use crate::join::Soup;

/// What [`repair`] changed.
#[derive(Debug, Default, Clone)]
pub struct Repaired {
    pub flipped: usize,
    pub pieces_turned: usize,
    pub stitched: bool,
    pub caps_removed: usize,
    pub walls_removed: usize,
    pub pinches_parted: usize,
    /// Edges shorter than `collapse_tol` made a point ([`condition`]).
    pub edges_collapsed: usize,
    /// Edges turned within flat faces for better-shaped triangles ([`condition`]).
    pub thin_removed: usize,
    /// The length below which an edge was collapsed (mm); 0: none were.
    pub collapse_tol: f64,
}

impl Repaired {
    pub fn any(&self) -> bool {
        self.flipped > 0 || self.pieces_turned > 0 || self.stitched || self.caps_removed > 0 || self.walls_removed > 0 || self.pinches_parted > 0 || self.edges_collapsed > 0 || self.thin_removed > 0
    }
}

/// `s` with its triangles wound consistently and facing out, and (when `stitch_tolerance` > 0) its
/// small gaps closed.
pub fn repair(s: &Soup, stitch_tolerance: f64) -> Result<(Soup, Repaired), String> {
    let mut out = s.clone();
    let mut done = Repaired::default();
    if stitch_tolerance > 0.0 {
        out = crate::join::stitch::stitch(&out, stitch_tolerance)?;
        done.stitched = out.triangles.len() != s.triangles.len() || out.triangles != s.triangles;
    }
    weld(&mut out);
    done.caps_removed = remove_caps(&mut out, 0.0);
    done.walls_removed = remove_internal_walls(&mut out);
    let cut = if std::env::var_os("MECHFABER_FEM_NO_COPLANAR").is_some() { 0 } else { crate::coplanar::cancel_coplanar_overlaps(&mut out)? };
    if cut > 0 {
        done.walls_removed += cut;
        weld(&mut out);
        done.caps_removed += remove_caps(&mut out, 0.0);
    }
    // edges -> the triangles on them, with the direction each lists it in
    let mut uses: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    for (t, tri) in out.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            uses.entry((a.min(b), a.max(b))).or_default().push((t, a < b));
        }
    }
    let n = out.triangles.len();
    let mut flip = vec![false; n];
    let mut seen = vec![false; n];
    let mut pieces: Vec<Vec<usize>> = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut piece = Vec::new();
        let mut queue = VecDeque::from([start]);
        seen[start] = true;
        while let Some(t) = queue.pop_front() {
            piece.push(t);
            let tri = out.triangles[t];
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let key = (a.min(b), a.max(b));
                let Some(on) = uses.get(&key) else { continue };
                if on.len() != 2 {
                    continue; // only a manifold edge says how its neighbour must turn
                }
                // this triangle's direction along the edge, as it will end up
                let mine = (a < b) != flip[t];
                for &(o, dir) in on {
                    if o == t || seen[o] {
                        continue;
                    }
                    // consistent: the neighbour lists the edge the other way
                    flip[o] = dir == mine;
                    seen[o] = true;
                    queue.push_back(o);
                }
            }
        }
        pieces.push(piece);
    }
    // within each piece the winding most of its triangles have is the right one: a tessellator's
    // error is a few triangles (an inner shell of a void legitimately faces the other way, so no
    // piece is judged by its volume)
    for piece in &pieces {
        let against = piece.iter().filter(|&&t| flip[t]).count();
        let invert = 2 * against > piece.len();
        if invert {
            done.pieces_turned += 1;
        }
        for &t in piece {
            if flip[t] != invert {
                out.triangles[t].swap(1, 2);
                done.flipped += 1;
            }
        }
    }
    // then each shell faces the way its nesting says: a shell inside an even number of others
    // (the outside of a body) faces out, one inside an odd number (a void) faces in
    let vol6: Vec<f64> = pieces.iter().map(|p| signed_volume6(&out, p)).collect();
    for i in 0..pieces.len() {
        let probe = {
            let [a, b, c] = out.triangles[pieces[i][0]].map(|k| out.positions[k as usize]);
            [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
        };
        let depth = (0..pieces.len()).filter(|&j| j != i && vol6[j].abs() > vol6[i].abs() && inside(&out, &pieces[j], probe)).count();
        let want_out = depth % 2 == 0;
        if vol6[i] != 0.0 && (vol6[i] > 0.0) != want_out {
            for &t in &pieces[i] {
                out.triangles[t].swap(1, 2);
            }
            done.pieces_turned += 1;
            done.flipped += pieces[i].len();
        }
    }
    // a pinch (material meeting material along a line) is parted by a slit a hundredth of the
    // mean edge long
    let mut total = 0.0;
    for t in &out.triangles {
        for k in 0..3 {
            let (a, b) = (out.positions[t[k] as usize], out.positions[t[(k + 1) % 3] as usize]);
            total += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        }
    }
    let mean = total / (3 * out.triangles.len().max(1)) as f64;
    let gap = (0.01 * mean).max(20.0 * out.weld_distance);
    done.pinches_parted = crate::pinch::part_pinches(&mut out, gap);
    Ok((out, done))
}

/// Six times the volume a closed surface (or a piece of one) encloses, signed by its winding.
pub fn signed_volume6(s: &Soup, piece: &[usize]) -> f64 {
    piece
        .iter()
        .map(|&t| {
            let [a, b, c] = s.triangles[t].map(|i| s.positions[i as usize]);
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        })
        .sum()
}

/// The volume all of `s` encloses (mm³), by its winding.
pub fn volume(s: &Soup) -> f64 {
    signed_volume6(s, &(0..s.triangles.len()).collect::<Vec<_>>()) / 6.0
}

/// Whether `p` is inside the shell `piece`: crossings of a ray in a direction no tessellation lines
/// up with (an odd count is inside). (No two of its parts in a simple ratio: a ray at 2 to 1 ran along the diagonal of a
/// block's face and met both its triangles, and blocks that only touch were refused as overlapping.)
fn inside(s: &Soup, piece: &[usize], p: [f64; 3]) -> bool {
    const D: [f64; 3] = [0.836_412_719, 0.452_917_433, 0.308_763_151];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut hits = 0usize;
    for &t in piece {
        let [a, b, c] = s.triangles[t].map(|i| s.positions[i as usize]);
        let (e1, e2) = (sub(b, a), sub(c, a));
        let h = cross(D, e2);
        let det = dot(e1, h);
        if det.abs() < 1e-14 {
            continue;
        }
        let f = 1.0 / det;
        let sv = sub(p, a);
        let u = f * dot(sv, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cross(sv, e1);
        let v = f * dot(D, q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        if f * dot(e2, q) > 1e-12 {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// Every corner renumbered to the first point within the weld distance of it (positions kept).
fn weld(s: &mut Soup) {
    let w = s.weld_distance.max(1e-9);
    let key = |p: [f64; 3]| p.map(|c| (c / w).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = std::collections::HashMap::new();
    let mut rep = vec![0u32; s.positions.len()];
    for (i, &p) in s.positions.iter().enumerate() {
        let k = key(p);
        let mut found = None;
        'look: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(c) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        if let Some(&j) = c.iter().find(|&&j| {
                            let q = s.positions[j as usize];
                            (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2) <= w * w
                        }) {
                            found = Some(j);
                            break 'look;
                        }
                    }
                }
            }
        }
        rep[i] = match found {
            Some(j) => j,
            None => {
                grid.entry(k).or_default().push(i as u32);
                i as u32
            }
        };
    }
    for t in &mut s.triangles {
        *t = t.map(|v| rep[v as usize]);
    }
    // a triangle two of whose corners became one has no surface: dropped
    let keep: Vec<bool> = s.triangles.iter().map(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).collect();
    if keep.iter().any(|k| !k) {
        let mut k = keep.iter();
        s.triangles.retain(|_| *k.next().unwrap_or(&true));
        let mut k = keep.iter();
        s.tri_face.retain(|_| *k.next().unwrap_or(&true));
    }
}

/// Whether every corner of triangles `a` lies within `tol` of triangles `b`, the nearest one facing
/// the other way.
fn lies_on(s: &Soup, a: &[usize], b: &[usize], tol: f64) -> bool {
    use fieldcraft_mesh::tet::geometry::closest_on_triangle;
    let normal = |t: usize| {
        let [p, q, r] = s.triangles[t].map(|v| s.positions[v as usize]);
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    };
    a.iter().all(|&t| {
        let na = normal(t);
        s.triangles[t].iter().all(|&v| {
            let p = s.positions[v as usize];
            let mut best = (f64::INFINITY, usize::MAX);
            for &u in b {
                let [x, y, z] = s.triangles[u].map(|w| s.positions[w as usize]);
                let c = closest_on_triangle(p, x, y, z);
                let d = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
                if d < best.0 {
                    best = (d, u);
                }
            }
            if best.1 == usize::MAX || best.0 > tol * tol {
                return false;
            }
            let nb = normal(best.1);
            na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < 0.0
        })
    })
}

/// The share of points just inside `b` (up to 200, from its triangles) that are inside `a`: well
/// above zero when the bodies overlap (touching bodies give none).
pub fn overlap_fraction(a: &Soup, b: &Soup) -> f64 {
    let all: Vec<usize> = (0..a.triangles.len()).collect();
    let stride = (b.triangles.len() / 200).max(1);
    let (mut n, mut inside_a) = (0usize, 0usize);
    for t in (0..b.triangles.len()).step_by(stride) {
        let [p, q, r] = b.triangles[t].map(|v| b.positions[v as usize]);
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let len = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        if len == 0.0 {
            continue;
        }
        // a hundredth of a millimetre into b, against its outward normal
        let step = 0.01;
        let c = [(p[0] + q[0] + r[0]) / 3.0 - step * x[0] / len, (p[1] + q[1] + r[1]) / 3.0 - step * x[1] / len, (p[2] + q[2] + r[2]) / 3.0 - step * x[2] / len];
        n += 1;
        if inside(a, &all, c) {
            inside_a += 1;
        }
    }
    if n == 0 { 0.0 } else { inside_a as f64 / n as f64 }
}

/// Bodies that touch, as one solid: their surfaces put together, points within the weld distance
/// made one, and each pair of touching faces with the same outline (lying on each other, facing
/// apart: flat, or curved within `curved`) taken out. Returns the surface and how many pairs went;
/// the caller checks it bounds a volume (it does not where the bodies touch only in part).
pub fn fuse(parts: &[(&Soup, usize)], curved: f64) -> (Soup, usize) {
    let mut out = Soup::default();
    let mut first = 0u32;
    for (part, faces) in parts {
        let base = out.positions.len() as u32;
        out.positions.extend(&part.positions);
        out.triangles.extend(part.triangles.iter().map(|t| t.map(|v| v + base)));
        out.tri_face.extend(part.tri_face.iter().map(|f| f + first));
        out.weld_distance = out.weld_distance.max(part.weld_distance);
        first += *faces as u32;
    }
    weld(&mut out);
    let pairs = remove_coincident_faces(&mut out, curved);
    (out, pairs)
}

/// A TESSELLATION TOO FINE IN PLACES TO MESH FROM: edges shorter than `tol` are made a point
/// and triangles thinner than it are taken out, so that no two of the surface's edges run closer
/// together than `tol` over a length many times that (which a boundary-conforming
/// tetrahedralization can only follow with points at that spacing: tens of thousands of them, and
/// slivers for elements). An edge is collapsed only where the surface stays a surface (its ends
/// share exactly the two corners opposite it) and no triangle beside it turns over; the point
/// kept is the end on more B-rep faces (a corner before an edge, an edge before a face's inside).
/// The shape moves by at most `tol`. Returns the surface, the edges collapsed and the triangles
/// taken out.
pub fn condition(s: &Soup, tol: f64) -> (Soup, usize, usize) {
    let mut out = s.clone();
    weld(&mut out);
    let mut collapsed = 0usize;
    let d2 = |s: &Soup, a: u32, b: u32| {
        let (p, q) = (s.positions[a as usize], s.positions[b as usize]);
        (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)
    };
    let normal = |p: [[f64; 3]; 3]| {
        let (u, v) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
        [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    };
    for _ in 0..16 {
        let nv = out.positions.len();
        let mut around: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (t, tri) in out.triangles.iter().enumerate() {
            for &v in tri {
                around[v as usize].push(t as u32);
            }
        }
        // how many B-rep faces meet at each point
        let rank: Vec<usize> = around
            .iter()
            .map(|ts| {
                let mut f: Vec<u32> = ts.iter().map(|&t| out.tri_face[t as usize]).collect();
                f.sort_unstable();
                f.dedup();
                f.len()
            })
            .collect();
        let mut short: Vec<(f64, u32, u32)> = Vec::new();
        for tri in &out.triangles {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let l = d2(&out, a, b);
                if a < b && l < tol * tol {
                    short.push((l, a, b));
                }
            }
        }
        short.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        short.dedup();
        let mut dead = vec![false; out.triangles.len()];
        let mut touched = vec![false; nv];
        let mut round = 0usize;
        for &(_, a, b) in &short {
            // one collapse a neighbourhood a pass: the lists above stay true for it
            if touched[a as usize] || touched[b as usize] {
                continue;
            }
            // keep the end on more faces; `gone` moves onto `kept`
            let (kept, gone) = if rank[b as usize] > rank[a as usize] { (b, a) } else { (a, b) };
            let ring = |v: u32| {
                let mut r: Vec<u32> = around[v as usize].iter().flat_map(|&t| out.triangles[t as usize]).filter(|&w| w != v).collect();
                r.sort_unstable();
                r.dedup();
                r
            };
            let (rk, rg) = (ring(kept), ring(gone));
            if rk.iter().chain(&rg).any(|&w| touched[w as usize]) {
                continue;
            }
            let both: Vec<u32> = rk.iter().copied().filter(|w| rg.binary_search(w).is_ok()).collect();
            let mut opposite: Vec<u32> = around[gone as usize]
                .iter()
                .map(|&t| out.triangles[t as usize])
                .filter(|tri| tri.contains(&kept))
                .map(|tri| *tri.iter().find(|&&w| w != kept && w != gone).unwrap_or(&kept))
                .collect();
            opposite.sort_unstable();
            if opposite.len() != 2 || both != opposite {
                continue;
            }
            // the surface must stay where it was: no triangle beside the edge may turn by more
            // than 40 degrees or lose its area, and the point that goes must lie within a third
            // of `tol` of the triangles that replace its own
            let lsq = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            let pg = out.positions[gone as usize];
            let mut nearest = f64::INFINITY;
            let turns = around[gone as usize].iter().any(|&t| {
                let tri = out.triangles[t as usize];
                if tri.contains(&kept) {
                    return false;
                }
                let moved = tri.map(|v| out.positions[if v == gone { kept } else { v } as usize]);
                let before = normal(tri.map(|v| out.positions[v as usize]));
                let after = normal(moved);
                let q = fieldcraft_mesh::tet::geometry::closest_on_triangle(pg, moved[0], moved[1], moved[2]);
                nearest = nearest.min(lsq([pg[0] - q[0], pg[1] - q[1], pg[2] - q[2]]).sqrt());
                let longest = (0..3).map(|k| lsq([moved[k][0] - moved[(k + 1) % 3][0], moved[k][1] - moved[(k + 1) % 3][1], moved[k][2] - moved[(k + 1) % 3][2]])).fold(0.0, f64::max);
                let (lb, la) = (lsq(before).sqrt(), lsq(after).sqrt());
                // a triangle that had no area to begin with has no side to keep
                if lb <= 1e-9 * longest {
                    return false;
                }
                la <= 1e-9 * longest || before[0] * after[0] + before[1] * after[1] + before[2] * after[2] < 0.766 * lb * la
            });
            if turns || nearest > tol / 3.0 {
                continue;
            }
            for &t in &around[gone as usize] {
                let tri = &mut out.triangles[t as usize];
                if tri.contains(&kept) {
                    dead[t as usize] = true;
                } else {
                    *tri = tri.map(|v| if v == gone { kept } else { v });
                }
            }
            for &w in rk.iter().chain(&rg) {
                touched[w as usize] = true;
            }
            touched[a as usize] = true;
            touched[b as usize] = true;
            round += 1;
        }
        if round == 0 {
            break;
        }
        collapsed += round;
        let mut k = dead.iter();
        out.triangles.retain(|_| !*k.next().unwrap_or(&false));
        let mut k = dead.iter();
        out.tri_face.retain(|_| !*k.next().unwrap_or(&false));
    }
    let flipped = flip_flat(&mut out, 1e-9);
    (out, collapsed, flipped)
}

/// Where two triangles of one B-rep face lie in one plane (within `flat`), the edge between them
/// is turned to the quadrilateral's other diagonal when that makes the better pair (Delaunay's
/// rule: the angles opposite the edge sum to more than a half turn). The surface does not move.
/// A flat face fanned into needles from one corner becomes one of well-shaped triangles as far
/// as its points allow. Returns how many edges were turned.
fn flip_flat(s: &mut Soup, flat: f64) -> usize {
    type V = [f64; 3];
    let sub = |a: V, b: V| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: V, b: V| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |u: V, v: V| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let len = |a: V| dot(a, a).sqrt();
    // the angle at `at` between the directions to p and q
    let angle = |at: V, p: V, q: V| {
        let (u, v) = (sub(p, at), sub(q, at));
        len(cross(u, v)).atan2(dot(u, v))
    };
    let mut total = 0usize;
    for _ in 0..40 {
        let mut edges: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for (t, tri) in s.triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push(t as u32);
            }
        }
        let mut busy = vec![false; s.triangles.len()];
        let mut round = 0usize;
        let keys: Vec<((u32, u32), Vec<u32>)> = edges.iter().filter(|(_, v)| v.len() == 2).map(|(k, v)| (*k, v.clone())).collect();
        for ((lo, hi), ts) in keys {
            let (t1, t2) = (ts[0] as usize, ts[1] as usize);
            if busy[t1] || busy[t2] || s.tri_face[t1] != s.tri_face[t2] {
                continue;
            }
            // t1 as (a, b, c) with a-b the edge in its own order; t2 has the edge as b-a, and d
            let tri = s.triangles[t1];
            let Some(k) = (0..3).find(|&k| (tri[k] == lo && tri[(k + 1) % 3] == hi) || (tri[k] == hi && tri[(k + 1) % 3] == lo)) else { continue };
            let (a, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let other = s.triangles[t2];
            let Some(&d) = other.iter().find(|&&v| v != a && v != b) else { continue };
            // wound the opposite way along the edge, or the surface is not oriented here: left alone
            if !(0..3).any(|j| other[j] == b && other[(j + 1) % 3] == a) || c == d {
                continue;
            }
            if edges.contains_key(&(c.min(d), c.max(d))) {
                continue;
            }
            let (pa, pb, pc, pd) = (s.positions[a as usize], s.positions[b as usize], s.positions[c as usize], s.positions[d as usize]);
            let (n1, n2) = (cross(sub(pb, pa), sub(pc, pa)), cross(sub(pa, pb), sub(pd, pb)));
            let n = if len(n1) >= len(n2) { n1 } else { n2 };
            let nl = len(n);
            if nl <= 0.0 {
                continue;
            }
            let unit = [n[0] / nl, n[1] / nl, n[2] / nl];
            // one plane: the fourth point lies in the larger triangle's
            let off = if len(n1) >= len(n2) { dot(sub(pd, pa), unit) } else { dot(sub(pc, pa), unit) };
            // truly one plane (a flat B-rep face is, to rounding): nearly-flat neighbours on a curved face are not turned
            if off.abs() > flat * (len(sub(pb, pa)) + len(sub(pc, pa)) + len(sub(pd, pa))) {
                continue;
            }
            if angle(pc, pa, pb) + angle(pd, pa, pb) <= std::f64::consts::PI + 1e-9 {
                continue;
            }
            // the new pair (a, d, c) and (d, b, c) must both face as the old did
            let (m1, m2) = (cross(sub(pd, pa), sub(pc, pa)), cross(sub(pb, pd), sub(pc, pd)));
            if dot(m1, unit) <= 1e-12 * nl || dot(m2, unit) <= 1e-12 * nl {
                continue;
            }
            s.triangles[t1] = [a, d, c];
            s.triangles[t2] = [d, b, c];
            busy[t1] = true;
            busy[t2] = true;
            // the triangles beside them are judged again next pass
            for e in [(a, c), (b, c), (a, d), (b, d)] {
                for &t in edges.get(&(e.0.min(e.1), e.0.max(e.1))).into_iter().flatten() {
                    busy[t as usize] = true;
                }
            }
            round += 1;
        }
        if round == 0 {
            break;
        }
        total += round;
    }
    total
}

/// Takes out triangles with no area whose third corner lies on their long edge, splitting the
/// triangle across that edge at the corner. Returns how many.
fn remove_caps(s: &mut Soup, height: f64) -> usize {
    let pt = |s: &Soup, v: u32| s.positions[v as usize];
    let mut removed = 0usize;
    for _ in 0..10_000 {
        // the next cap: (triangle, long edge a-b, corner c on it)
        let cap = s.triangles.iter().enumerate().find_map(|(t, tri)| {
            let p = tri.map(|v| pt(s, v));
            let e = |i: usize, j: usize| (0..3).map(|k| (p[j][k] - p[i][k]).powi(2)).sum::<f64>();
            let lens = [e(0, 1), e(1, 2), e(2, 0)];
            let k = (0..3).max_by(|&a, &b| lens[a].total_cmp(&lens[b]))?;
            let (a, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let (pa, pb, pc) = (pt(s, a), pt(s, b), pt(s, c));
            let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let area2 = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let l2 = lens[k];
            // no area; or, asked for, thinner than `height` with its corner well inside the edge
            let along = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / l2.max(1e-300);
            let thin = height > 0.0 && area2 <= height * l2.sqrt() && along > 0.02 && along < 0.98;
            (l2 > 0.0 && (area2 <= 1e-12 * l2 || thin)).then_some((t, a, b, c))
        });
        let Some((t, a, b, c)) = cap else { break };
        // the triangle on the other side of a-b
        let other = s.triangles.iter().enumerate().find(|(o, tri)| *o != t && tri.contains(&a) && tri.contains(&b)).map(|(o, _)| o);
        let face = s.tri_face[t];
        s.triangles.swap_remove(t);
        s.tri_face.swap_remove(t);
        removed += 1;
        let Some(mut o) = other else { continue };
        if o == s.triangles.len() {
            o = t; // it was the last, moved into the cap's place
        }
        let tri = s.triangles[o];
        let first = tri.map(|v| if v == b { c } else { v });
        let second = tri.map(|v| if v == a { c } else { v });
        s.triangles[o] = first;
        s.triangles.push(second);
        let f = s.tri_face[o];
        s.tri_face.push(f);
        let _ = face;
    }
    removed
}

/// Takes out pairs of flat faces that lie in one plane facing each other with the same boundary
/// (an internal wall). Returns how many pairs.
fn remove_internal_walls(s: &mut Soup) -> usize {
    remove_coincident_faces(s, 0.0)
}

/// Takes out pairs of faces with the same boundary that lie on each other facing opposite ways:
/// flat ones in one plane; when `curved` > 0, also curved ones whose corners all lie within
/// `curved` of the other's triangles (two tessellations of one surface differ by up to their
/// chords). Returns how many pairs.
fn remove_coincident_faces(s: &mut Soup, curved: f64) -> usize {
    struct Face {
        normal: [f64; 3],
        offset: f64,
        flat: bool,
        boundary: Vec<(u32, u32)>,
    }
    let mut by_face: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (t, &f) in s.tri_face.iter().enumerate() {
        by_face.entry(f).or_default().push(t);
    }
    let tol = s.weld_distance.max(1e-6);
    let faces: BTreeMap<u32, Face> = by_face
        .iter()
        .map(|(&f, tris)| {
            let mut n = [0.0f64; 3];
            let mut normals = Vec::with_capacity(tris.len());
            for &t in tris {
                let [a, b, c] = s.triangles[t].map(|v| s.positions[v as usize]);
                let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                for k in 0..3 {
                    n[k] += x[k];
                }
                normals.push(x);
            }
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let normal = if len > 0.0 { n.map(|c| c / len) } else { n };
            let p0 = s.positions[s.triangles[tris[0]][0] as usize];
            let offset = normal[0] * p0[0] + normal[1] * p0[1] + normal[2] * p0[2];
            let flat = len > 0.0
                && tris.iter().flat_map(|&t| s.triangles[t]).all(|v| {
                    let p = s.positions[v as usize];
                    (normal[0] * p[0] + normal[1] * p[1] + normal[2] * p[2] - offset).abs() <= tol
                });
            let mut count: BTreeMap<(u32, u32), usize> = BTreeMap::new();
            for &t in tris {
                let tri = s.triangles[t];
                for k in 0..3 {
                    let (a, b) = (tri[k], tri[(k + 1) % 3]);
                    *count.entry((a.min(b), a.max(b))).or_default() += 1;
                }
            }
            let boundary: Vec<(u32, u32)> = count.into_iter().filter(|(_, c)| *c == 1).map(|(e, _)| e).collect();
            (f, Face { normal, offset, flat, boundary })
        })
        .collect();
    let mut gone: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut pairs = 0usize;
    // faces with the same boundary are found by it
    let mut by_boundary: BTreeMap<&[(u32, u32)], Vec<u32>> = BTreeMap::new();
    for (f, face) in &faces {
        if (face.flat || curved > 0.0) && !face.boundary.is_empty() {
            by_boundary.entry(face.boundary.as_slice()).or_default().push(*f);
        }
    }
    for group in by_boundary.values() {
        for (i, &f) in group.iter().enumerate() {
            for &g in &group[i + 1..] {
                if gone.contains(&f) || gone.contains(&g) {
                    continue;
                }
                let (a, b) = (&faces[&f], &faces[&g]);
                let dot = a.normal[0] * b.normal[0] + a.normal[1] * b.normal[1] + a.normal[2] * b.normal[2];
                let flat_pair = a.flat && b.flat && dot < -0.9999 && (a.offset + b.offset).abs() <= tol;
                let curved_pair = !flat_pair && curved > 0.0 && !(a.flat && b.flat) && lies_on(s, &by_face[&f], &by_face[&g], curved) && lies_on(s, &by_face[&g], &by_face[&f], curved);
                if flat_pair || curved_pair {
                    gone.insert(f);
                    gone.insert(g);
                    pairs += 1;
                }
            }
        }
    }
    if pairs > 0 {
        let keep: Vec<bool> = s.tri_face.iter().map(|f| !gone.contains(f)).collect();
        let mut k = keep.iter();
        s.triangles.retain(|_| *k.next().unwrap_or(&true));
        let mut k = keep.iter();
        s.tri_face.retain(|_| *k.next().unwrap_or(&true));
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An axis-aligned box, wound to face out.
    fn cube(lo: f64, hi: f64, base: u32) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut p = Vec::new();
        for i in 0..8 {
            p.push([if i & 1 == 0 { lo } else { hi }, if i & 2 == 0 { lo } else { hi }, if i & 4 == 0 { lo } else { hi }]);
        }
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut t = Vec::new();
        for q in quads {
            t.push([q[0] + base, q[1] + base, q[2] + base]);
            t.push([q[0] + base, q[2] + base, q[3] + base]);
        }
        (p, t)
    }

    /// A 10 mm box with a 4 mm void: the void's shell faces in.
    fn hollow() -> Soup {
        let (mut p, mut t) = cube(0.0, 10.0, 0);
        let (p2, t2) = cube(3.0, 7.0, 8);
        p.extend(p2);
        t.extend(t2.into_iter().map(|[a, b, c]| [a, c, b]));
        let n = t.len();
        Soup { positions: p, triangles: t, tri_face: vec![0; n], weld_distance: 1e-6 }
    }

    fn right(s: &Soup) -> bool {
        (volume(s) - (1000.0 - 64.0)).abs() < 1e-9 && s.triangles[..12].iter().zip(&hollow().triangles[..12]).all(|(a, b)| a == b)
    }

    #[test]
    fn a_cap_is_taken_out_and_its_neighbour_split() {
        // a tetrahedron-like closed surface with one face replaced by a cap and two halves:
        // the box's top quad (4 5 7 6) split so a point on its diagonal makes a flat triangle
        let mut s = hollow();
        let mid = s.positions.len() as u32;
        s.positions.push([5.0, 5.0, 10.0]); // on the diagonal 4-7 of the top
        let t = s.triangles.iter().position(|t| *t == [4, 5, 7]).unwrap();
        s.triangles[t] = [4, 5, mid];
        s.triangles.push([5, 7, mid]);
        s.triangles.push([4, mid, 7]); // the cap: no area, mid on its long edge 4-7
        s.tri_face.extend([0, 0]);
        let (out, done) = repair(&s, 0.0).unwrap();
        assert_eq!(done.caps_removed, 1);
        assert!((volume(&out) - (1000.0 - 64.0)).abs() < 1e-9);
        assert_eq!(out.triangles.len(), s.triangles.len());
    }

    #[test]
    fn an_internal_wall_is_taken_out() {
        // two unit cubes end to end, each closed: the shared square appears twice, facing apart
        let (mut p, mut t) = cube(0.0, 1.0, 0);
        let (p2, t2) = cube(0.0, 1.0, 8);
        p.extend(p2.into_iter().map(|q| [q[0] + 1.0, q[1], q[2]]));
        t.extend(t2);
        let n = t.len();
        // face tags: each quad (two triangles) its own face
        let tri_face: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        let (out, done) = repair(&Soup { positions: p, triangles: t, tri_face, weld_distance: 1e-6 }, 0.0).unwrap();
        assert_eq!(done.walls_removed, 1);
        assert_eq!(out.triangles.len(), n - 4);
        assert!((volume(&out) - 2.0).abs() < 1e-12);
    }

    /// A box from `lo` to `hi`, wound to face out, each side its own face (from `face`).
    fn block(lo: [f64; 3], hi: [f64; 3], s: &mut Soup, face: u32) {
        let base = s.positions.len() as u32;
        for i in 0..8 {
            s.positions.push([if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }]);
        }
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        for (k, q) in quads.iter().enumerate() {
            s.triangles.push([q[0] + base, q[1] + base, q[2] + base]);
            s.triangles.push([q[0] + base, q[2] + base, q[3] + base]);
            s.tri_face.extend([face + k as u32; 2]);
        }
    }

    fn bounds_a_volume(s: &Soup) -> bool {
        use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
        BoundarySurface::new(&s.positions, &s.triangles, &s.tri_face, &SurfaceOptions { weld_distance: s.weld_distance, ..SurfaceOptions::default() }).is_ok()
    }

    #[test]
    fn two_blocks_meeting_along_an_edge_are_parted() {
        // material in two diagonally opposite quarters around the line x = y = 1
        let mut s = Soup { weld_distance: 1e-6, ..Soup::default() };
        block([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], &mut s, 0);
        block([1.0, 1.0, 0.0], [2.0, 2.0, 1.0], &mut s, 6);
        assert!(!bounds_a_volume(&s));
        let (out, done) = repair(&s, 0.0).unwrap();
        assert_eq!(done.pinches_parted, 2); // the line's two ends, one copy per side
        assert!(bounds_a_volume(&out), "the parted surface bounds a volume");
        assert!((volume(&out) - 2.0).abs() < 0.03); // the slit takes a sliver off each block
    }

    #[test]
    fn a_block_on_a_bigger_one_loses_the_wall_between() {
        // a 1 mm block standing on the middle of a 2 mm slab: the slab's top and the block's
        // bottom overlap (the block's bottom wholly inside the slab's top), facing each other
        let mut s = Soup { weld_distance: 1e-6, ..Soup::default() };
        block([0.0, 0.0, 0.0], [2.0, 2.0, 1.0], &mut s, 0);
        block([0.5, 0.5, 1.0], [1.5, 1.5, 2.0], &mut s, 6);
        assert!(!bounds_a_volume(&s));
        let (out, done) = repair(&s, 0.0).unwrap();
        assert_eq!(done.walls_removed, 1);
        assert!(bounds_a_volume(&out), "the united surface bounds a volume");
        assert!((volume(&out) - 5.0).abs() < 1e-9);
        // the overlap is gone from both: no triangle left at z = 1 under the block
        let under = out.triangles.iter().filter(|t| {
            let c = t.map(|v| out.positions[v as usize]);
            let m = [0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0);
            (m[2] - 1.0).abs() < 1e-12 && m[0] > 0.5 && m[0] < 1.5 && m[1] > 0.5 && m[1] < 1.5
        });
        assert_eq!(under.count(), 0);
    }

    #[test]
    fn a_good_surface_is_left_alone() {
        let (out, done) = repair(&hollow(), 0.0).unwrap();
        assert!(!done.any());
        assert_eq!(out.triangles, hollow().triangles);
    }

    #[test]
    fn one_backwards_triangle_is_turned_over() {
        let mut s = hollow();
        s.triangles[5].swap(1, 2);
        s.triangles[17].swap(1, 2);
        let (out, done) = repair(&s, 0.0).unwrap();
        assert_eq!(done.flipped, 2);
        assert_eq!(out.triangles, hollow().triangles);
        assert!(right(&out));
    }

    #[test]
    fn a_void_facing_out_is_turned_in() {
        let mut s = hollow();
        for t in &mut s.triangles[12..] {
            t.swap(1, 2);
        }
        let (out, done) = repair(&s, 0.0).unwrap();
        assert_eq!(done.pieces_turned, 1);
        assert_eq!(out.triangles, hollow().triangles);
    }

    #[test]
    fn a_body_inside_out_is_turned_out() {
        let mut s = hollow();
        for t in &mut s.triangles {
            t.swap(1, 2);
        }
        let (out, _) = repair(&s, 0.0).unwrap();
        assert_eq!(out.triangles, hollow().triangles);
        assert!(right(&out));
    }

    #[test]
    fn two_bodies_side_by_side_both_face_out() {
        let (mut p, mut t) = cube(0.0, 1.0, 0);
        let (p2, t2) = cube(2.0, 3.0, 8);
        p.extend(p2);
        t.extend(t2.into_iter().map(|[a, b, c]| [a, c, b]));
        let n = t.len();
        let (out, done) = repair(&Soup { positions: p, triangles: t, tri_face: vec![0; n], weld_distance: 1e-6 }, 0.0).unwrap();
        assert_eq!(done.pieces_turned, 1);
        assert!((volume(&out) - 2.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod condition_tests {
    use super::*;

    /// A unit cube with two points 0.01 apart on one edge: its two faces there fanned into needles.
    fn cube_with_a_needle() -> Soup {
        let positions = vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
            [0.5, 0.0, 0.0], [0.51, 0.0, 0.0],
        ];
        let triangles = vec![
            [3, 2, 1], [3, 1, 9], [3, 9, 8], [3, 8, 0],
            [5, 4, 0], [5, 0, 8], [5, 8, 9], [5, 9, 1],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [4, 5, 6], [4, 6, 7],
        ];
        let tri_face = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
        Soup { positions, triangles, tri_face, weld_distance: 1e-6 }
    }

    fn closed(s: &Soup) -> bool {
        let mut edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for t in &s.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        edges.values().all(|&n| n == 2)
    }

    #[test]
    fn a_needle_is_collapsed_and_the_solid_kept() {
        let s = cube_with_a_needle();
        assert!(closed(&s));
        assert!((volume(&s) - 1.0).abs() < 1e-12);
        let (out, collapsed, _) = condition(&s, 0.05);
        assert_eq!(collapsed, 1);
        assert_eq!(out.triangles.len(), 14);
        assert!(closed(&out));
        assert!((volume(&out) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_surface_with_nothing_short_is_left_alone() {
        let s = cube_with_a_needle();
        let (out, collapsed, _) = condition(&s, 0.001);
        assert_eq!(collapsed, 0);
        assert_eq!(out.triangles.len(), 16);
        assert!((volume(&out) - 1.0).abs() < 1e-12);
    }
}
