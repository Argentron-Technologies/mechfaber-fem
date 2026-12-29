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

//! Parting a pinch: material touching material only along a line or at a point.
//!
//! Where two corners of material meet edge to edge (a boss of one radius ending on a plane where a
//! bore of the same radius begins, seen on a wrist part: the boss's rim and the bore's rim are one
//! arc), the arc's edges are shared by four triangles and its points by two separate fans, and the
//! surface bounds no volume mesh. Line contact carries no load in a continuum (a mesh joined there
//! is joined by a hinge of element edges whose stiffness depends on the mesh), so the pinch is
//! parted:
//!
//! 1. Around an edge with 2k triangles, ordered by angle about the edge, consecutive triangles
//!    that face away from each other close a wedge of material; each such pair is one sheet.
//! 2. Around each point, its triangles form fans (joined across edges with two triangles, or a
//!    pair of step 1); a point with more than one fan becomes one point per fan.
//! 3. Each copy moves a small distance into its own fan's material (against the fan's mean
//!    normal), so the sheets no longer touch: a slit of that width replaces the line contact.
//!
//! The caller checks the parted surface bounds a volume, and its volume.

use std::collections::BTreeMap;

use crate::join::Soup;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 { a.map(|c| c / l) } else { a }
}

fn find(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i];
    }
    i
}

/// Parts the pinches of `s` (consistently wound, facing out); `gap` is how far each side moves
/// into its material. Returns how many points were split.
pub fn part_pinches(s: &mut Soup, gap: f64) -> usize {
    let n = s.triangles.len();
    let normal = |s: &Soup, t: usize| {
        let [a, b, c] = s.triangles[t].map(|v| s.positions[v as usize]);
        cross(sub(b, a), sub(c, a))
    };
    let mut edges: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (t, tri) in s.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(t);
        }
    }
    if edges.values().all(|ts| ts.len() == 2) {
        // no non-manifold edge; a point pinch alone is still looked for below
    }
    // triangle pairs that are joined across an edge (corner by corner below)
    let mut joined: BTreeMap<(u32, u32), Vec<(usize, usize)>> = BTreeMap::new();
    for (&(a, b), ts) in &edges {
        if ts.len() == 2 {
            joined.entry((a, b)).or_default().push((ts[0], ts[1]));
            continue;
        }
        if ts.len() % 2 != 0 || ts.len() < 4 {
            continue;
        }
        let (pa, pb) = (s.positions[a as usize], s.positions[b as usize]);
        let e = unit(sub(pb, pa));
        let r = {
            let h = if e[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            unit(cross(e, h))
        };
        let r2 = cross(e, r);
        // each triangle: its angle about the edge, and its outward normal
        let mut around: Vec<(f64, usize, [f64; 3], [f64; 3])> = ts
            .iter()
            .map(|&t| {
                let c = s.triangles[t].into_iter().find(|&v| v != a && v != b).unwrap_or(a);
                let w = sub(s.positions[c as usize], pa);
                let w = sub(w, e.map(|x| x * dot(w, e)));
                (dot(w, r2).atan2(dot(w, r)), t, unit(w), normal(s, t))
            })
            .collect();
        around.sort_by(|x, y| x.0.total_cmp(&y.0));
        let m = around.len();
        // find the start: a triangle whose material lies toward the next one
        let toward_next = |i: usize| dot(around[i].3, cross(e, around[i].2)) < 0.0;
        let closes = |i: usize| toward_next(i);
        let Some(first) = (0..m).find(|&i| closes(i)) else { continue };
        let mut pairs = Vec::new();
        let mut ok = true;
        for k in 0..m / 2 {
            let i = (first + 2 * k) % m;
            let j = (i + 1) % m;
            if !closes(i) || closes(j) {
                ok = false;
                break;
            }
            pairs.push((around[i].1, around[j].1));
        }
        if ok {
            joined.entry((a, b)).or_default().extend(pairs);
        }
    }
    // fans around each point: union-find of its triangles, joined across its edges
    let mut at: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (t, tri) in s.triangles.iter().enumerate() {
        for &v in tri {
            at.entry(v).or_default().push(t);
        }
    }
    let mut split = 0usize;
    let mut moves: Vec<(usize, u32, [f64; 3])> = Vec::new(); // (triangle, old point, new position)
    for (&v, tris) in &at {
        let idx: BTreeMap<usize, usize> = tris.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let mut parent: Vec<usize> = (0..tris.len()).collect();
        for &t in tris {
            for &w in &s.triangles[t] {
                if w == v {
                    continue;
                }
                if let Some(ps) = joined.get(&(v.min(w), v.max(w))) {
                    for &(x, y) in ps {
                        if let (Some(&i), Some(&j)) = (idx.get(&x), idx.get(&y)) {
                            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                            parent[ri] = rj;
                        }
                    }
                }
            }
        }
        let mut fans: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..tris.len() {
            let r = find(&mut parent, i);
            fans.entry(r).or_default().push(tris[i]);
        }
        if fans.len() < 2 {
            continue;
        }
        split += 1;
        let p = s.positions[v as usize];
        for fan in fans.values() {
            let mut nn = [0.0; 3];
            for &t in fan {
                let x = unit(normal(s, t));
                for k in 0..3 {
                    nn[k] += x[k];
                }
            }
            let inward = unit(nn).map(|c| -c);
            let q = [p[0] + gap * inward[0], p[1] + gap * inward[1], p[2] + gap * inward[2]];
            for &t in fan {
                moves.push((t, v, q));
            }
        }
    }
    if split == 0 {
        return 0;
    }
    // one new point per (point, fan); triangles renumbered
    let mut made: BTreeMap<(u32, [u64; 3]), u32> = BTreeMap::new();
    for (t, v, q) in moves {
        let id = *made.entry((v, q.map(f64::to_bits))).or_insert_with(|| {
            s.positions.push(q);
            (s.positions.len() - 1) as u32
        });
        for c in s.triangles[t].iter_mut() {
            if *c == v {
                *c = id;
            }
        }
    }
    let _ = n;
    split
}
