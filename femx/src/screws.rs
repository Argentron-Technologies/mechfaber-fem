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

//! PARTS HELD TOGETHER BY SCREWS (`"screws"`): a body whose parts are meshed each on its own and joined at
//! the screws, and where `"joins"` says so by glue (crate::glue). `fea` holds them by [`Stiff`] instead.
//!
//! ```json
//! "screws": [{"id": "s1", "parts": ["thigh", "cover"], "at_mm": [..], "axis": [0, 1, 0], "d_mm": 3, "clamp_d_mm": 6.5}]
//! ```
//!
//! `at_mm`: where its axis meets the plane the two parts meet in; `d_mm`: its thread; `clamp_d_mm`:
//! how wide it clamps them there. At each screw the ring between the two diameters moves as one: the
//! mean motion of the first part's ring (three shifts, three turns) is the
//! second's. What that takes - a force and a moment at the screw's point - is an unknown solved for
//! exactly, beside the parts' own free motions, and no spring's stiffness is chosen. Every part has a
//! statically determinate hold of its own, which carries nothing once the screws hold the parts in balance.
//!
//! NOT IN IT, and said in the answer: slip, friction, the faces pressing on each other between the
//! screws (they are free to pass: [`between`] says how far they do), the screws' own stretch.
//! The stress near a ring is the tie's own, and is left out.

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::round_to;
use crate::mesh::TetMesh;
use crate::quad::{self, P};
use crate::spider::Spider;
use crate::vector::{closest_on_triangle, cross, dot, norm, solve_dense, sub, unit};

/// What the answer does not cover, in words.
pub const NOT_COVERED: &str = "the screws are taken to hold without slipping: check each one's sideways force and pull against its preload and friction. Friction and pressure between the parts' faces away from the screws, and the screws' own stretch, are not in it";

/// How far off the screw's point, along its axis, a face still counts as the mating face (mm).
const OFF_PLANE: f64 = 0.05;
/// The least share of the clamped ring that must lie on each part.
const LEAST: f64 = 0.6;

#[derive(Clone, Debug)]
pub struct Screw {
    pub id: String,
    pub parts: [usize; 2],
    pub at: P,
    pub axis: P,
    pub r_in: f64,
    pub r_out: f64,
}

impl Screw {
    /// The element size at its ring.
    fn size(&self) -> f64 {
        ((self.r_out - self.r_in) / 1.5).max(0.25)
    }
    /// How far a point is from the ring it clamps.
    pub fn off_ring(&self, p: P) -> f64 {
        let d = sub(p, self.at);
        let a = dot(d, self.axis);
        let r = norm(sub(d, self.axis.map(|c| c * a)));
        a.hypot((self.r_in - r).max(r - self.r_out).max(0.0))
    }
    /// How near its ring the stress is the tie's own.
    pub fn zone(&self, size: f64) -> f64 {
        (self.r_out - self.r_in).max(1.5 * self.size().min(size))
    }
}

/// Whether the job's parts are held by screws, and so meshed apart.
pub fn asked(j: &Value) -> bool {
    j.get("screws").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
}

pub fn parse(j: &Value, parts: &[String]) -> Result<Vec<Screw>, String> {
    let list = match j.get("screws") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(a)) => a,
        Some(_) => return Err("screws: a list is expected".into()),
    };
    let mut out: Vec<Screw> = Vec::new();
    for (i, v) in list.iter().enumerate() {
        let id = v.get("id").and_then(Value::as_str).map(String::from).unwrap_or(format!("screw{i}"));
        let bad = |why: &str| format!("screw '{id}': {why}");
        if out.iter().any(|s| s.id == id) {
            return Err(bad("two screws have this id"));
        }
        let three = |k: &str| {
            v.get(k).and_then(Value::as_array).filter(|a| a.len() == 3).and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>()).filter(|a| a.iter().all(|x| x.is_finite())).map(|a| [a[0], a[1], a[2]])
        };
        let at = three("at_mm").ok_or_else(|| bad("give at_mm, where its axis meets the plane the parts meet in"))?;
        let axis = three("axis").filter(|a| norm(*a) > 1e-9).map(unit).ok_or_else(|| bad("give its axis"))?;
        let pos = |k: &str| v.get(k).and_then(Value::as_f64).filter(|x| *x > 0.0 && x.is_finite()).ok_or_else(|| bad(&format!("give {k}, above zero")));
        let (d, clamp) = (pos("d_mm")?, pos("clamp_d_mm")?);
        if clamp < 1.2 * d {
            return Err(bad(&format!("it clamps a ring {clamp} mm wide round a {d} mm thread: clamp_d_mm is the outer diameter of what it presses together at the mating plane")));
        }
        let names: Vec<&str> = v.get("parts").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let [a, b] = names[..] else { return Err(bad("give the two parts it joins")) };
        let find = |n: &str| parts.iter().position(|p| p == n).ok_or_else(|| bad(&format!("the body has no part '{n}' (it has {parts:?})")));
        let pair = [find(a)?, find(b)?];
        if pair[0] == pair[1] {
            return Err(bad("it joins a part to itself"));
        }
        out.push(Screw { id, parts: pair, at, axis, r_in: 0.5 * d, r_out: 0.5 * clamp });
    }
    Ok(out)
}

/// Every part must hang on the first by some chain of screws and bonds.
pub fn chained(list: &[Screw], joins: &[crate::glue::Join], parts: &[String]) -> Result<(), String> {
    let group = crate::glue::groups(parts.len(), crate::glue::bonds(joins).chain(list.iter().map(|s| s.parts)));
    match (0..parts.len()).find(|&p| group[p] != group[0]) {
        Some(p) => Err(format!("part '{}' is not held by any chain of screws or bonds to '{}': give the screws, or a join, that hold it", parts[p], parts[0])),
        None => Ok(()),
    }
}

/// Every screw whose ring does not lie on both its parts, told off the surfaces as given: before the
/// mesh, and all of them at once. (The mesh's own rings are read again, by the same rule: [`ring`].)
pub fn before_mesh(list: &[Screw], names: &[String], surfaces: &[crate::surface::FeaSurface]) -> Result<(), String> {
    const RINGS: usize = 24;
    const ROUND: usize = 96;
    let bad: Vec<String> = list
        .par_iter()
        .flat_map_iter(|s| s.parts.map(|p| (s, p)))
        .filter_map(|(s, p)| {
            let f = surfaces.get(p)?;
            let e = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into_iter().min_by(|a, b| dot(*a, s.axis).abs().total_cmp(&dot(*b, s.axis).abs()))?;
            let u = unit(cross(s.axis, e));
            let v = cross(s.axis, u);
            // the flat triangles in its plane, in the plane's own two directions
            let flat: Vec<[[f64; 2]; 3]> = f
                .triangles
                .iter()
                .filter_map(|t| {
                    let d = t.map(|k| sub(f.positions[k as usize], s.at));
                    let q = d.map(|d| [dot(d, u), dot(d, v)]);
                    let away = (0..2).any(|k| q.iter().all(|q| q[k] > s.r_out) || q.iter().all(|q| q[k] < -s.r_out));
                    (!away && d.iter().all(|d| dot(*d, s.axis).abs() <= OFF_PLANE)).then_some(q)
                })
                .collect();
            let on = |x: [f64; 2]| {
                flat.iter().any(|t| {
                    let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (x[1] - a[1]) - (b[1] - a[1]) * (x[0] - a[0]);
                    let w = [side(t[0], t[1]), side(t[1], t[2]), side(t[2], t[0])];
                    w.iter().all(|w| *w >= 0.0) || w.iter().all(|w| *w <= 0.0)
                })
            };
            // places of equal area each
            let hits = (0..RINGS * ROUND)
                .filter(|i| {
                    let part = ((i / ROUND) as f64 + 0.5) / RINGS as f64;
                    let r = (s.r_in * s.r_in + part * (s.r_out * s.r_out - s.r_in * s.r_in)).sqrt();
                    let (sn, cs) = (((i % ROUND) as f64 + 0.5) * 2.0 * std::f64::consts::PI / ROUND as f64).sin_cos();
                    on([r * cs, r * sn])
                })
                .count();
            let share = hits as f64 / (RINGS * ROUND) as f64;
            // (a hair's leave: the mesh's own reading decides at the limit)
            (share < LEAST - 0.01).then(|| off(s, &names[p], share))
        })
        .collect();
    if bad.is_empty() { Ok(()) } else { Err(bad.join("; ")) }
}

fn off(s: &Screw, name: &str, share: f64) -> String {
    format!(
        "screw '{}': {} of the ring it clamps ({} to {} mm across, round {:?}) lies on a flat face of part '{name}', {:.0}% is the least: both parts must have a face in that plane there. Check at_mm (a point of the plane the parts meet in), axis and clamp_d_mm",
        s.id,
        if share > 0.0 { format!("only {:.0}%", 100.0 * share) } else { "nothing".into() },
        2.0 * s.r_in,
        2.0 * s.r_out,
        s.at.map(|c| round_to(c, 2)),
        100.0 * LEAST
    )
}

/// Where the mesh is refined for them: centre, radius, size.
pub fn sizes(j: &Value) -> Vec<(P, f64, f64)> {
    let names: Vec<String> = j.get("parts").and_then(Value::as_array).map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
    parse(j, &names).unwrap_or_default().iter().map(|s| (s.at, 1.2 * s.r_out, s.size())).collect()
}

/// A point of a face: where, its area, the boundary face and the shape values there.
pub type Point = (P, f64, usize, [f64; 6]);

pub struct Ring {
    pub pts: Vec<Point>,
    /// The share of the clamped ring that lies on the part.
    pub share: f64,
    /// Out of the part.
    pub normal: P,
}

/// The screw's clamped ring on part `p`: the part of its mating face between the two diameters, cut out
/// of the mesh's faces wherever their edges run.
pub fn ring(s: &Screw, p: usize, name: &str, m: &TetMesh, part_of: &(dyn Fn(usize) -> usize + Sync)) -> Result<Ring, String> {
    let step = (s.r_out - s.r_in) / 12.0;
    let radial = |q: P| {
        let d = sub(q, s.at);
        let a = dot(d, s.axis);
        (norm(sub(d, s.axis.map(|c| c * a))), a)
    };
    let found: Vec<(Vec<Point>, P)> = (0..m.bfaces.len())
        .into_par_iter()
        .filter_map(|f| {
            let xf: [P; 6] = m.bfaces[f].map(|k| m.x[k as usize]);
            let mid = [0, 1, 2].map(|k| (xf[0][k] + xf[1][k] + xf[2][k]) / 3.0);
            let reach = (0..3).map(|k| norm(sub(xf[k], mid))).fold(0.0, f64::max);
            if norm(sub(mid, s.at)) > s.r_out + reach || part_of(f) != p || xf[..3].iter().any(|q| radial(*q).1.abs() > OFF_PLANE) {
                return None;
            }
            let nn = cross(sub(xf[1], xf[0]), sub(xf[2], xf[0]));
            if dot(unit(nn), s.axis).abs() < 0.99 {
                return None;
            }
            let edge = (0..3).map(|k| norm(sub(xf[k], xf[(k + 1) % 3]))).fold(0.0, f64::max);
            let k = ((edge / step).ceil() as usize).clamp(1, 64);
            let w = 1.0 / (k * k) as f64;
            let mut pts = Vec::new();
            for i in 0..k {
                for jx in 0..k - i {
                    // the small triangle standing at (i, j), and the one hanging beside it
                    for (di, dj) in [(1.0 / 3.0, 1.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0)] {
                        let (a, b) = ((i as f64 + di) / k as f64, (jx as f64 + dj) / k as f64);
                        if a + b >= 1.0 {
                            continue;
                        }
                        let (sh, q, a2) = quad::tri6_at(&xf, [1.0 - a - b, a, b]);
                        let r = radial(q).0;
                        if r >= s.r_in && r <= s.r_out {
                            pts.push((q, 0.5 * a2 * w, f, sh));
                        }
                    }
                }
            }
            (!pts.is_empty()).then_some((pts, nn))
        })
        .collect();
    let mut normal = [0.0; 3];
    for (_, nn) in &found {
        (0..3).for_each(|k| normal[k] += nn[k]);
    }
    let pts: Vec<Point> = found.into_iter().flat_map(|f| f.0).collect();
    let area: f64 = pts.iter().map(|q| q.1).sum();
    let share = area / (std::f64::consts::PI * (s.r_out * s.r_out - s.r_in * s.r_in));
    if share < LEAST {
        return Err(off(s, name, share));
    }
    Ok(Ring { pts, share, normal: unit(normal) })
}

// ------------------------------------------------------------------ the ties

/// A sparse column.
pub type Column = Vec<(u32, f64)>;

fn along(c: &Column, v: &[f64]) -> f64 {
    c.iter().map(|&(d, w)| w * v[d as usize]).sum()
}

fn add(c: &Column, k: f64, v: &mut [f64]) {
    c.iter().for_each(|&(d, w)| v[d as usize] += k * w);
}

/// The ties of a body's screws: six columns a screw - a unit force along x, y, z and a unit moment
/// about them at its point, on the first part's ring and, turned round, on the second's.
pub struct Ties {
    pub cols: Vec<Column>,
    /// The rigid motions of every part, or parts bonded into one, but the first: six each.
    rigid: Vec<Column>,
}

impl Ties {
    /// `group`: each part's, by the lowest part in it (crate::glue::groups): what bonds make one moves as one.
    pub fn new(cols: Vec<Column>, x: &[P], node_part: &[u16], group: &[usize]) -> Ties {
        let mut rigid = Vec::new();
        for p in (1..group.len()).filter(|&p| group[p] == p) {
            let mine: Vec<usize> = (0..x.len()).filter(|&k| group[node_part[k] as usize] == p).collect();
            let c = [0, 1, 2].map(|q| mine.iter().map(|&k| x[k][q]).sum::<f64>() / mine.len().max(1) as f64);
            for q in 0..3 {
                rigid.push(mine.iter().map(|&k| ((3 * k + q) as u32, 1.0)).collect());
            }
            for q in 0..3 {
                rigid.push(
                    mine.iter()
                        .flat_map(|&k| {
                            let r = sub(x[k], c);
                            let t = [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]][q];
                            (0..3).map(move |a| ((3 * k + a) as u32, t[a]))
                        })
                        .collect(),
                );
            }
        }
        Ties { cols, rigid }
    }

    /// Join the parts: `u` holds the answers to the loads `f` with every part on its own hold, `ub` those
    /// to the ties' own columns. Each answer becomes the joined body's, each load takes in what the
    /// ties put on the parts, and that is returned: six numbers a screw for every load.
    pub fn close(&self, u: &mut [f64], ub: &[f64], f: &mut [f64], n: usize) -> Result<Vec<Vec<f64>>, String> {
        let (m, r) = (self.cols.len(), self.rigid.len());
        let t = m + r;
        // [ F  G' ] [ties   ]   [ -B' u ]      F = B' u_B: how the held parts give under the ties
        // [ G  0  ] [motions] = [ -R' f ]      G = R' B: what the ties put on each part as a whole
        let mut a = vec![0.0; t * t];
        for i in 0..m {
            for k in 0..m {
                a[i * t + k] = 0.5 * (along(&self.cols[i], &ub[k * n..(k + 1) * n]) + along(&self.cols[k], &ub[i * n..(i + 1) * n]));
            }
        }
        let mut dense = vec![0.0; n];
        for k in 0..m {
            add(&self.cols[k], 1.0, &mut dense);
            for i in 0..r {
                let g = along(&self.rigid[i], &dense);
                a[(m + i) * t + k] = g;
                a[k * t + m + i] = g;
            }
            self.cols[k].iter().for_each(|&(d, _)| dense[d as usize] = 0.0);
        }
        // forces and moments, shifts and turns: brought to one size
        let mut s = vec![1.0; t];
        for i in 0..m {
            s[i] = 1.0 / a[i * t + i].max(1e-300).sqrt();
        }
        for i in m..t {
            s[i] = 1.0 / (0..m).map(|k| (a[i * t + k] * s[k]).powi(2)).sum::<f64>().sqrt().max(1e-300);
        }
        for i in 0..t {
            for k in 0..t {
                a[i * t + k] *= s[i] * s[k];
            }
        }
        u.par_chunks_mut(n)
            .zip(f.par_chunks_mut(n))
            .map(|(u, f)| {
                let b: Vec<f64> = self.cols.iter().map(|c| -along(c, u)).chain(self.rigid.iter().map(|c| -along(c, f))).zip(&s).map(|(v, s)| v * s).collect();
                let mut w = b.clone();
                let single = || "the screws do not hold the parts: two of them are at one place, or nearly".to_string();
                if !solve_dense(&mut a.clone(), &mut w, t) {
                    return Err(single());
                }
                // once more on what is left over
                let mut left: Vec<f64> = (0..t).map(|i| b[i] - (0..t).map(|k| a[i * t + k] * w[k]).sum::<f64>()).collect();
                if !solve_dense(&mut a.clone(), &mut left, t) || w.iter().any(|v| !v.is_finite()) {
                    return Err(single());
                }
                w.iter_mut().zip(&left).zip(&s).for_each(|((w, l), s)| *w = (*w + l) * s);
                for (k, w) in w[..m].iter().enumerate() {
                    u.iter_mut().zip(&ub[k * n..(k + 1) * n]).for_each(|(u, v)| *u += w * v);
                    add(&self.cols[k], *w, f);
                }
                for (c, w) in self.rigid.iter().zip(&w[m..]) {
                    add(c, *w, u);
                }
                w.truncate(m);
                Ok(w)
            })
            .collect()
    }

    /// How far the two rings of a tie still part, at most, of how far the answer moves at all.
    pub fn parted(&self, u: &[f64]) -> f64 {
        let most = u.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
        self.cols.chunks(6).flat_map(|c| &c[..3]).map(|c| along(c, u).abs()).fold(0.0, f64::max) / most
    }
}

/// The joined body's answers by a matrix that needs no hold (K + s M): the solve, and what the ties
/// then take back.
pub struct Joined<'a> {
    ties: &'a Ties,
    z: Vec<f64>,
    s: Vec<f64>,
    n: usize,
}

impl<'a> Joined<'a> {
    pub fn new(ties: &'a Ties, n: usize, solve: &dyn Fn(&mut [f64], usize)) -> Joined<'a> {
        let m = ties.cols.len();
        let mut z = vec![0.0; n * m];
        for (c, z) in ties.cols.iter().zip(z.chunks_mut(n)) {
            add(c, 1.0, z);
        }
        solve(&mut z, m);
        let s = (0..m * m).map(|i| along(&ties.cols[i / m], &z[(i % m) * n..(i % m + 1) * n])).collect();
        Joined { ties, z, s, n }
    }

    /// Take out of each column of `y`, already solved, what parts the ties.
    pub fn close(&self, y: &mut [f64]) {
        let m = self.ties.cols.len();
        y.par_chunks_mut(self.n).for_each(|y| {
            let mut w: Vec<f64> = self.ties.cols.iter().map(|c| along(c, y)).collect();
            solve_dense(&mut self.s.clone(), &mut w, m);
            for (w, z) in w.iter().zip(self.z.chunks(self.n)) {
                y.iter_mut().zip(z).for_each(|(y, z)| *y -= w * z);
            }
        });
    }

    /// The ties' forces behind a residual they account for: r = B w.
    pub fn forces(&self, r: &[f64]) -> Vec<f64> {
        let mut w: Vec<f64> = self.z.chunks(self.n).map(|z| z.iter().zip(r).map(|(a, b)| a * b).sum()).collect();
        solve_dense(&mut self.s.clone(), &mut w, self.ties.cols.len());
        w
    }
}

/// The screws that hold the parts together: each one's ring on both, and what a unit force and moment
/// between them put on the nodes. `on`: a boundary face's part.
pub fn columns(list: &[Screw], parts: &[String], m: &TetMesh, on: &(dyn Fn(usize) -> usize + Sync)) -> Result<(Vec<[Ring; 2]>, Vec<Column>), String> {
    let n = 3 * m.x.len();
    let mut rings: Vec<[Ring; 2]> = Vec::new();
    let mut cols: Vec<Column> = Vec::new();
    for s in list {
        let [a, b] = [0, 1].map(|k| ring(s, s.parts[k], &parts[s.parts[k]], m, on));
        let two = [a?, b?];
        if dot(two[0].normal, two[1].normal) > -0.9 {
            return Err(format!("screw '{}': the faces of '{}' and '{}' at its point do not face each other: at_mm is a point of the plane they meet in", s.id, parts[s.parts[0]], parts[s.parts[1]]));
        }
        let who = format!("screw '{}'", s.id);
        let sp = [0, 1].map(|k| Spider::over(two[k].pts.clone()));
        for comp in 0..6 {
            let mut b = vec![0.0; n];
            for (sp, way) in sp.iter().zip([1.0, -1.0]) {
                let one = |first: usize| std::array::from_fn(|k| if k + first == comp { way } else { 0.0 });
                sp.load(&who, s.at, one(0), one(3), m, &mut b)?;
            }
            cols.push((0..n).filter(|&d| b[d] != 0.0).map(|d| (d as u32, b[d])).collect());
        }
        rings.push(two);
    }
    Ok((rings, cols))
}

/// What a screw carries, as it is checked: the pull that opens the joint (N; below zero: it is pressed
/// shut), the force along the plane, the moment that tilts it and the one about its axis (N.mm).
struct Load {
    pull: f64,
    sideways: f64,
    bending: f64,
    twist: f64,
}

fn split(axis: P, w: &[f64]) -> Load {
    let across = |v: P| {
        let a = dot(v, axis);
        norm(std::array::from_fn(|k| v[k] - a * axis[k]))
    };
    let (f, m) = ([w[0], w[1], w[2]], [w[3], w[4], w[5]]);
    Load { pull: dot(f, axis), sideways: across(f), bending: across(m), twist: dot(m, axis) }
}

/// What the second part puts on the first at each screw, as it is reported: `w` holds six numbers a screw.
pub fn told(list: &[Screw], parts: &[String], axes: &[P], w: &[f64]) -> Vec<Value> {
    list.iter()
        .zip(axes)
        .zip(w.chunks(6))
        .map(|((s, ax), w)| {
            let l = split(*ax, w);
            json!({"id": s.id, "parts": s.parts.map(|p| &parts[p]), "at_mm": crate::v3(s.at, 3), "axis": crate::v3(*ax, 6), "pull_n": round_to(l.pull, 3), "sideways_n": round_to(l.sideways, 3),
                   "bending_nmm": round_to(l.bending, 3), "twist_nmm": round_to(l.twist, 3), "force_n": crate::v3([w[0], w[1], w[2]], 3), "moment_nmm": crate::v3([w[3], w[4], w[5]], 3)})
        })
        .collect()
}

/// The same ties as a stiffness, for a body that supports hold: each of a screw's six motions held by a spring
/// ten thousand times as stiff as the material round it, whose give is that much less than the ring's own.
pub struct Stiff {
    cols: Vec<Column>,
    k: Vec<f64>,
}

impl Stiff {
    pub fn new(list: &[Screw], cols: Vec<Column>, e: f64) -> Stiff {
        let k = list.iter().flat_map(|s| [e * s.r_out, e * s.r_out.powi(3)].into_iter().flat_map(|k| [1e4 * k; 3])).collect();
        Stiff { cols, k }
    }

    /// The nodes each screw couples.
    pub fn cliques(&self) -> Vec<Vec<u32>> {
        self.cols
            .chunks(6)
            .map(|c| {
                let mut nodes: Vec<u32> = c.iter().flatten().map(|(d, _)| d / 3).collect();
                nodes.sort_unstable();
                nodes.dedup();
                nodes
            })
            .collect()
    }

    pub fn add(&self, k: &mut crate::assembly::LowerCsc, fixed: &[bool], mut held: Option<crate::assembly::Pushed>) {
        for ((c, s), nodes) in self.cols.chunks(6).zip(self.k.chunks(6)).zip(self.cliques()) {
            let nd = 3 * nodes.len();
            let mut dense = vec![0.0; 6 * nd];
            for (q, c) in c.iter().enumerate() {
                for &(d, w) in c {
                    let at = nodes.binary_search(&(d / 3)).unwrap_or(0);
                    dense[q * nd + 3 * at + d as usize % 3] = w;
                }
            }
            let ke: Vec<f64> = (0..nd * nd).into_par_iter().map(|i| (0..6).map(|q| s[q] * dense[q * nd + i / nd] * dense[q * nd + i % nd]).sum()).collect();
            k.scatter_held(&nodes, &ke, fixed, &mut held);
        }
    }

    /// What the second part puts on the first at each screw: six numbers a screw.
    pub fn forces(&self, u: &[f64]) -> Vec<f64> {
        self.cols.iter().zip(&self.k).map(|(c, k)| -k * along(c, u)).collect()
    }
}

// ------------------------------------------------------------------ the faces between the screws

/// How far the parts' touching faces pass through each other, and part, in one answer: they are free
/// to do both. `near`: how far a point is from a part's surface.
pub fn between(screws: &[Screw], parts: &[String], m: &TetMesh, part_of: &(dyn Fn(usize) -> usize + Sync), near: &(dyn Fn(P, usize) -> f64 + Sync), tol: f64, u: &[f64]) -> Vec<Value> {
    let mut pairs: Vec<[usize; 2]> = screws.iter().map(|s| s.parts).collect();
    pairs.sort_unstable();
    pairs.dedup();
    let corners = |f: usize| [0, 1, 2].map(|k| m.x[m.bfaces[f][k] as usize]);
    let centre = |f: usize| {
        let c = corners(f);
        [0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0)
    };
    let normal = |f: usize| {
        let c = corners(f);
        unit(cross(sub(c[1], c[0]), sub(c[2], c[0])))
    };
    let moves = |f: usize, l: [f64; 3]| {
        let sh = quad::tri6_at(&m.bfaces[f].map(|k| m.x[k as usize]), l).0;
        [0, 1, 2].map(|k| (0..6).map(|a| sh[a] * u[3 * m.bfaces[f][a] as usize + k]).sum::<f64>())
    };
    pairs
        .iter()
        .map(|&[a, b]| {
            let touching = |own: usize, other: usize| -> Vec<usize> { (0..m.bfaces.len()).into_par_iter().filter(|&f| part_of(f) == own && near(centre(f), other) <= tol).collect() };
            let (fa, fb) = (touching(a, b), touching(b, a));
            // the second part's faces in cells as wide as the widest of them
            let wide = fb.iter().map(|&f| { let c = corners(f); (0..3).map(|k| norm(sub(c[k], c[(k + 1) % 3]))).fold(0.0, f64::max) }).fold(1e-6, f64::max);
            let cell = |p: P| p.map(|c| (c / wide).floor() as i64);
            let mut bins: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
            fb.iter().for_each(|&f| bins.entry(cell(centre(f))).or_default().push(f));
            let read: Vec<(f64, P)> = fa
                .par_iter()
                .flat_map_iter(|&f| {
                    let na = normal(f);
                    let (c, bins) = (corners(f), &bins);
                    [[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]].into_iter().filter_map(move |l| {
                        let p = [0, 1, 2].map(|k| l[0] * c[0][k] + l[1] * c[1][k] + l[2] * c[2][k]);
                        let q = cell(p);
                        let mut best: Option<(f64, usize, P)> = None;
                        for i in 0..27i64 {
                            for &g in bins.get(&[q[0] + i / 9 - 1, q[1] + i / 3 % 3 - 1, q[2] + i % 3 - 1]).into_iter().flatten() {
                                let t = corners(g);
                                let on = closest_on_triangle(p, t[0], t[1], t[2]);
                                let d = norm(sub(p, on));
                                if d <= tol && best.is_none_or(|b| d < b.0) && dot(normal(g), na) < -0.9 {
                                    best = Some((d, g, on));
                                }
                            }
                        }
                        let (_, g, on) = best?;
                        let t = corners(g);
                        let nn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                        let part = |i: usize| dot(cross(sub(t[(i + 1) % 3], on), sub(t[(i + 2) % 3], on)), nn) / dot(nn, nn);
                        let (ua, ub) = (moves(f, l), moves(g, [part(0), part(1), part(2)]));
                        Some((dot(sub(ua, ub), na), p))
                    })
                })
                .collect();
            let top = |sign: f64| read.iter().filter(|r| sign * r.0 > 0.0).max_by(|p, q| (sign * p.0).total_cmp(&(sign * q.0)));
            let (into, apart) = (top(1.0), top(-1.0));
            let at = |r: Option<&(f64, P)>| r.map(|r| r.1.map(|c| round_to(c, 2)));
            json!({"parts": [parts[a], parts[b]], "places_read": read.len(),
                   "overlap_mm": round_to(into.map_or(0.0, |r| r.0), 6), "overlap_at_mm": at(into),
                   "opening_mm": round_to(apart.map_or(0.0, |r| -r.0), 6), "opening_at_mm": at(apart)})
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two() -> Vec<String> {
        vec!["a".into(), "b".into()]
    }

    #[test]
    fn what_is_missing_or_wrong_is_refused() {
        let screw = |v: Value| parse(&json!({"screws": [v]}), &two());
        let good = json!({"id": "s", "parts": ["a", "b"], "at_mm": [0, 0, 0], "axis": [0, 0, 2], "d_mm": 3, "clamp_d_mm": 6});
        assert_eq!(screw(good.clone()).unwrap()[0].axis, [0.0, 0.0, 1.0]);
        for (key, v, says) in [
            ("parts", json!(["a", "c"]), "no part 'c'"),
            ("parts", json!(["a", "a"]), "to itself"),
            ("axis", json!([0, 0, 0]), "axis"),
            ("d_mm", json!(0), "d_mm"),
            ("clamp_d_mm", json!(3), "clamps a ring"),
        ] {
            let mut bad = good.clone();
            bad[key] = v;
            assert!(screw(bad).unwrap_err().contains(says), "{key}");
        }
        let three = vec!["a".to_string(), "b".into(), "loose".into()];
        let one = parse(&json!({"screws": [good]}), &three).unwrap();
        assert!(chained(&one, &[], &three).unwrap_err().contains("'loose' is not held"));
        // (a bond holds it as a screw does; a word that it is free does not)
        for (how, holds) in [("bonded", true), ("free", false)] {
            let joins = crate::glue::parse(&json!({"joins": [{"parts": ["loose", "b"], "how": how}]}), &three).unwrap();
            assert_eq!(chained(&one, &joins, &three).is_ok(), holds);
        }
    }
}
