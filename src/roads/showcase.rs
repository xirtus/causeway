// SPDX-License-Identifier: MPL-2.0

//! Terrain-conforming reaches for the Fernbank road-family showcase.
//!
//! Guide points establish the route. The upstream terrain supplies the grade
//! targets and tie-ins. Every point on a reach has metric station and offset
//! coordinates on the same triangles used by the renderer and wheels.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::corridor::{RoadCorridorStyle, RoadEdge, RoadMaterial};
use super::support::triangle_indices;
use super::{RoadSpline, RoadWidthProfile, refit_road_elevation};
use crate::field::HeightField;
use crate::noise::{fold_seed_u64, hash2_unit};

const MAX_VERTICES: usize = 350_000;
const TILE_M: f32 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadFamily {
    Freeway,
    Highway,
    Country,
    Dirt,
    Bmx,
}

#[derive(Clone, Copy, Debug)]
pub struct ReachProfile {
    pub half_width_m: f32,
    pub verge_m: f32,
    pub pitch_m: f32,
    pub max_grade: f32,
    pub crossfall: f32,
    pub max_bank: f32,
    pub style: RoadCorridorStyle,
}

impl RoadFamily {
    pub const fn profile(self) -> ReachProfile {
        use RoadFamily::*;
        match self {
            Freeway => ReachProfile {
                half_width_m: 9.5,
                verge_m: 4.0,
                pitch_m: 0.50,
                max_grade: 0.065,
                crossfall: 0.021,
                max_bank: 0.065,
                style: RoadCorridorStyle::WEATHERED_CONCRETE,
            },
            Highway => ReachProfile {
                half_width_m: 4.5,
                verge_m: 4.2,
                pitch_m: 0.42,
                max_grade: 0.085,
                crossfall: 0.023,
                max_bank: 0.076,
                style: RoadCorridorStyle::ASPHALT_ROAD,
            },
            Country => ReachProfile {
                half_width_m: 3.25,
                verge_m: 3.6,
                pitch_m: 0.34,
                max_grade: 0.12,
                crossfall: 0.027,
                max_bank: 0.10,
                style: RoadCorridorStyle {
                    edges: [RoadEdge::RaisedBank, RoadEdge::AngledDitch],
                    ..RoadCorridorStyle::ASPHALT_ROAD
                },
            },
            Dirt => ReachProfile {
                half_width_m: 2.45,
                verge_m: 3.1,
                pitch_m: 0.22,
                max_grade: 0.17,
                crossfall: 0.028,
                max_bank: 0.13,
                style: RoadCorridorStyle {
                    material: RoadMaterial::Dirt,
                    wheel_offset_m: 0.79,
                    ..RoadCorridorStyle::LOGGING_ROAD
                },
            },
            Bmx => ReachProfile {
                half_width_m: 1.07,
                verge_m: 1.7,
                pitch_m: 0.15,
                max_grade: 0.24,
                crossfall: 0.032,
                max_bank: 0.23,
                style: RoadCorridorStyle::FOREST_TRAIL,
            },
        }
    }
}

/// Required approach heights at the first and last surveyed points.
#[derive(Clone, Copy, Debug, Default)]
pub struct GradeTies {
    pub start_m: Option<f32>,
    pub end_m: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ReachSection {
    pub station_m: f32,
    pub center: Vec3,
    pub tangent: Vec2,
    pub crossfall: f32,
    pub bank: f32,
    pub paved_half_width_m: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ReachHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
    pub station_m: f32,
    pub offset_m: f32,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ReachError {
    #[error("road guides must contain 2–128 finite, distinct points inside the heightfield")]
    InvalidGuide,
    #[error("road grade ties must be finite")]
    InvalidTie,
    #[error("road geometry exceeds the reach vertex budget")]
    VertexBudget,
    #[error("road terrain must provide finite height samples")]
    InvalidTerrain,
    #[error("a branch must start at an interior through-road lane edge and leave at an angle")]
    InvalidJunction,
}

#[derive(Clone, Debug)]
pub struct RoadReach {
    pub family: RoadFamily,
    pub sections: Vec<ReachSection>,
    pub vertices: Vec<Vec3>,
    offsets: Vec<f32>,
    strips: BTreeMap<[i32; 2], Vec<usize>>,
    bounds_y: [f32; 2],
    clipped: BTreeSet<[usize; 3]>,
}

fn smoothstep(t: f32) -> f32 {
    let v = t.clamp(0.0, 1.0);
    v * v * (3.0 - 2.0 * v)
}

fn chart_bounds(p: Vec2) -> [i32; 2] {
    [(p.x / TILE_M).floor() as i32, (p.y / TILE_M).floor() as i32]
}

impl RoadReach {
    pub fn cook(
        family: RoadFamily,
        guide: &[Vec2],
        terrain: &HeightField,
        ties: GradeTies,
        seed: u64,
    ) -> Result<Self, ReachError> {
        if !(2..=128).contains(&guide.len())
            || guide.iter().any(|p| {
                !p.is_finite()
                    || !p.cmpge(terrain.bounds_min).all()
                    || !p.cmple(terrain.bounds_max()).all()
            })
            || guide
                .windows(2)
                .any(|pair| pair[0].distance_squared(pair[1]) < 0.25)
        {
            return Err(ReachError::InvalidGuide);
        }
        if [ties.start_m, ties.end_m]
            .into_iter()
            .flatten()
            .any(|tie| !tie.is_finite())
        {
            return Err(ReachError::InvalidTie);
        }

        let profile = family.profile();
        let spline = RoadSpline::new(
            guide.to_vec(),
            RoadWidthProfile {
                roadway_half_width: profile.half_width_m,
                shoulder_width: profile.style.shoulder_m,
                ..Default::default()
            },
        );
        let fitted = refit_road_elevation(&spline, terrain, profile.max_grade, 0.027);
        let samples = spline.sample_c2(profile.pitch_m);
        let [Some(first), Some(last)] = [fitted.stations.first(), fitted.stations.last()] else {
            return Err(ReachError::InvalidGuide);
        };

        let edge = profile.half_width_m;
        let apron = edge + profile.verge_m;
        let inner = (edge / profile.pitch_m).ceil() as usize;
        let outer = (profile.verge_m / profile.pitch_m.max(0.35)).ceil() as usize;
        let mut positive: Vec<_> = (1..=inner)
            .map(|i| edge * (i as f32 / inner as f32))
            .chain((1..=outer).map(|i| edge + profile.verge_m * (i as f32 / outer as f32)))
            .collect();
        if family == RoadFamily::Freeway {
            positive.extend([0.80, 1.30, 4.85, 8.30]);
            positive.sort_by(f32::total_cmp);
            positive.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        }
        let offsets: Vec<_> = positive
            .iter()
            .rev()
            .map(|x| -*x)
            .chain([0.0])
            .chain(positive.iter().copied())
            .collect();
        if samples.len().saturating_mul(offsets.len()) > MAX_VERTICES {
            return Err(ReachError::VertexBudget);
        }
        let length = samples.last().ok_or(ReachError::InvalidGuide)?.arc_length;
        let lift = if family == RoadFamily::Bmx {
            0.07
        } else {
            0.045
        };
        let start_adjust = ties.start_m.map_or(0.0, |y| y - first.elevation - lift);
        let end_adjust = ties.end_m.map_or(0.0, |y| y - last.elevation - lift);
        let mut vertices = Vec::with_capacity(samples.len() * offsets.len());
        let mut sections = Vec::with_capacity(samples.len());
        let mut fitted_index = 0;
        let seed = fold_seed_u64(seed);

        for sample in samples {
            let station = sample.arc_length;
            let fitted_station = if length > 0.0 {
                station / length * fitted.total_length
            } else {
                0.0
            };
            while fitted_index + 2 < fitted.stations.len()
                && fitted.stations[fitted_index + 1].arc_length < fitted_station
            {
                fitted_index += 1;
            }
            let a = fitted.stations[fitted_index];
            let b = fitted.stations[fitted_index + 1];
            let blend =
                ((fitted_station - a.arc_length) / (b.arc_length - a.arc_length)).clamp(0.0, 1.0);
            let start_blend = 1.0 - smoothstep(station / (length * 0.34).clamp(5.0, 35.0));
            let end_blend = 1.0 - smoothstep((length - station) / (length * 0.34).clamp(5.0, 35.0));
            let tie = start_adjust * start_blend + end_adjust * end_blend;
            let transition = smoothstep(station.min(length - station) / 5.5);
            let bank =
                (sample.curvature * -4.0).clamp(-profile.max_bank, profile.max_bank) * transition;
            let curvature_mix = smoothstep(bank.abs() / profile.max_bank);
            let crossfall = profile.crossfall * (1.0 - 0.74 * curvature_mix) * transition;
            let length_m = b.arc_length - a.arc_length;
            let secant = (b.elevation - a.elevation) / length_m;
            let sign = secant.signum();
            let monotone = |grade: f32| (grade * sign).clamp(0.0, secant.abs() * 1.5) * sign;
            let t2 = blend * blend;
            let t3 = t2 * blend;
            let height = a.elevation * (2.0 * t3 - 3.0 * t2 + 1.0)
                + b.elevation * (-2.0 * t3 + 3.0 * t2)
                + length_m
                    * (monotone(a.grade) * (t3 - 2.0 * t2 + blend) + monotone(b.grade) * (t3 - t2));
            let center_y = height + lift + tie;
            let paved_half_width_m = if family == RoadFamily::Freeway {
                4.5 + (edge - 4.5) * smoothstep(station.min(length - station) / 21.0)
            } else {
                edge
            };
            if !center_y.is_finite() {
                return Err(ReachError::InvalidTerrain);
            }
            sections.push(ReachSection {
                station_m: station,
                center: Vec3::new(sample.position.x, center_y, sample.position.y),
                tangent: sample.tangent,
                crossfall,
                bank,
                paved_half_width_m,
            });
            let right = Vec2::new(sample.tangent.y, -sample.tangent.x);
            for &offset in &offsets {
                let xz = sample.position + right * offset;
                let ground = terrain.sample_bilinear(xz);
                if !ground.is_finite() {
                    return Err(ReachError::InvalidTerrain);
                }
                let absolute = offset.abs();
                let road_offset = offset.clamp(-paved_half_width_m, paved_half_width_m);
                let road_abs = road_offset.abs();
                let profile_sample =
                    profile
                        .style
                        .cross_section(station, offset, paved_half_width_m);
                let crown = -crossfall * road_abs * (0.68 + 0.32 * road_abs / paved_half_width_m);
                let relief = center_relief(family, station, road_offset, seed) * transition;
                let median = if family == RoadFamily::Freeway {
                    0.19 * (1.0 - smoothstep((absolute - 0.68) / 0.63))
                        * smoothstep((paved_half_width_m - 5.7) / 1.4)
                } else {
                    0.0
                };
                let pavement = center_y + crown + bank * road_offset + median + relief;
                let apron_slope = (absolute - paved_half_width_m).max(0.0);
                let blend = smoothstep(apron_slope / (apron - paved_half_width_m));
                let graded = pavement + profile_sample.relief_m * transition
                    - (apron_slope * 0.055).min(0.42);
                let y = graded + (ground - graded) * blend;
                vertices.push(Vec3::new(xz.x, y, xz.y));
            }
        }

        let mut strips: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();
        let cols = offsets.len();
        for row in 0..sections.len() - 1 {
            let bounds = &vertices[row * cols..(row + 2) * cols];
            let (mut low, mut high) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
            for point in bounds {
                low = low.min(point.xz());
                high = high.max(point.xz());
            }
            let lo = chart_bounds(low);
            let hi = chart_bounds(high);
            for z in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    strips.entry([x, z]).or_default().push(row);
                }
            }
        }
        let bounds_y = vertices
            .iter()
            .fold([f32::INFINITY, f32::NEG_INFINITY], |[a, b], v| {
                [a.min(v.y), b.max(v.y)]
            });
        Ok(Self {
            family,
            sections,
            vertices,
            offsets,
            strips,
            bounds_y,
            clipped: BTreeSet::new(),
        })
    }

    /// Tie a branch into the edge of a through road. The through lanes keep
    /// priority and the branch lanes replace the crossed through-road apron.
    /// The ownership mask drives mesh indices and contact queries together.
    pub fn connect_branch(through: &mut Self, branch: &mut Self) -> Result<(), ReachError> {
        let start = branch.sections.first().ok_or(ReachError::InvalidJunction)?;
        let join = start.center.xz();
        let hit = through
            .support_at(join)
            .ok_or(ReachError::InvalidJunction)?;
        let width = through.width_at(hit.station_m);
        let row = through
            .sections
            .partition_point(|r| r.station_m < hit.station_m)
            .min(through.sections.len() - 1);
        if hit.station_m < 1.0
            || through.length_m() - hit.station_m < 1.0
            || (hit.offset_m.abs() - width).abs() > 0.85
            || (start.center.y - hit.point.y).abs() > 0.08
            || start.tangent.dot(through.sections[row].tangent).abs() > 0.84
        {
            return Err(ReachError::InvalidJunction);
        }
        let branch_profile = branch.family.profile();
        let through_profile = through.family.profile();
        let radius = branch_profile.half_width_m
            + branch_profile.verge_m
            + through_profile.half_width_m
            + through_profile.verge_m
            + 2.0;
        through.clip_overlap(branch, join, radius, true);
        branch.clip_overlap(through, join, radius, false);
        Ok(())
    }

    fn width_at(&self, station_m: f32) -> f32 {
        let index = self
            .sections
            .partition_point(|section| section.station_m < station_m)
            .clamp(1, self.sections.len() - 1);
        let [a, b] = [self.sections[index - 1], self.sections[index]];
        let weight = ((station_m - a.station_m) / (b.station_m - a.station_m)).clamp(0.0, 1.0);
        a.paved_half_width_m + (b.paved_half_width_m - a.paved_half_width_m) * weight
    }

    fn clip_overlap(&mut self, owner: &Self, join: Vec2, radius: f32, apron_only: bool) {
        let columns = self.columns();
        let mut covered = vec![false; self.vertices.len()];
        for (index, vertex) in self.vertices.iter_mut().enumerate() {
            let point = vertex.xz();
            let row = index / columns;
            let col = index % columns;
            let own_edge = self.sections[row].paved_half_width_m;
            if point.distance_squared(join) > radius * radius
                || (apron_only && self.offsets[col].abs() <= own_edge + 0.025)
            {
                continue;
            }
            if let Some(hit) = owner.support_at(point) {
                let distance = hit.offset_m.abs() - owner.width_at(hit.station_m);
                if distance < 0.26 {
                    let weight = 1.0 - smoothstep((distance + 0.03) / 0.29);
                    let lower = (hit.point.y - 0.028).min(vertex.y);
                    vertex.y += (lower - vertex.y) * weight;
                    covered[index] = distance < -0.045;
                }
            }
        }
        for row in 0..self.sections.len() - 1 {
            for col in 0..columns - 1 {
                for (side, triangle) in self.triangles(row, col).into_iter().enumerate() {
                    if triangle.into_iter().all(|i| covered[i as usize]) {
                        self.clipped.insert([row, col, side]);
                    }
                }
            }
        }
        self.bounds_y = self
            .vertices
            .iter()
            .fold([f32::INFINITY, f32::NEG_INFINITY], |[a, b], v| {
                [a.min(v.y), b.max(v.y)]
            });
    }

    pub fn supports_triangle(&self, row: usize, col: usize, side: usize) -> bool {
        !self.clipped.contains(&[row, col, side])
    }

    pub fn triangle_count(&self) -> usize {
        (self.sections.len() - 1) * (self.columns() - 1) * 2 - self.clipped.len()
    }

    pub fn columns(&self) -> usize {
        self.offsets.len()
    }

    pub fn offset(&self, col: usize) -> f32 {
        self.offsets[col]
    }

    pub fn length_m(&self) -> f32 {
        self.sections.last().map_or(0.0, |row| row.station_m)
    }

    pub fn triangles(&self, row: usize, col: usize) -> [[u32; 3]; 2] {
        let stride = self.columns() as u32;
        let a = row as u32 * stride + col as u32;
        let indices = triangle_indices([a, a + 1, a + stride, a + stride + 1]);
        [
            [indices[0], indices[1], indices[2]],
            [indices[3], indices[4], indices[5]],
        ]
    }

    pub fn support_at(&self, point: Vec2) -> Option<ReachHit> {
        self.raycast(
            Vec3::new(point.x, self.bounds_y[1] + 1.0, point.y),
            Vec3::new(point.x, self.bounds_y[0] - 1.0, point.y),
        )
    }

    pub fn raycast(&self, from: Vec3, to: Vec3) -> Option<ReachHit> {
        if !from.is_finite()
            || !to.is_finite()
            || from.y.max(to.y) < self.bounds_y[0]
            || from.y.min(to.y) > self.bounds_y[1]
        {
            return None;
        }
        let lo = chart_bounds(from.xz().min(to.xz()));
        let hi = chart_bounds(from.xz().max(to.xz()));
        if hi[0].saturating_sub(lo[0]) > 16 || hi[1].saturating_sub(lo[1]) > 16 {
            return None;
        }
        let direction = to - from;
        let mut best: Option<ReachHit> = None;
        for z in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let Some(rows) = self.strips.get(&[x, z]) else {
                    continue;
                };
                for &row in rows {
                    for col in 0..self.columns() - 1 {
                        for (side, ids) in self.triangles(row, col).into_iter().enumerate() {
                            if !self.supports_triangle(row, col, side) {
                                continue;
                            }
                            let [a, b, c] = ids.map(|id| self.vertices[id as usize]);
                            let min = a.min(b).min(c);
                            let max = a.max(b).max(c);
                            if from.min(to).cmpgt(max).any() || from.max(to).cmplt(min).any() {
                                continue;
                            }
                            let ab = b - a;
                            let ac = c - a;
                            let p = direction.cross(ac);
                            let det = ab.dot(p);
                            if det.abs() < 1e-7 {
                                continue;
                            }
                            let delta = from - a;
                            let u = delta.dot(p) / det;
                            let q = delta.cross(ab);
                            let v = direction.dot(q) / det;
                            let fraction = ac.dot(q) / det;
                            if u < -1e-5
                                || v < -1e-5
                                || u + v > 1.00001
                                || !(0.0..=1.0).contains(&fraction)
                                || best.is_some_and(|hit| hit.fraction <= fraction)
                            {
                                continue;
                            }
                            let [a_uv, b_uv, c_uv] = ids.map(|id| {
                                let i = id as usize;
                                Vec2::new(
                                    self.offset(i % self.columns()),
                                    self.sections[i / self.columns()].station_m,
                                )
                            });
                            let uv = a_uv + (b_uv - a_uv) * u + (c_uv - a_uv) * v;
                            let normal = ab.cross(ac).normalize_or_zero();
                            best = Some(ReachHit {
                                point: from + direction * fraction,
                                normal: if normal.y < 0.0 { -normal } else { normal },
                                fraction,
                                station_m: uv.y,
                                offset_m: uv.x,
                            });
                        }
                    }
                }
            }
        }
        best
    }
}

fn center_relief(family: RoadFamily, station: f32, offset: f32, seed: u32) -> f32 {
    let local = hash2_unit((station / 8.0).floor() as i32, 11, seed);
    let gauss = |s, t, sx: f32, sy: f32| -> f32 {
        let along: f32 = station - s;
        let across: f32 = offset - t;
        (-(along / sx).powi(2) - (across / sy).powi(2)).exp()
    };
    match family {
        RoadFamily::Freeway => -0.006 * (-(station.rem_euclid(16.0) - 8.0).powi(2) / 0.14).exp(),
        RoadFamily::Highway => -0.021 * gauss(22.5, 1.68, 2.6, 0.68),
        RoadFamily::Country => {
            -0.031 * gauss(22.5, 1.18, 2.8, 0.75) - 0.039 * gauss(47.0, -1.84, 1.6, 0.50)
                + 0.012 * gauss(82.0, 0.2, 3.0, 1.4)
        }
        RoadFamily::Dirt => {
            let center = (-offset.powi(2) / 0.39).exp();
            center * (0.042 * (station * 0.73).sin() + 0.026 * (station * 0.19).cos())
                + 0.012 * (0.65 + 0.35 * local) * (station * 4.0 + offset * 3.9).sin()
        }
        RoadFamily::Bmx => {
            let roller = (station.rem_euclid(12.5) - 7.5) / 1.45;
            (0.22 + local * 0.09) * (-roller.powi(2)).exp() * (1.0 - 0.32 * offset.abs())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_families_fit_curved_slopes_and_query_exported_triangles() {
        let mut terrain = HeightField::new(105, 105, Vec2::splat(-52.0), 1.0).unwrap();
        for z in 0..terrain.height {
            for x in 0..terrain.width {
                let p = terrain.cell_world_pos(x, z);
                terrain.set(x, z, p.x * 0.06 + p.y * 0.04 + 0.9 * (p.y * 0.1).sin());
            }
        }
        let guide = [
            Vec2::new(-35.0, -32.0),
            Vec2::new(-14.0, -19.0),
            Vec2::new(9.0, -8.0),
            Vec2::new(28.0, 11.0),
            Vec2::new(36.0, 33.0),
        ];
        for family in [
            RoadFamily::Freeway,
            RoadFamily::Highway,
            RoadFamily::Country,
            RoadFamily::Dirt,
            RoadFamily::Bmx,
        ] {
            let reach =
                RoadReach::cook(family, &guide, &terrain, GradeTies::default(), 601).unwrap();
            assert!(reach.length_m() > 90.0);
            assert!(
                reach
                    .sections
                    .iter()
                    .any(|section| section.bank.abs() > 0.015)
            );
            assert!(
                reach.sections[reach.sections.len() - 1].center.y - reach.sections[0].center.y
                    > 2.0
            );
            for row in (1..reach.sections.len() - 1).step_by(17) {
                for &triangle in &reach.triangles(row, reach.columns() / 2 + 1) {
                    let center = triangle
                        .into_iter()
                        .map(|i| reach.vertices[i as usize])
                        .sum::<Vec3>()
                        / 3.0;
                    let support = reach.support_at(center.xz()).unwrap();
                    assert!(
                        (support.point.y - center.y).abs() < 0.001,
                        "{family:?} row {row}"
                    );
                    assert!(support.normal.y > 0.7);
                }
            }
        }
    }

    #[test]
    fn freeway_blends_into_both_approach_widths_and_elevations() {
        let terrain = HeightField::new(161, 61, Vec2::new(-80.0, -30.0), 1.0).unwrap();
        let reach = RoadReach::cook(
            RoadFamily::Freeway,
            &[Vec2::new(-62.0, -5.0), Vec2::ZERO, Vec2::new(62.0, 5.0)],
            &terrain,
            GradeTies {
                start_m: Some(0.5),
                end_m: Some(0.75),
            },
            7,
        )
        .unwrap();
        let end = reach.sections.last().unwrap();
        assert!((reach.sections[0].center.y - 0.5).abs() < 1e-6);
        assert!((end.center.y - 0.75).abs() < 1e-6);
        assert_eq!(reach.sections[0].paved_half_width_m, 4.5);
        assert_eq!(end.paved_half_width_m, 4.5);
        assert_eq!(
            reach.sections[reach.sections.len() / 2].paved_half_width_m,
            9.5
        );
    }
    #[test]
    fn branch_leaves_pavement_ownership_and_replaces_apron_with_shared_triangles() {
        let terrain = HeightField::new(97, 97, Vec2::splat(-48.0), 1.0).unwrap();
        let mut through = RoadReach::cook(
            RoadFamily::Country,
            &[Vec2::new(0.0, -38.0), Vec2::ZERO, Vec2::new(0.0, 38.0)],
            &terrain,
            GradeTies::default(),
            7,
        )
        .unwrap();
        let initial = through.support_at(Vec2::new(-3.05, 0.0)).unwrap();
        let mut branch = RoadReach::cook(
            RoadFamily::Dirt,
            &[
                initial.point.xz(),
                Vec2::new(-14.0, 0.0),
                Vec2::new(-28.0, -3.0),
            ],
            &terrain,
            GradeTies {
                start_m: Some(initial.point.y),
                end_m: None,
            },
            11,
        )
        .unwrap();
        let counts = [through.triangle_count(), branch.triangle_count()];
        RoadReach::connect_branch(&mut through, &mut branch).unwrap();
        assert!(through.triangle_count() < counts[0]);
        assert!(branch.triangle_count() < counts[1]);
        let lane = through.support_at(initial.point.xz()).unwrap();
        assert!((lane.point.y - initial.point.y).abs() < 0.00001);
        assert!(
            branch
                .support_at(initial.point.xz())
                .is_none_or(|under| under.point.y <= lane.point.y)
        );
        assert!(branch.support_at(Vec2::new(-5.0, 0.0)).is_some());
    }
}
