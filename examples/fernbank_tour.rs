// SPDX-License-Identifier: MPL-2.0

//! Replay the exported Fernbank reach guides on their native terrain samples.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use bevy_math::{Vec2, Vec3};
use causeway::field::HeightField;
use causeway::roads::showcase::{GradeTies, RoadFamily, RoadReach};
use serde::Deserialize;

#[derive(Deserialize)]
struct TerrainSpec {
    width: u32,
    height: u32,
    origin_xz_m: [f32; 2],
    cell_size_m: f32,
}

#[derive(Deserialize)]
struct ReachSpec {
    id: String,
    family: RoadFamily,
    guide_xz_m: Vec<[f32; 2]>,
    start_y_m: Option<f32>,
    end_y_m: Option<f32>,
}

#[derive(Deserialize)]
struct ConnectionSpec {
    through: String,
    branch: String,
}

#[derive(Deserialize)]
struct TourSurvey {
    terrain: TerrainSpec,
    seed: String,
    reaches: Vec<ReachSpec>,
    #[serde(default)]
    connections: Vec<ConnectionSpec>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let fixture = PathBuf::from(
        args.next()
            .ok_or("usage: fernbank_tour <fixture-dir> [out.obj]")?,
    );
    let output_path = args.next();
    if args.next().is_some() {
        return Err("usage: fernbank_tour <fixture-dir> [out.obj]".into());
    }
    let survey: TourSurvey = serde_json::from_slice(&fs::read(fixture.join("tour-survey.json"))?)?;
    let expected_bytes = (survey.terrain.width as usize)
        .checked_mul(survey.terrain.height as usize)
        .and_then(|count| count.checked_mul(size_of::<f32>()))
        .ok_or("terrain dimensions overflow")?;
    let bytes = fs::read(fixture.join("terrain.f32le"))?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "terrain expects {expected_bytes} bytes, got {}",
            bytes.len()
        )
        .into());
    }
    let data: Vec<_> = bytes
        .as_chunks()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    if data.iter().any(|height| !height.is_finite()) {
        return Err("terrain contains a nonfinite sample".into());
    }
    let terrain = HeightField::from_data(
        survey.terrain.width,
        survey.terrain.height,
        Vec2::from_array(survey.terrain.origin_xz_m),
        survey.terrain.cell_size_m,
        data,
    )?;
    let seed = survey.seed.parse::<u64>()?;
    if survey.reaches.is_empty() {
        return Err("tour survey needs at least one reach".into());
    }
    let mut roads = Vec::with_capacity(survey.reaches.len());
    for reach in survey.reaches {
        let guide: Vec<_> = reach.guide_xz_m.into_iter().map(Vec2::from_array).collect();
        let road = RoadReach::cook(
            reach.family,
            &guide,
            &terrain,
            GradeTies {
                start_m: reach.start_y_m,
                end_m: reach.end_y_m,
            },
            seed,
        )
        .map_err(|error| format!("{}: {error}", reach.id))?;
        if roads.iter().any(|(id, _)| *id == reach.id) {
            return Err(format!("duplicate reach ID {}", reach.id).into());
        }
        roads.push((reach.id, road));
    }
    for connection in survey.connections {
        let index_of = |name: &str| {
            roads
                .iter()
                .position(|(id, _)| id == name)
                .ok_or_else(|| format!("missing connected reach {name}"))
        };
        let through = index_of(&connection.through)?;
        let branch = index_of(&connection.branch)?;
        let [(through_id, through_road), (branch_id, branch_road)] = roads
            .get_disjoint_mut([through, branch])
            .map_err(|_| "a reach cannot connect to itself")?;
        RoadReach::connect_branch(through_road, branch_road)
            .map_err(|error| format!("{through_id} to {branch_id}: {error}"))?;
    }

    let mut output = output_path
        .map(File::create)
        .transpose()?
        .map(BufWriter::new);
    if let Some(file) = output.as_mut() {
        writeln!(
            file,
            "# Causeway support cooked from the Fernbank terrain survey"
        )?;
    }
    let mut vertex_base = 1_usize;
    for (id, road) in roads {
        let (probes, error) = verify_support(&road)?;
        let triangle_count = road.triangle_count();
        println!(
            "{id} {:?} {:.2} m, {} vertices, {triangle_count} triangles, {probes} shared-support probes, {:.5} mm maximum error",
            road.family,
            road.length_m(),
            road.vertices.len(),
            error * 1e3,
        );
        if let Some(file) = output.as_mut() {
            append_reach(file, &id, &road, vertex_base)?;
            vertex_base += road.vertices.len();
        }
    }
    if let Some(mut file) = output {
        file.flush()?;
    }
    Ok(())
}

fn verify_support(road: &RoadReach) -> Result<(usize, f32), Box<dyn std::error::Error>> {
    let mut probes = 0;
    let mut maximum_error = 0.0_f32;
    let middle_col = road.columns() / 2;
    for row in (0..road.sections.len() - 1).step_by(23) {
        for col in [middle_col / 2, middle_col, middle_col + middle_col / 2] {
            for triangle in active_triangles(road, row, col) {
                let center = triangle
                    .map(|id| road.vertices[id as usize])
                    .into_iter()
                    .sum::<Vec3>()
                    / 3.0;
                let hit = road
                    .support_at(Vec2::new(center.x, center.z))
                    .ok_or("missing cooked support probe")?;
                probes += 1;
                maximum_error = maximum_error.max((hit.point.y - center.y).abs());
            }
        }
    }
    if probes == 0 {
        return Err("no active mesh support probes".into());
    }
    if maximum_error > 0.001 {
        return Err(format!("shared support differs from its mesh by {maximum_error:.6} m").into());
    }
    Ok((probes, maximum_error))
}

fn append_reach(
    file: &mut impl Write,
    id: &str,
    road: &RoadReach,
    vertex_base: usize,
) -> std::io::Result<()> {
    let label: String = id
        .chars()
        .map(|char| {
            if char.is_ascii_alphanumeric() || matches!(char, '.' | '_' | '-') {
                char
            } else {
                '_'
            }
        })
        .collect();
    writeln!(file, "g {label}")?;
    for vertex in &road.vertices {
        writeln!(file, "v {} {} {}", vertex.x, vertex.y, vertex.z)?;
    }
    for row in 0..road.sections.len() - 1 {
        for col in 0..road.columns() - 1 {
            for [a, b, c] in active_triangles(road, row, col) {
                writeln!(
                    file,
                    "f {} {} {}",
                    vertex_base + a as usize,
                    vertex_base + b as usize,
                    vertex_base + c as usize,
                )?;
            }
        }
    }
    Ok(())
}

fn active_triangles(
    road: &RoadReach,
    row: usize,
    col: usize,
) -> impl Iterator<Item = [u32; 3]> + '_ {
    road.triangles(row, col)
        .into_iter()
        .enumerate()
        .filter_map(move |(index, triangle)| {
            road.supports_triangle(row, col, index).then_some(triangle)
        })
}
