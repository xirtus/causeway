// SPDX-License-Identifier: MPL-2.0

//! Cook the exported Fernbank survey against a demonstration terrain and,
//! optionally, export the same indexed support used by the height query.

use std::fs::File;
use std::io::{BufWriter, Write};

use bevy_math::{Vec2, Vec3};
use causeway::roads::paved::{PavedLayer, PavedProfile, PavedRoad, PavedSurvey};
use serde::Deserialize;

#[derive(Deserialize)]
struct SurveyFile {
    centerline_xyz_m: Vec<[f32; 3]>,
    deck_knots: [usize; 2],
    start_tangent_xz: [f32; 2],
    end_tangent_xz: [f32; 2],
    half_width_m: f32,
    datum_lift_m: f32,
    support_ids_in_drive_order: [String; 3],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: SurveyFile =
        serde_json::from_str(include_str!("../fixtures/fernbank-paved/survey.json"))?;
    let knots: Vec<_> = fixture
        .centerline_xyz_m
        .into_iter()
        .map(Vec3::from_array)
        .collect();
    let [first, last] = fixture.deck_knots;
    let road = PavedRoad::cook(
        PavedSurvey {
            knots: &knots,
            deck_knots: first..last,
            start_tangent: Vec2::from_array(fixture.start_tangent_xz),
            end_tangent: Vec2::from_array(fixture.end_tangent_xz),
        },
        PavedProfile::fernbank(fixture.half_width_m, fixture.datum_lift_m),
        |point| 2.0 + point.x * 0.001,
    )?;
    let bridge_hit = road
        .support_at(Vec2::new(-18.0, -195.0))
        .ok_or("missing bridge support")?;
    assert_eq!(bridge_hit.id, PavedLayer::BridgeDeck);
    println!(
        "Shared Fernbank support has {} stations and {} vertices",
        road.sections.len(),
        road.vertices.len()
    );
    println!(
        "Bridge support at {:.3} m over the mouth",
        bridge_hit.point.y
    );
    if let Some(path) = std::env::args_os().nth(1) {
        let mut output = BufWriter::new(File::create(path)?);
        writeln!(
            output,
            "# Fernbank survey with demonstration terrain beside the asphalt"
        )?;
        for p in &road.vertices {
            writeln!(output, "v {} {} {}", p.x, p.y, p.z)?;
        }
        let mut current = None;
        for row in 0..road.sections.len() - 1 {
            let layer = road.strip_layer(row);
            if Some(layer) != current {
                let index = match layer {
                    PavedLayer::WestApproach => 0,
                    PavedLayer::BridgeDeck => 1,
                    PavedLayer::EastApproach => 2,
                };
                writeln!(output, "g {}", fixture.support_ids_in_drive_order[index])?;
                current = Some(layer);
            }
            for col in 0..road.columns() - 1 {
                if road.supports_cell(row, col) {
                    for [a, b, c] in road.triangles(row, col) {
                        writeln!(output, "f {} {} {}", a + 1, b + 1, c + 1)?;
                    }
                }
            }
        }
        output.flush()?;
    }
    Ok(())
}
