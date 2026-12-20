// SPDX-License-Identifier: MPL-2.0

//! Print a portable reviewed plan and each compatible Foreplay road_create request.

use causeway::{road_family::RoadFamily, schema::RoadTerrain};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let families = [
        RoadFamily::RuralTwoLane,
        RoadFamily::TownStreet,
        RoadFamily::DividedHighway,
        RoadFamily::Freeway,
        RoadFamily::ConcreteService,
        RoadFamily::CobbledAccess,
    ];
    let points = [[-14.0, 0.0, 0.0], [0.0, 0.0, 1.0], [14.0, 0.0, 1.0]];
    let terrain = RoadTerrain {
        width: 60,
        height: 62,
        origin_xz_m: [-30.0, -31.0],
        cell_size_m: 1.0,
        heights_m: vec![0.0; 60 * 62],
    };
    let mut plans = Vec::new();
    for (index, family) in families.into_iter().enumerate() {
        let plan = family.plan(index as u64 + 1, &points, 42)?;
        let cooked = plan.cook_support(&terrain)?;
        let requests = plan
            .carriageways
            .iter()
            .map(|strip| {
                json!({
                    "support_id": strip.support_id,
                    "owned_cells": cooked.owned_cells(strip.support_id),
                    "marking_probes_xyz_m": strip.markings.iter().map(|&marking| {
                        cooked.marking_point(strip.support_id, marking, 1.0)
                    }).collect::<Vec<_>>(),
                    "method": "foreplay/road_create",
                    "params": {
                        "name": format!("{:?} {:?}", family, strip.support_id.carriageway),
                        "spec": strip.spec,
                        "terrain": terrain
                    }
                })
            })
            .collect::<Vec<_>>();
        plans.push(json!({ "plan": plan, "requests": requests }));
    }
    println!("{}", serde_json::to_string_pretty(&plans)?);
    Ok(())
}
