// SPDX-License-Identifier: MPL-2.0

use bevy_math::Vec2;
use causeway::roads::authored::cook_bound_network;
use causeway::schema::{RoadSpec, RoadTerrain};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let terrain = RoadTerrain {
        width: 65,
        height: 49,
        origin_xz_m: [-32.0, -24.0],
        cell_size_m: 1.0,
        heights_m: (0..49)
            .flat_map(|z| (0..65).map(move |x| 0.015 * x as f32 + 0.035 * z as f32))
            .collect(),
    };
    let road = RoadSpec {
        points_m: vec![[-22.0, 0.0, -5.0], [0.0, 0.0, 0.0], [22.0, 0.0, 7.0]],
        seed: 601,
        ..RoadSpec::default()
    };
    let network = cook_bound_network(&terrain, &[road])?;
    let mesh = network.surface_mesh();
    let center = network.sample_height(Vec2::ZERO).ok_or("outside terrain")?;
    println!("Cooked {} refined cells", network.patches.len());
    println!(
        "Shared support mesh has {} triangles",
        mesh.triangle_indices.len() / 3
    );
    println!("Center support height is {center:.3} m");
    println!(
        "Roadside scatter has {} points",
        network.ecology.scatter_points.len()
    );
    Ok(())
}
