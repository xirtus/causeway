# Causeway

Causeway is a Rust library for building roads that follow terrain and feel the way they look. It grew out of Foreplay's dirt roads and BMX trails, where worn wheel tracks, loose shoulders and drainage shape both the view from the road and what a tire rides over.

## Road cooking

Causeway fits a road spline to a terrain heightfield and cooks the traveled surface and its surroundings from the same profile. The result includes road elevations, cut and fill, shoulders, ditches and roadside placement zones. Surface coordinates are measured in meters along and across the road, so a host can anchor materials and detail to a consistent station.

Use the cooked support triangles for terrain rendering and tire contact. Place vegetation and roadside objects using the cooked zones, slope and moisture. This keeps a shoulder break, rut or drainage cut in the same place across visual and gameplay systems.

## Build and test

Use Rust 1.95 or later. From the repository root, run:

```sh
cargo test --locked --all-targets
cargo run --locked --example cook_corridor
```

The [example](examples/cook_corridor.rs) cooks a seeded gravel corridor on a sloped heightfield. It prints the support mesh size, a contact height and the roadside scatter count.

| API | Use |
| --- | --- |
| `schema` | Validate road, heightfield binding and crossing inputs in metres |
| `roads::authored` | Cook a corridor, a disjoint network or an explicit at-grade T-junction |
| `roads::crossing` | Cook bridge decks and ford grades and query their separate support |
| `roads::surface_state` | Step rainfall and wear, save state, and pass queued runoff to a host receiver |
| `roadside` | Generate verge zones, placement points, furniture and decal anchors |

Foreplay supplies scene commands, rendering and tire integration. Game hosts can use the mesh and height queries directly and provide their own downstream water receiver.

## Fernbank showcase

The [Fernbank Causeway Tour](fixtures/fernbank-tour/README.md) puts a four-lane freeway, coastal highway, country road, logging road and BMX trail on the same island. Cook the surveyed reaches into a grouped OBJ and inspect how the profiles follow the terrain. The [paved proving route](fixtures/fernbank-paved/README.md) includes the bridge support, wheel traces, Alpine ford control and Neptune ledger.

## Paved roads

The [paved-road plan](docs/paved-road-plan.md) starts with a coastal two-lane road and its bridge approach, then adds a town street and a divided highway with a freeway ramp. It carries the lessons from Timber Camp into crowned and banked pavement, repaired asphalt and concrete, raised lane reflectors, shoulder rumble strips, curb drainage and verges. Potholes, speed humps and retained water have distinct roles in the design and get their own wheel-contact and visual checks.

## License

Causeway is licensed under the [Mozilla Public License 2.0](LICENSE). It was extracted from [Foreplay](https://github.com/xirtus/Foreplay).

The initial import uses the Foreplay road worktree at base commit [`91bbef3`](https://github.com/xirtus/Foreplay/commit/91bbef3). The cook and tests came from `foreplay-terrain` (`roads`, `roadside`, and grid helpers). The authored data came from `foreplay-ir::road`. The import also carries the placement and water data shapes from `foreplay-core` and roadside texture encoding from `foreplay-render`. The demo generates its own terrain.
