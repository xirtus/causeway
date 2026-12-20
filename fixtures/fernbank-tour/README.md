# Fernbank Causeway Tour

Fernbank’s road tour follows five distinct road profiles across one island. The south-coast highway crosses the river on pinned deck support. East Coast Freeway opens from a two-lane approach to four lanes with a recessed shoulder and median. West Foothills Road climbs inland and branches into Redbank Logging Road. The Basalt Ridge singletrack carries a two-wheel ride over its slopes, banks and rollers.

The road profile is cooked against the island’s unmodified heightfield. Terrain grade, horizontal curvature and a road-family cross-section determine the result. Rendering and support use the same indexed triangles. Metric station and offset also locate pavement details, shoulders, drainage and verge placement.

| Reach | Feature to inspect |
| --- | --- |
| South Coast Highway | Crown into curve banking, repaired asphalt, shoulder grooves, deck joints and an owned river-mouth scupper |
| East Coast Freeway | Tapered approach, concrete paving panels, lane and merge markings, median barriers and outer shoulders |
| West Foothills Road | Narrow sloped asphalt, settled repairs, asymmetric cuts and a reed-lined ditch |
| Redbank Logging Road | Compact wheel tracks, a varied center, loose gravel at the margins and bank-to-terrain transitions |
| Basalt Ridge BMX Trail | Short-radius banking, packed singletrack, rollers and two-wheel contact |

![Terrain survey with all five Causeway profiles and both Neptune receivers](gallery/route-map.webp)

[Island overview](gallery/island-tour.webp) · [Highway](gallery/coastal-highway.webp) · [Freeway](gallery/freeway.webp) · [Country road](gallery/country-road.webp) · [Dirt road](gallery/dirt-road.webp) · [BMX trail](gallery/bmx-trail.webp) · [Bridge and outfall](gallery/bridge-outfall.webp) · [Neptune ditch](gallery/neptune-verge.webp)

## Native verification

- The five reaches cover **668 m**. The portable tour rebuilt the four non-bridge reaches from the exported terrain and guide points, including the country-to-dirt junction. Its 382 support probes agreed with the exported triangles within 0.008 mm.
- The **145.9 m** dry and wet bridge replays recorded 3,270 and 4,354 wheel contacts. Independent mesh reconstruction put both runs within 0.001 mm. The separate Alpine ford replay reproduced all 340 contacts.
- The **116.8 m** BMX replay recorded 5,882 wheel contacts over 2,941 fixed input steps. Replaying the input tape reproduced every simulated state.
- The bridge’s fixture-owned Neptune cell took **180 L**, with overflow held in the queue. The foothills ditch received **4 L**, and 48 nearby Flora roots sampled its moisture. Both water budgets closed.
- Causeway passed 43 standalone tests. The native Fernbank host passed 36 tests, including the exact indexed bridge mesh, Flora clearance, Neptune ownership, and the paved drive.

[Native metrics](tour.json) · [Bridge replay metrics](bridge-replay.json) · [Cooked stations](route-stations.csv) · [BMX input tape](bmx-input.csv.gz) · [BMX wheel trace](bmx-wheel-support.csv.gz)

## Rebuild the geometry

Run from the Causeway checkout with Rust 1.95 or later.

```sh
cargo run --locked --example fernbank_tour -- fixtures/fernbank-tour fernbank-tour.obj
cargo run --locked --example fernbank_paved -- fernbank-bridge.obj
cargo test --locked --all-targets
```

The tour example uses the exported native terrain samples and surveyed guides in this fixture. It writes an optional grouped OBJ and checks sampled support against the emitted triangles. The separate bridge example uses the published south-coast survey and a demonstration approach terrain.

## Drive the native island

From the Foreplay checkout with the Causeway tour host integration:

```sh
cargo run --locked -p foreplay-player --bin fernbank_island -- --causeway-tour
cargo run --locked -p foreplay-player --bin fernbank_island -- --causeway-route bmx
cargo run --locked -p foreplay-player --bin fernbank_island -- --causeway-tour-capture ./causeway-captures
```

Use H for the coastal highway and 7 through 0 for freeway, country road, logging road and BMX. On the bicycle, W pedals, A and D steer, S brakes, Shift loads the suspension, and Space hops.

## Water and vegetation

The bridge scupper uses the receiver interface requested in the [Foreplay handoff](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7874822301). The tour also runs a measured rain pulse over the country road’s gutter into a named fixture-owned Neptune cell. The island uses returned water depth and verge moisture to shade the wet road, seed the ditch vegetation response, and retain independent bridge deck and Alpine ford bed support.

Flora places reeds, grass, ferns, shrubs and trees against the cooked verge. Clearances are measured against the roadway so placed plants stay off the travel surface. Fixed seeds give dry and wet observations the same planting layout.
