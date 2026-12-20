# BMX singletrack

A terrain-bound dirt corridor can carry an optional metric BMX profile. The route uses the same fitted spline and shared indexed terrain mesh as other Causeway roads. A bicycle reads the triangulated ground under each wheel.

| Field | Default | Effect |
| --- | ---: | --- |
| `spacing_m` | 9.00 m | Nominal repeat distance along the spline |
| `roller_height_m` | 0.34 m | Maximum rise on a straight, gradual section |
| `dip_depth_m` | 0.15 m | Maximum depth of a diagonal grade reversal |
| `berm_height_m` | 0.34 m | Maximum additional height at the outside of a turn |

The compact roller and dip functions decay to zero with two continuous derivatives. Features fade at endpoint pins. The base slope limits the extra grade from each longitudinal feature. Curvature suppresses the roller train through bends and determines which edge receives the berm. The berm rises progressively across the tread. Rain still drains through the normal signed roadside corridor. The base tile remains the source for the shoulder and apron ties.

Use `suggest_bmx_route` to fit a candidate between two XZ pins. Its input can include protected terrain-grid vertices from a stream, cliff, or other corridor. The anisotropic planner prices the grade and buffered protection. The function runs a second check against the refined cook so a spline overshoot or fallback cannot claim protected cells. It returns a draft to be reviewed and inserted by the host. If there is no fitting candidate, adjust the pins or author intermediate control points. Host networking, hydrological simulation, and bicycle controls are separate from this crate.

Run `cargo test --offline --locked` to check direction-dependent berms, positive and negative longitudinal relief, endpoint ties, dry hillside routing, and rejection when a protected swale blocks the route.
