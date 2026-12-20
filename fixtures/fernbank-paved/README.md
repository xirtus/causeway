# Fernbank paved proving route

This is the measured Foreplay fixture for the two-lane south coast approach.
It runs from the west bend, across the river-mouth bridge and onto the far
approach. The car is the mounted RainGame 601 assembly. The Alpine Lake ford
is a separate regression control with its own bed identity.

![The RainGame 601 approaching the west abutment on a native Foreplay capture](drive-dry.png)

| Measurement | Dry | Wet |
| --- | ---: | ---: |
| Driven length | 145.9 m | 145.9 m |
| Wheel contacts | 3,273 | 4,353 |
| Maximum independent mesh error | 0.00072 mm | 0.00069 mm |

The road mesh uses exact shared triangles for drawing and vehicle raycasts.
Approach and deck ownership switches on pinned rows. The bridge deck does
not replace the river bed or the water query below. The dry trace reproduced
byte for byte with an independent cook. The sampled shoal returned 340
contacts with its own support ID. An additional native cook applied the
recoverable hillside recipe and current coastal Flora. It changed 9,163
terrain samples by up to 0.573 m and preserved the full dry wheel trace. The
saved recipe also reopened in the native island with the full road and
water protection check enabled.

[Reloadable coastal weathering recipe](coastal-weathering.fscn) ·
[Measured height changes](coastal-height-delta.png)

![Fernbank south river-mouth bridge from the downstream bank](bridge-outfall.png)

The deck drains to the named south river-mouth receiver at XZ (−18, −200) m,
cell [2, 2] on its Neptune grid. The stress pulse applied 3,692 L over the
deck. The bounded receiver accepted 180.0 L and the measured volume ledger
closed. Deck storage and the source queue account for the rest.

## Reproduce

From the Foreplay checkout with this native integration and a mounted
RainGame 601:

```sh
cargo run --offline --locked -p foreplay-player --bin fernbank_island -- --paved-causeway
cargo run --offline --locked -p foreplay-player --bin fernbank_island -- --paved-replay /tmp/fernbank-paved
```

Run the portable evidence verifier from this directory with
`python3 verify.py`. It needs only the Python standard library. It
reconstructs the recorded triangles and checks wheel contacts independently
of the renderer. It also checks Alpine ford identities and the Neptune ledger.

- [Fixture survey and metrics](fixture.json) gives the island seed, the
  metric control points, pinned deck stations and stable IDs.
- [Cooked station profile](cross-sections.csv) gives crown, bank grade and
  center elevation.
- [Support vertices](support-vertices.csv.gz) stores the full road strip.
  For every cell, both triangles run the diagonal from (row, column + 1)
  to (row + 1, column). Deck rows omit columns beyond ±4.5 m.
- [Dry trace](dry-wheel-support.csv), [wet trace](wet-wheel-support.csv)
  and [ford trace](ford-wheel-support.csv) record live wheel support.
- [Neptune ledger](neptune-ledger.csv) records each fixed water step.
- [Capture source](capture-source.json) records renderer and asset provenance.
- [Foreplay coordination](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7874822301)
  records the fixture handoff.
