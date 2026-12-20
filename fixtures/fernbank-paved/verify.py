"""Verify native Foreplay's Fernbank receipts against its exported road mesh."""

import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEIGHT_TOLERANCE_M = 0.001
VOLUME_TOLERANCE_M3 = 0.00001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(name):
    path = ROOT / name
    open_rows = gzip.open if path.suffix == ".gz" else open
    with open_rows(path, "rt", newline="") as file:
        return list(csv.DictReader(file))


def vertices():
    rows = []
    offsets = []
    for value in records("support-vertices.csv.gz"):
        row = int(value["row"])
        col = int(value["column"])
        if col == 0:
            require(row == len(rows), "noncontiguous mesh rows")
            rows.append([])
        require(col == len(rows[row]), "noncontiguous mesh columns")
        rows[row].append(tuple(float(value[f"{axis}_m"]) for axis in "xyz"))
        if row == 0:
            offsets.append(float(value["offset_m"]))
    require(len(rows) > 2 and len(offsets) > 2, "invalid mesh")
    require(all(len(row) == len(offsets) for row in rows), "uneven mesh rows")
    return rows, offsets


def triangle_height(x, z, a, b, c):
    if not (min(a[0], b[0], c[0]) <= x <= max(a[0], b[0], c[0])
            and min(a[2], b[2], c[2]) <= z <= max(a[2], b[2], c[2])):
        return None
    bx, bz = b[0] - a[0], b[2] - a[2]
    cx, cz = c[0] - a[0], c[2] - a[2]
    determinant = bx * cz - bz * cx
    if abs(determinant) < 1e-10:
        return None
    qx, qz = x - a[0], z - a[2]
    u = (qx * cz - qz * cx) / determinant
    v = (bx * qz - bz * qx) / determinant
    if u >= -1e-5 and v >= -1e-5 and u + v <= 1.00001:
        return a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
    return None


def triangle_index(rows, offsets, profiles, deck_id, half_width):
    bins = {}
    for index, (previous, following) in enumerate(zip(rows, rows[1:])):
        layer = profiles[index]["support_id"]
        for col in range(len(offsets) - 1):
            if layer == deck_id and (offsets[col] < -half_width or offsets[col + 1] > half_width):
                continue
            a, b = previous[col:col + 2]
            c, d = following[col:col + 2]
            xmin = math.floor(min(a[0], b[0], c[0], d[0]))
            xmax = math.floor(max(a[0], b[0], c[0], d[0]))
            zmin = math.floor(min(a[2], b[2], c[2], d[2]))
            zmax = math.floor(max(a[2], b[2], c[2], d[2]))
            for x in range(xmin, xmax + 1):
                for z in range(zmin, zmax + 1):
                    bins.setdefault((x, z), []).extend(((layer, a, c, b), (layer, b, c, d)))
    return bins


def verify_drive(name, fixture, bins):
    actual = Counter()
    max_error = 0.0
    for row in records(f"{name}-wheel-support.csv"):
        x, y, z = (float(row[f"{axis}_m"]) for axis in "xyz")
        layer = row["support_id"]
        require(float(row["normal_load_n"]) >= 0, f"{name}: negative wheel load")
        actual[layer] += 1
        hits = []
        for candidate, *triangle in bins.get((math.floor(x), math.floor(z)), []):
            if candidate == layer:
                height = triangle_height(x, z, *triangle)
                if height is not None:
                    hits.append(height)
        # The exact dividing edge belongs to both surfaces. The quantized
        # contact coordinates can move it by a few micrometers across that edge.
        if not hits:
            require(abs(y - float(row["mesh_y_m"])) <= 0.00002,
                    f"{name}: missing captured triangle for {layer} at {(x, y, z)}")
            for _, *triangle in bins.get((math.floor(x), math.floor(z)), []):
                height = triangle_height(x, z, *triangle)
                if height is not None:
                    hits.append(height)
        require(bool(hits), f"{name}: missing rendered support at {(x, y, z)}")
        max_error = max(max_error, min(abs(y - height) for height in hits))
    required = fixture["support_ids_in_drive_order"]
    require([actual[layer] for layer in required] == fixture[name]["contacts_by_layer"],
            f"{name}: layer totals differ from receipt")
    require(set(actual) == set(required), f"{name}: unexpected support ID")
    require(max_error < HEIGHT_TOLERANCE_M, f"{name}: {max_error} m mesh error")
    return sum(actual.values()), max_error


def verify_rain(fixture):
    ledger = records("neptune-ledger.csv")
    last = ledger[-1]
    total_rain = sum(float(row["rain_m3"]) for row in ledger)
    accepted = sum(float(row["accepted_m3"]) for row in ledger)
    outlet = float(last["stored_at_outfall_m3"])
    balance = total_rain - float(last["stored_on_deck_m3"]) - float(last["queued_m3"]) - outlet
    require(accepted > 0 and abs(accepted - outlet) < VOLUME_TOLERANCE_M3,
            "Neptune transfer disagrees with measured outfall storage")
    require(abs(balance) < VOLUME_TOLERANCE_M3, f"unaccounted runoff {balance} m³")
    neptune = fixture["neptune_outfall"]
    require(abs(accepted - neptune["accepted_m3"]) < VOLUME_TOLERANCE_M3,
            "Neptune transfer disagrees with fixture receipt")
    return accepted


def main():
    fixture = json.loads((ROOT / "fixture.json").read_text())
    require(fixture["schema"] == "causeway.fernbank-paved/1", "unknown fixture schema")
    rows, offsets = vertices()
    profiles = records("cross-sections.csv")
    require(len(rows) == len(profiles), "mesh and profiles disagree")
    deck = fixture["support_ids_in_drive_order"][1]
    bins = triangle_index(rows, offsets, profiles, deck, fixture["width_m"] / 2)
    for name in ("dry", "wet"):
        contacts, error = verify_drive(name, fixture, bins)
        print(f"{name}: {contacts} contacts, {1000 * error:.5f} mm maximum mesh error")
    ford = records("ford-wheel-support.csv")
    ford_report = fixture["alpine_ford"]
    require(len(ford) == ford_report["contacts"], "missing ford contacts")
    for row in ford:
        require(row["support_id"] == ford_report["support_id"], "wrong ford ownership")
        require(abs(float(row["y_m"]) - float(row["mesh_y_m"])) < HEIGHT_TOLERANCE_M,
                "ford bed and wheel disagree")
    print(f"Alpine ford: {len(ford)} separate bed contacts")
    print(f"Neptune outfall: {1000 * verify_rain(fixture):.4f} L transferred, volume ledger closes")


if __name__ == "__main__":
    main()
