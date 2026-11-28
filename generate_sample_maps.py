"""
Generates 3 sample practice maps (map_C, map_D, map_E) with matching
intel_live.csv, sigint_pings.csv, and listening_posts.csv so you can test
the agent on unseen scenarios using:
    python run_practice.py map_C
    python run_practice.py map_D
    python run_practice.py map_E
"""
import json
import math
import os
import random
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.path.join(BASE_DIR, "maps")


SAMPLE_SPECS = {
    "map_C": {
        "file": [7, 7],
        "mines": [[3, 3], [5, 6], [6, 7], [8, 6]],
        "seed": 101,
    },
    "map_D": {
        "file": [5, 4],
        "mines": [[2, 4], [4, 3], [4, 5], [6, 4], [7, 6]],
        "seed": 202,
    },
    "map_E": {
        # Tricky chokepoint near start to test frontier model checking / risk fallback
        "file": [6, 6],
        "mines": [[1, 3], [3, 1], [3, 3], [5, 5], [7, 4]],
        "seed": 303,
    },
    "map_F": {
        # Diagonal mine barrier forcing long-range safe routing to [8, 8]
        "file": [8, 8],
        "mines": [[2, 3], [3, 4], [4, 5], [5, 6], [6, 7]],
        "seed": 404,
    },
    "map_G": {
        # File at [5, 3] boxed in by mines on 3 sides (tests frontier MC + signal lock-on)
        "file": [5, 3],
        "mines": [[2, 2], [3, 4], [4, 2], [4, 4], [6, 5]],
        "seed": 505,
    },
    "map_H": {
        # Solvable forced-guess wall with a single safe gap at (2, 3)
        "file": [7, 7],
        "mines": [[1, 4], [3, 2], [4, 1], [5, 5], [7, 6]],
        "seed": 606,
    },
}


def make_map(name, spec):
    rng = random.Random(spec["seed"])
    fcell = tuple(spec["file"])
    mines = [tuple(m) for m in spec["mines"]]

    # 1. Write map JSON
    map_json = {
        "size": 8,
        "mp": [1, 1],
        "file": list(fcell),
        "mines": [list(m) for m in mines],
        "actions": 100,
    }
    with open(os.path.join(MAPS_DIR, f"{name}.json"), "w") as f:
        json.dump(map_json, f)

    mdir = os.path.join(MAPS_DIR, name)
    os.makedirs(mdir, exist_ok=True)

    # 2. Generate 14 intel_live.csv reports (mix of accurate & inaccurate)
    sources = ["DRONE", "INFORMANT", "SIGINT", "SATELLITE"]
    rows = []
    for i in range(1, 15):
        accurate = rng.random() < 0.65
        if i <= 4:
            claim = "MINE"
            cell = rng.choice(mines) if accurate else (rng.randint(1, 8), rng.randint(1, 8))
        elif i <= 7:
            claim = "FILE"
            cell = fcell if accurate else (rng.randint(1, 8), rng.randint(1, 8))
        else:
            claim = "CLEAR"
            if accurate:
                while True:
                    c = (rng.randint(1, 8), rng.randint(1, 8))
                    if c not in mines and c != fcell:
                        cell = c
                        break
            else:
                cell = rng.choice(mines)
        rows.append({
            "report_id": f"R{i:02d}",
            "row": cell[0],
            "col": cell[1],
            "claim": claim,
            "source": rng.choice(sources),
            "age_hrs": round(rng.uniform(1.0, 48.0), 1),
            "corroborations": rng.randint(0, 4),
            "signal": round(rng.uniform(0.2, 0.95), 2),
        })
    pd.DataFrame(rows).to_csv(os.path.join(mdir, "intel_live.csv"), index=False)

    # 3. Generate 42 sigint_pings.csv (clustered near file + noise)
    pings = []
    for i in range(1, 43):
        if i <= 26:
            x = min(8.5, max(0.5, fcell[1] + rng.gauss(0, 0.9)))
            y = min(8.5, max(0.5, fcell[0] + rng.gauss(0, 0.9)))
        else:
            x = rng.uniform(0.5, 8.5)
            y = rng.uniform(0.5, 8.5)
        pings.append({"ping_id": f"P{i:02d}", "x": round(x, 2), "y": round(y, 2)})
    pd.DataFrame(pings).to_csv(os.path.join(mdir, "sigint_pings.csv"), index=False)

    # 4. Generate 5 listening_posts.csv matching ping_calibration relationship
    lp_rows = []
    for i in range(1, 6):
        pr, pc = rng.randint(1, 8), rng.randint(1, 8)
        foliage = round(rng.uniform(0.1, 0.95), 2)
        d = math.hypot(pr - fcell[0], pc - fcell[1])
        # Approximate calibration: strength_dbm ~ -35 - 5.5*d - 12*foliage + noise
        strength = round(-35.0 - 5.5 * d - 12.0 * foliage + rng.gauss(0, 1.5), 1)
        lp_rows.append({
            "post_id": f"L{i}",
            "row": pr,
            "col": pc,
            "foliage": foliage,
            "strength_dbm": strength,
        })
    pd.DataFrame(lp_rows).to_csv(os.path.join(mdir, "listening_posts.csv"), index=False)


if __name__ == "__main__":
    for name, spec in SAMPLE_SPECS.items():
        if os.path.exists(os.path.join(MAPS_DIR, f"{name}.json")):
            print(f"Skipping existing {name}")
            continue
        make_map(name, spec)
        print(f"Generated {name}: file={spec['file']}, mines={spec['mines']}")
