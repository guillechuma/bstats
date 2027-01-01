# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5"]
# ///
"""Makes data to see whether an agent that has never seen bstats can use it. README.md says how.

    uv run tools/agents/prepare.py FOLDER

Each of trial, surgery and shop gets a folder with its data, and a `bstats` that writes down in log.tsv how it was used.
"""
import csv, math, pathlib, shlex, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(sys.argv[1]).resolve()
LOG = """#!/bin/bash
here=$(dirname "$(realpath "$0")")
out=$({program} "$@" 2> "$here/.errors"); code=$?
printf '%s\\t%s\\t%s\\n' "$code" "$(printf '%q ' "$@")" "$([ $code -ne 0 ] && {{ echo "$out"; cat "$here/.errors"; }} | tr '\\n\\t' '  ' | head -c 400)" >> "$here/log.tsv"
printf '%s\\n' "$out"; cat "$here/.errors" >&2; exit $code
"""


def write(name, header, rows):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="") as f: csv.writer(f).writerows([header, *rows])
    program = folder / "bstats"
    program.write_text(LOG.format(program=shlex.quote(str(ROOT / "target" / "bstats"))))
    program.chmod(0o755)


r = np.random.default_rng(71)

# Pain goes down by 0.8 a week with the placebo and 1.9 with the drug, for men and women alike.
rows = []
for i in range(1, 97):
    arm, site, age, sex = "drug" if i % 2 else "placebo", "ABCD"[r.integers(4)], int(r.normal(54, 11)), "fm"[r.integers(2)]
    base, slope = r.normal(0, 9) + {"A": -3, "B": 0, "C": 2, "D": 4}[site], r.normal(0, .55)
    for week in (0, 4, 8, 12):
        if week and r.random() < .09: continue
        pain = 62 + base + .1 * (age - 54) + week * ((-1.9 if arm == "drug" else -.8) + slope) + r.normal(0, 5)
        rows.append([f"P{i:03}", site, arm, sex, age, week, "NA" if r.random() < .02 else round(pain, 1)])
rows[37][6], rows[201][6] = "not done", "5O.2"
write("trial", ["patient", "site", "arm", "sex", "age", "week", "pain"], rows)

# The new method halves the odds of an infection and makes patients go home sooner. Younger ones get it more often.
rows = []
for i in range(420):
    age = int(np.clip(r.normal(63, 13), 20, 92))
    new, ward, diabetes = r.random() < 1 / (1 + math.exp((age - 60) / 12)), "NSW"[r.integers(3)], r.random() < .22
    infection = r.random() < 1 / (1 + math.exp(1.35 - math.log(.5) * new - .05 * (age - 63) - .6 * diabetes))
    speed = .075 * (1.5 if new else 1) * math.exp(-.02 * (age - 63)) * (.55 if infection else 1) * {"N": 1, "S": 1.3, "W": .8}[ward]
    wait, seen = r.weibull(1.3) / speed, 30 if r.random() < .85 else r.uniform(4, 30)
    rows.append([i + 1, ward, "new" if new else "standard", age, "yes" if diabetes else "no", "yes" if infection else "no", max(1, round(min(wait, seen))), int(wait <= seen)])
write("surgery", ["id", "ward", "method", "age", "diabetes", "infection", "days", "discharged"], rows)

# B makes more customers buy. What buyers spend and how often anyone needs support is the same.
rows = []
for i in range(5200):
    version, months, device = "B" if r.random() < .5 else "A", int(r.integers(1, 13)), ["phone", "desktop", "tablet"][r.choice(3, p=[.6, .32, .08])]
    bought = r.random() < (.135 if version == "B" else .11) * (1.3 if device == "desktop" else .87)
    spent = round(float(r.gamma(1.6, 30)), 2) if bought else ""
    rows.append([i + 1, version, device, months, "yes" if bought else "no", spent, r.poisson(.05 * months * r.gamma(.7, 1 / .7))])
write("shop", ["customer", "version", "device", "months", "bought", "spent", "tickets"], rows)
