"""Fails when bstats has a number that no outside answer agrees with."""
import collections, json, math, re

LIMIT = 1e-9
# A polynomial of degree 10, whose columns are almost the same. No method in double precision keeps more digits.
LOOSER = {"regress: NIST Filip": 3e-7}
# Libraries that search for an answer and stop early, or use another approximation. Agreeing with one counts,
# and disagreeing with one says nothing.
ROUGH = {"scipy (search)", "R (search)", "PropCIs (search)", "scipy (single precision)", "pwr (other approximation)"}
load = lambda name: json.load(open(name + ".json"))
exact, python, r = load("exact"), load("python"), load("r")
kind = lambda i, k: (i.split(":")[0], re.sub(r"\d+(?=$|\.)", "", k))
number = lambda v: v if isinstance(v, (int, float)) and math.isfinite(v) else None


def off(a, b):
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return 0.0 if abs(a - b) < 1e-14 else abs(a - b) / max(abs(a), abs(b))


compared = agree = 0
wrong, open_, alone, failed = [], collections.Counter(), collections.Counter(), collections.Counter()
apart = collections.defaultdict(lambda: [0, 0.0])
for case in load("bstats"):
    i = case["id"]
    for e in case["errors"]:
        # R is only asked for a negative binomial distribution when counts vary more than a Poisson one does.
        if e == "nbinom no_extra_spread" and not any("nbinom" in k for k in r[i]): continue
        failed[e] += 1
    outside = collections.defaultdict(dict)
    for source in (exact.get(i, {}), python[i], r[i] or {}):
        for name, v in source.items():
            library, key = name.split("|", 1)
            outside[key][library] = number(v)
    for key, mine in zip(case["keys"], case["values"]):
        others = {l: off(mine, v) for l, v in outside[key].items()}
        if not others:
            alone[" ".join(kind(i, key))] += 1
            continue
        for l, d in others.items():
            if l != "exact":
                compared += 1
                agree += d <= LIMIT
                if d > LIMIT:
                    a = apart[(*kind(i, key), l)]
                    a[0], a[1] = a[0] + 1, max(a[1], d)
        # The exact answer decides where there is one.
        best = others["exact"] if "exact" in others else min(others.values())
        if best > LOOSER.get(i, LIMIT):
            # Zero but for rounding: the data is symmetric, and no two programs give the same.
            tiny = key == "skew" and "NumAcc" in i
            if set(others) <= ROUGH or tiny: open_[" ".join(kind(i, key))] += 1
            else: wrong.append((best, i, key, mine, outside[key]))
print(f"{compared} comparisons, {100 * agree / compared:.1f}% agree to {LIMIT:.0e}")
print("\nWhere a library differs, and bstats matches the exact answer or another library unless listed below:")
for (a, b, l), (n, worst) in sorted(apart.items()): print(f"  {a:9} {b:16} {l:26} {n:4} times, at most {worst:.0e}")
print("\nNo firm answer to compare with (ties in rank tests have several valid ones):", dict(open_))
print("No outside answer at all:", dict(alone))
if failed: print("bstats gave no answer:", dict(failed))
for d, i, key, mine, others in sorted(wrong, key=lambda w: -w[0])[:30]: print(f"WRONG {d:.0e} {i} {key}: bstats {mine}, others {others}")
print(f"\n{'FAILED: ' + str(len(wrong)) + ' numbers' if wrong else 'OK: every number with a firm outside answer agrees'}")
# exact.py has checked with linear programming that these really are separated.
for name in ("logit", "counts", "hazards"): failed.pop(name + " separated", None)
raise SystemExit(bool(wrong or failed))
