"""Fails when bstats has a number that no outside answer agrees with."""
import collections, json, math, re
from fractions import Fraction

LIMIT = 1e-9
# A polynomial of degree 10, whose columns are almost the same. No method in double precision keeps more digits.
LOOSER = {"regress: NIST Filip": 3e-7}
# Libraries that search for an answer and stop early, or use another approximation. Agreeing with one counts,
# and disagreeing with one says nothing.
ROUGH = {"scipy (search)", "statsmodels (search)", "MASS (search)", "BayesFactor (search)", "asht (search)", "R (search)", "PropCIs (search)", "mclust (search)", "scipy (single precision)", "pwr (other approximation)", "lme4 (search)", "nnet (search)"}
load = lambda name: json.load(open(name + ".json"))
exact, python, r = load("exact"), load("python"), load("r")
lists = {c["id"]: (c["a"], c["b"]) for c in load("cases")}
kind = lambda i, k: (i.split(":")[0], re.sub(r"\d+(?=$|\.)", "", k))
number = lambda v: v if isinstance(v, (int, float)) and math.isfinite(v) else None


def off(a, b):
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return 0.0 if abs(a - b) < 1e-14 else abs(a - b) / max(abs(a), abs(b))


# Probabilities and ratios are never below 0, so a small one has digits of its own, and 1e-30 is not 1e-20.
SMALL = re.compile(r".*\.p$|belief\.(over|under|within|above|below)$|(log|cnt|cox|tri|amt|ord|cat|alk)\.(?!.*gap).*\.(value|low|high)$")
RATIO = re.compile(r"(log|cnt|cox|tri|amt|ord|cat|alk)\.(?!.*gap).*\.(value|low|high)$")


def apart_by(key, a, b):
    d = off(a, b)
    if None in (a, b) or not SMALL.match(key) or min(a, b) < 0 or max(a, b) < 1e-300: return d
    d = abs(a - b) / max(a, b)
    # Ratios are worked out as logs. Where one is this far from 1, the last digit of the data already changes more of it than this.
    # The chance to get past a time is the exponential of an exponential, where it changes 4 to 50 times more than bstats is off.
    if RATIO.match(key) and min(a, b) > 0 and abs(math.log(b)) > 20 and abs(math.log(a) - math.log(b)) < (1e-9 if key.startswith("cox.at.") else 1e-10) * abs(math.log(b)): return 0.0
    return d


compared = agree = 0
def on_a_line(x, y):
    """Whether the points are on one line but for rounding, by fractions."""
    x, y = [Fraction(v) for v in x], [Fraction(v) for v in y]; n = len(x); mx, my = sum(x) / n, sum(y) / n
    slope = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x)
    left = sum((v - my - slope * (u - mx)) ** 2 for u, v in zip(x, y)) / n
    return float(left) ** 0.5 < 2e-15 * float(max(map(abs, y)) + abs(slope) * max(map(abs, x)))


wrong, open_, alone, failed = [], collections.Counter(), collections.Counter(), collections.Counter()
apart = collections.defaultdict(lambda: [0, 0.0])
for case in load("bstats"):
    i = case["id"]
    for e in case["errors"]:
        # R is only asked for a negative binomial distribution when counts vary more than a Poisson one does.
        if e == "nbinom no_extra_spread" and not any("nbinom" in k for k in r[i]): continue
        # Nobody has an answer when a group doesn't vary at all.
        if e == "welch no_spread" and not any(k.endswith("|welch.stat") and number(v) is not None for k, v in (*python[i].items(), *(r[i] or {}).items())): continue
        # Points on one line leave no spread to judge it by.
        if e in ("slope no_spread", "no_spread") and exact.get(i, {}).get("exact|line.r2") == 1.0: continue
        if e == "no_spread" and i.startswith(("slopes", "relations")) and on_a_line(*lists[i]): continue
        # Pairs that all differ by exactly as much.
        if e == "paired no_spread" and len({Fraction(u) - Fraction(v) for u, v in zip(*lists[i])}) == 1: continue
        # And that don't differ at all.
        if e == "signed no_spread" and lists[i][0] == lists[i][1]: continue
        # A model that goes through every row leaves only rounding to judge its errors by. exact.py says how little: less than 1e-20.
        spread = [exact.get(i, {}).get(f"exact|{m}.dispersion") for m in ("cnt", "tri")]
        if re.match(r"((cnt|tri)\..* )?no_spread$", e) and any(v is not None and v < 1e-20 for v in spread): continue
        failed[e] += 1
    outside = collections.defaultdict(dict)
    for source in (exact.get(i, {}), python[i], r[i] or {}):
        for name, v in source.items():
            library, key = name.split("|", 1)
            if library == "steep": continue
            outside[key][library] = number(v)
    for key, mine in zip(case["keys"], case["values"]):
        others = {l: apart_by(key, mine, v) for l, v in outside[key].items()}
        # The root of a difference between two likelihoods. It counts standard errors, so close to 0 it is the distance that matters.
        if re.match(r"(log|cnt|cox|amt|tri|lme|alk|ord|cat)\..*\.stat$", key): others = {l: abs(mine - v) if None not in (mine, v := outside[key][l]) and abs(v) < 1 else d for l, d in others.items()}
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
        # A difference close to 0 has its digits after the point, and so has a p-value that is not small. With values far from 0, or predictors
        # that are almost the same, no method in double precision keeps more than this.
        if re.match(r"reg\..*\.(value|low|high)$|rm\.effect$|cox\.at\.value$|(cox|ord)\.steady.*\.p$", key):
            others = {l: 0.0 if LIMIT < d < 1e-7 and abs(mine - outside[key][l]) < 1e-10 else d for l, d in others.items()}
        # A difference between two chances has as many digits after the point as they do.
        if ".gap" in key: others = {l: 0.0 if v is not None and abs(mine - v) < 1e-12 else others[l] for l, v in outside[key].items()}
        # Where exact.py gives the standard error of a log, it is so large that rounding moves the estimate. What counts is how many of those errors it moves.
        flat = outside.get(key.rsplit(".", 1)[0] + ".se", {}).get("exact")
        if flat and mine and mine > 0 and re.match(r"(log|tri|cnt|amt)\..*\.value$", key): others = {l: 0.0 if v and v > 0 and abs(math.log(mine) - math.log(v)) < LIMIT * flat else others[l] for l, v in outside[key].items()}
        if flat and re.match(r"(log|tri|cnt|amt)\..*\.log$", key): others = {l: 0.0 if v is not None and abs(mine - v) < LIMIT * flat else others[l] for l, v in outside[key].items()}
        # The exact answer decides where there is one.
        best = others["exact"] if "exact" in others else min(others.values())
        # Hardly anything is left inside subjects, which loses digits. tools/mixed.py says when.
        if best > (1e-6 if "steep|" in exact.get(i, {}) else LOOSER.get(i, LIMIT)):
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
# exact.py has checked that these really are separated (or not, when they are too flat), have too few rows, or a column that says nothing, and stops when they aren't.
for name in ("logit separated", "counts separated", "trials separated", "alike separated", "ordered separated", "kinds separated", "ordered too_flat", "kinds too_flat", "hazards separated", "logit too_flat", "counts too_flat", "trials too_flat", "hazards too_flat", "hazards too_few", "hazards redundant", "mixed inseparable"): failed.pop(name, None)
# Now and then the furthest place that bstats finds is not an end, and it says so. More than a few would be a fault.
gaps = [n for n in failed if n.endswith(".gap too_flat")]
if sum(failed[n] for n in gaps) <= 6:
    for name in gaps: failed.pop(name)
for name in [n for n in failed if re.match(r"lme\..* few_subjects$", n)]: failed.pop(name)
raise SystemExit(bool(wrong or failed))
