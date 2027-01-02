# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "gmpy2", "scipy==1.18.1", "statsmodels==0.15.0", "pingouin==0.7.0", "numpy==2.5.5", "pandas==3.1.2"]
# ///
"""Compares the library and the program in this folder with R, Python and NIST's certified data.

    uv run tools/verify/run.py
    uv run tools/verify/run.py --fresh 3     # and with 3 more sets of random data, new each time

Needs Docker for R. The first run downloads R packages and NIST's data into target/verify.
"""
import argparse, os, pathlib, random, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = ROOT / "target" / "verify"
IMAGE = "rocker/tidyverse:4.5.0"
PACKAGES = "effectsize DescTools pwr e1071 afex statpsych welchADF PropCIs exact2x2 bpcp BayesFactor asht mclust lme4 pbkrtest gsDesign".split()
NIST = "https://www.itl.nist.gov/div898/strd/"
SETS = [f"univ/data/{n}" for n in "PiDigits Lottery Lew Mavro Michelso NumAcc1 NumAcc2 NumAcc3 NumAcc4".split()] + \
       [f"anova/{n}" for n in "SiRstv AtmWtAg SmLs01 SmLs02 SmLs03 SmLs04 SmLs05 SmLs06 SmLs07 SmLs08 SmLs09".split()] + [f"lls/data/LINKS/DATA/{n}" for n in "Norris Longley Filip Pontius Wampler1 Wampler2 Wampler3 Wampler4 Wampler5".split()]
LONG = "--value weight --subject Chick --time Time"
PROGRAM = [
    "compare air.csv --value Ozone --by Month", "compare air.csv --value Ozone --by Month --method mann-whitney", "relate air.csv --x Temp --y Ozone",
    "fit air.csv --x Temp --y Ozone --at 80", f"repeated chick.csv {LONG} --at 0 --at 10 --at 21", f"paired chick.csv {LONG} --before 0 --after 21",
    "crosstab cars.csv --rows cyl --columns gear", "crosstab cars.csv --rows am --columns vs --method fisher", "proportion cars.csv --value am --is 1",
    "mean air.csv --value Wind --against 10", "describe air.csv",
    "fit air.csv --y Ozone --x Temp --x Wind --x Month --category Month --reference Month=7 --at Wind=10,Month=9,Temp=80",
    "relate air.csv --column Ozone --column Solar.R --column Wind --column Temp", "relate air.csv --column Ozone --column Solar.R --column Wind --column Temp --method spearman",
    "describe cars.csv --column mpg --by cyl --quantile 0.05 --quantile 0.95 --level 0.9 --geometric",
    "compare tooth.csv --value len --by supp --by dose", "compare tooth.csv --value len --by supp --by dose --group dose=2 --group dose=0.5 --method pooled",
    "fit cars.csv --y vs --is 1 --x mpg --x am --category am --at mpg=20,am=0 --difference am=0..1 --difference mpg=15..25",
    "check air.csv --value Ozone --by Month", "paired pairs.csv --before am --after vs --is 1",
    "fit tooth.csv --y len --x supp --x dose --interaction supp,dose --at supp=VC,dose=1.5",
    "fit tooth.csv --y len --x dose --x supp --category dose --interaction dose,supp",
    "fit air.csv --y Ozone --x Temp --x Wind --x Month --category Month --interaction Temp,Wind",
    "fit cars.csv --y vs --is 1 --x am --x mpg --category am --interaction am,mpg --at am=1,mpg=20",
    "fit warp.csv --y breaks --counts --x wool --x tension --interaction tension,wool",
    "fit insurance.csv --y Claims --counts --per Holders --x Group --x District --at Group=1l,District=2",
    "fit cars.csv --y carb --counts --spread poisson --x wt --x hp --interaction wt,hp --at wt=3,hp=150",
    "survival lung.csv --wait time --event status --is 2 --by sex --at 365", "survival veteran.csv --wait time --event status --by celltype --until 200",
    "fit lung.csv --y time --event status --is 2 --x age --x sex --x ph.ecog --category sex --after 365 --at age=60,sex=1,ph.ecog=1",
    "fit veteran.csv --y time --event status --x trt --x karno --category trt --interaction trt,karno",
    "resemble air.csv --value Wind", "resemble cars.csv --value carb --counts", "dist negative-binomial --successes 3 --mean 5 --at 4 --p 0.9",
    "fit air.csv --y Ozone --x Temp --x Wind --curve Temp --at Temp=80,Wind=10",
    "survival lung.csv --wait time --event status --is 2 --by sex --within ph.ecog",
    "fit lung.csv --y time --event status --is 2 --x age --x sex --category sex --curve age --within ph.ecog --at age=60,sex=1,ph.ecog=1 --after 365",
    "compare air.csv --value Wind --by Month --margin 2", "mean air.csv --value Wind --against 10 --margin 0.5",
    "describe cars.csv --column mpg --by cyl --density", "power survival --hazard-ratio 1.5 --n 100 --happens 0.7",
    "survival lung.csv --wait time --event status --is 2 --by sex --where age>=60 --where ph.ecog!=0",
    "compare air.csv --value Wind --by Month --bayes --margin 2", "mean air.csv --value Wind --against 10 --bayes --prior 1 --margin 0.5", "proportion cars.csv --value am --is 1 --by cyl --bayes",
    "relate cars.csv --x mpg --y qsec --bayes --prior 0.5 --margin 0.2", "fit cars.csv --x qsec --y mpg --bayes --margin 0.5", "fit cars.csv --y carb --counts --per wt --x cyl --category cyl --bayes --prior 2,1",
    "fit warp.csv --y breaks --counts --spread negative-binomial --x wool --x tension --at wool=B,tension=M",
    "fit warp.csv --y breaks --amounts --x wool --x tension --at wool=B,tension=M",
    "fit seeds.csv --y germinated --of seeds --x extract --x species --interaction extract,species",
    "fit seeds.csv --y germinated --of seeds --spread binomial --x extract --x species --at extract=bean,species=O73",
    "mixture air.csv --value Temp --groups 2 --spread same --at 75", "mixture penguins.csv --value flipper_length_mm",
    "fit sleep.csv --y Reaction --x Days --subject Subject --varying Days --at 5", "fit ortho.csv --y distance --x age --x Sex --interaction age,Sex --subject Subject",
    "fit rats.csv --y weight --x Time --x Diet --category Diet --interaction Time,Diet --subject Rat --varying Time", "fit rats.csv --y weight --x Time --subject Rat --curve Time --varying Time",
    "fit cars.csv --y mpg --x am --x vs --x wt --category am --category vs --interaction am,vs,wt", "fit cars.csv --y carb --counts --spread poisson --x am --x vs --x wt --category am --category vs --interaction am,vs,wt",
    "fit air.csv --y Ozone --x Temp --x Wind --x Month --category Month --interaction Temp,Wind --interaction Temp,Month", "fit penguins.csv --y body_mass_g --x sex --x flipper_length_mm --x species --interaction sex,flipper_length_mm,species",
    "fit ortho.csv --y distance --x Sex --x age --category age --interaction Sex,age --subject Subject --start age=8", "fit ortho.csv --y distance --x Sex --subject Subject --start age=8 --where age!=10 --where age!=12",
    "compare air.csv --value Ozone --by Month --missing Ozone=0",
    "crosstab insurance.csv --rows Group --columns Age --times Holders", "proportion insurance.csv --value Age --times Holders --against <25=0.05,25-29=0.1,30-35=0.15,>35=0.7",
    "proportion seeds.csv --value germinated --of seeds --by extract --against -0.1", "compare cars.csv --value k --by am --new k=log(mpg/wt)^2-hp/100",
    "crosstab seeds.csv --rows extract --count germinated --count rest --new rest=seeds-germinated",
]


def run(*command, cwd=WORK, out=None):
    done = subprocess.run([str(c) for c in command], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if out is None else None, text=True)
    if done.returncode: sys.exit(f"{done.stdout}\nfailed: {' '.join(map(str, command))}")
    if out: (WORK / out).write_text(done.stdout)
    return done.stdout


def r(*args, folder=WORK):
    return run("docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-v", f"{folder}:/v", "-v", f"{WORK / 'rlib'}:/v/rlib", "-v", f"{HERE}:/s:ro", IMAGE, "Rscript", *args)


def fetch():
    missing = [n for n in SETS if not (WORK / "nist" / (n.split("/")[-1] + ".dat")).exists()]
    if missing: run("curl", "-sSf", "--remote-name-all", *[f"{NIST}{n}.dat" for n in missing], cwd=WORK / "nist")


def fresh(seed):
    """Compares random data that nobody has looked at before."""
    try: return compared(seed)
    except SystemExit as stop: return seed, 1, str(stop)


def compared(seed):
    folder = WORK / "fresh" / str(seed)
    folder.mkdir(parents=True)
    # The real data and that of NIST are the same each time, and take the longest.
    (folder / "real.json").write_text("[]")
    (folder / "rlib").mkdir()
    run(sys.executable, HERE / "cases.py", seed, cwd=folder)
    (folder / "bstats.json").write_text(run(WORK / "runner", cwd=folder))
    run(sys.executable, HERE / "reference.py", cwd=folder)
    run(sys.executable, HERE / "exact.py", cwd=folder)
    r("/s/reference.R", folder=folder)
    done = subprocess.run([sys.executable, HERE / "compare.py"], cwd=folder, capture_output=True, text=True)
    return seed, done.returncode, done.stdout + done.stderr


options = argparse.ArgumentParser()
options.add_argument("--fresh", type=int, default=0, metavar="N", help="also compare N sets of new random data")
options.add_argument("--seed", type=int, action="append", default=[], help="also compare the random data of this seed, to see a failure of --fresh again")
options = options.parse_args()
start = time.time()
for folder in ("nist", "rlib", "csv"): (WORK / folder).mkdir(parents=True, exist_ok=True)
for name in ("seeds.csv", "penguins.csv"): shutil.copy(ROOT / "examples" / name, WORK / "csv")
with ThreadPoolExecutor(8) as pool:
    fetch()
    if any(not (WORK / "rlib" / p).exists() for p in PACKAGES):
        r("-e", f'install.packages(strsplit("{" ".join(PACKAGES)}", " ")[[1]], lib="/v/rlib", quiet=TRUE, Ncpus=8)')
    data = pool.submit(r, "/s/real_data.R")
    # One after the other, because they share a build folder.
    run("blood", "build", "--release", "runner.main", "-o", WORK / "runner", cwd=ROOT)
    run("blood", "build", "--release", "bstats_cli.main", "-o", WORK / "bstats", cwd=ROOT)
    data.result()
    run(sys.executable, HERE / "cases.py", 0)
    run(WORK / "runner", out="bstats.json")
    for i, line in enumerate(PROGRAM, 1): run(WORK / "bstats", *line.split(), cwd=WORK / "csv", out=f"csv/c{i}.json")
    jobs = [pool.submit(run, sys.executable, HERE / "reference.py"), pool.submit(run, sys.executable, HERE / "exact.py"), pool.submit(r, "/s/reference.R"), pool.submit(r, "/s/program.R")]
    print(jobs[3].result())
    for j in jobs[:3]: j.result()
done = subprocess.run([sys.executable, HERE / "compare.py"], cwd=WORK)
failed = done.returncode
seeds = options.seed + [random.randrange(1, 10**9) for _ in range(options.fresh)]
if seeds:
    shutil.rmtree(WORK / "fresh", ignore_errors=True)
    with ThreadPoolExecutor(3) as pool:
        for seed, code, text in pool.map(fresh, seeds):
            print(f"--seed {seed}: {text.splitlines()[0] if text else ''}. {'ok' if code == 0 else 'FAILED'}")
            if code: print(text)
            failed = failed or code
print(f"{time.time() - start:.0f} seconds")
sys.exit(failed)
