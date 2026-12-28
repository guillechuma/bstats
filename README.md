# bstats

**Ask a question about a CSV file, and get an answer you can check.**

bstats is a statistics program for people and AI agents, and a library of the parts it is made of. Every answer says how
big the effect is, how sure it is, and which rows were left out. It is written in [Blood](https://github.com/anomalyco/blood).

```console
$ bstats compare examples/penguins.csv --value body_mass_g --by sex
333 of 344 rows used
  column       group     n  missing  mean     sd   min    q1  median    q3   max  outliers
  body_mass_g  male    168        0  4546  787.6  3250  3900    4300  5313  6300         0
  body_mass_g  female  165        0  3862  666.2  2700  3350    3650  4550  5200         0
Mean difference in body_mass_g, male minus female: 683.4 (95% interval 526.2 to 840.6), p < 0.0001. Hedges' g 0.9341
note: 11 rows had no `body_mass_g` or no `sex`
```

> [!NOTE]
> Blood is at an early stage and can change between releases. This version of bstats needs Blood 0.0.25.

[Install](#install) · [What it can answer](#what-it-can-answer) · [For agents](#for-agents) · [The library](#the-library) · [Is it right?](#is-it-right)

## Install

There are no ready-made downloads yet. [Install Blood](https://github.com/anomalyco/blood#get-started), and then:

```sh
git clone https://github.com/guillechuma/bstats
cd bstats
blood build --release bstats_cli.main -o target/bstats
```

That makes one program, `target/bstats`. Copy it to a folder on your `PATH`, such as `~/.local/bin`, to run it from anywhere.

## What it can answer

| Question | Command |
|---|---|
| What is in this file? | `describe` |
| Do groups differ, or are they the same give or take 5? | `compare` |
| Did the same subjects change? | `paired`, `repeated` |
| What is the average, or the proportion? | `mean`, `proportion` |
| Do two columns go together? | `relate` for numbers, `crosstab` for categories |
| What does y depend on, with other columns taken into account? | `fit` |
| How long until something happens? | `survival` |
| How many observations do I need? | `power` |
| Which distribution do the values look like, and are there hidden groups? | `resemble`, `mixture` |

`bstats guide choose` has the full list, from the question to the command.

- **`fit` takes many kinds of y**: numbers, yes or no, counts, amounts, proportions, grades such as none, mild and severe, kinds
  without an order, and the time until something happens. Lines can be curved, and the effect of one column can depend on another.
- **Rows that belong together**, such as visits of the same patient or pupils of the same class, are no problem with `--subject`
  (mixed models).
- **`--difference` says what changes the chance itself**, in percentage points instead of an odds ratio.
- **`--bayes` says how probable it is** that a difference or a relation is there. The answer names the prior, and how much
  other reasonable ones would change it.
- **`--where "age>=60"`** uses only some of the rows, with any command that reads a file.

For example, does a tablet help more than a placebo?

```console
$ bstats fit examples/relief.csv --y relief --is full --x treatment --x age --reference treatment=placebo --difference treatment
...
Chance of relief=full by treatment, tablet minus placebo, averaged over all 90 rows: 53% against 23.3%, a difference of
29.7 percentage points (95% interval 5.7 to 51.6)
```

## For agents

Output is text in a terminal and JSON when piped. Errors are JSON too, and say what went wrong and often what to try. The guide is part of the program,
so it always matches the version you have:

| To | Run |
|---|---|
| Get started | `bstats guide quick` |
| Find the command for a question | `bstats guide choose` |
| Understand a report | `bstats guide reports` |
| See how it is worked out | `bstats guide methods` |

There is also a [skill](skills/bstats/SKILL.md) that agents can load.

## The library

The statistics behind the program can be used in other Blood programs. The library can't touch files or the network. Add it to `package.blood`:

```blood
Dep { name: "bstats", source: .Git { url: "https://github.com/guillechuma/bstats", tag: "v0.9.0", path: "lib" }, caps: [] }
```

Use a finished test, or the parts it is made of:

```blood
let f = bstats.welch_test(a, b, tail: .Greater)?      // a finished test
f.estimate.interval.low

let t = bstats.dist.StudentT { df: 9.0 }              // a distribution
t.quantile(0.975)
bstats.dist.draws(t, 1000, 7)                         // random values, the same for the same seed

let p = bstats.proportion_difference_posterior(120, 1000, 150, 1000)?
p.sides                                               // how probable it is that A is above B, and below

let g = bstats.dist.Gamma.fit(waits)?                 // what the data most likely came from
g.distribution.sf(60.0)

let s = bstats.Sorted.from_slice(xs)?
(s.median(), s.iqr())

bstats.bootstrap(xs) { s => my_statistic(s) }?        // an interval for anything
```

`bstats guide library` lists all the parts.

## Is it right?

Results are compared with R, SciPy and statsmodels, with the certified values of NIST, and with exact answers worked out with many
more digits. That is more than 125,000 comparisons, on real data and on random data made to be awkward. To repeat them, which needs
[uv](https://docs.astral.sh/uv/) and Docker:

```sh
uv run tools/verify/run.py
```

`bstats guide methods` says how each method works, and where it is less exact.

## Working on it

```sh
blood test
```

[AGENTS.md](AGENTS.md) has the rules and how to add a test, [docs/design.md](docs/design.md) the reasons behind the choices, and
[GLOSSARY.md](GLOSSARY.md) what each word means.

## Example data

The penguins are from [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (CC0), and the seeds from Crowder (1978),
"Beta-binomial Anova for Proportions". All other files in `examples` are made up. `pain.csv` and `pain_rows.csv` hold the same data in
two layouts.

## License

[MIT](LICENSE)
