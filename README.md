# bstats

**General-purpose statistics from the command line, with answers you can check.**

bstats covers the usual tests, regression, mixed models, survival analysis, Bayesian answers and sample sizes, for any CSV or TSV
file. It is one program for people and AI agents, and a library to build your own with, written in
[Blood](https://github.com/anomalyco/blood).

- **Answers in sentences.** They give the size of a difference and how sure that is, not only a p-value, and name the method.
- **Nothing silent.** Notes say which rows were left out, and what could mislead.
- **Checked from outside.** More than 125,000 comparisons with R, SciPy, statsmodels and the certified values of NIST. [You can repeat them](#is-it-right).
- **Small and fast.** It is one program of 5 MB that needs no R or Python. It compares groups in a million rows in under a second.

```console
$ bstats compare examples/penguins.csv --value body_mass_g --by sex
333 of 344 rows used
  column       group     n  missing  mean     sd   min    q1  median    q3   max  outliers
  body_mass_g  male    168        0  4546  787.6  3250  3900    4300  5313  6300         0
  body_mass_g  female  165        0  3862  666.2  2700  3350    3650  4550  5200         0
Mean difference in body_mass_g, male minus female: 683.4 (95% interval 526.2 to 840.6), p < 0.0001. Hedges' g 0.9347
Method: Welch's t-test
note: 11 rows had no `body_mass_g` or no `sex`
```

> [!NOTE]
> Blood is at an early stage and can change between releases. Building this version of bstats takes Blood 0.0.30. The [download](#install) doesn't need it.
> When yours is newer and refuses to build it, put `BLOOD_TOOLCHAIN=0.0.30` in front of the command.

[Install](#install) · [Start with your own file](#start-with-your-own-file) · [What it can answer](#what-it-can-answer) · [For agents](#for-agents) · [The library](#the-library) · [Is it right?](#is-it-right) · [Speed and limits](#speed-and-limits)

## Install

On Linux, with an Intel or AMD processor from about 2013 or later:

```sh
curl -LO https://github.com/guillechuma/bstats/releases/latest/download/bstats-linux-x64.tar.gz
tar -xzf bstats-linux-x64.tar.gz
mkdir -p ~/.local/bin && cp bstats-linux-x64/bstats ~/.local/bin
bstats --version
```

It is one program that needs nothing else, and it runs on old and new systems alike. When the shell can't find `bstats`, add `~/.local/bin` to your `PATH`.
"Illegal instruction" means that the processor is too old for it. Each [release](https://github.com/guillechuma/bstats/releases) also has a `.sha256` file, to check
the download with `sha256sum --check`.

### Build it yourself

There is no download for macOS or ARM yet, and bstats has only been tested on Linux. [Install Blood](https://github.com/anomalyco/blood#get-started), and then:

```sh
git clone https://github.com/guillechuma/bstats
cd bstats
blood build --release bstats_cli.main -o target/bstats
```

That makes the same program, `target/bstats`, to copy to `~/.local/bin`.

## Start with your own file

It has to be a CSV or TSV file with a header, and a row for each thing that was measured.

```sh
bstats describe data.csv      # the columns, their groups, and what is missing
bstats guide choose           # which command answers which question
bstats compare data.csv --value weight --by treatment
```

Good to know:

- Empty cells, `NA`, `N/A`, `NaN`, `null` and `None` count as missing. Those rows are left out, and a note says how many. Any other text among numbers is
  an error, so a typing mistake can't change the answer unnoticed.
- Unless you ask for something else, groups are compared with Welch's t-test, intervals are 95% ones, and p-values of several pairs are corrected by Holm's method.
  `--method`, `--level` and `--adjust` change that.
- Read the notes. They say what could mislead, and often what to do about it.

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
| Do the values look normal, and do groups have the same spread? | `check` |
| Which of my p-values hold up together? | `adjust` |
| What is the probability of a value, or the value for a probability? | `dist`, for 15 distributions |

`bstats guide choose` has the full list, from the question to the command.

- **`fit` takes many kinds of y**: numbers, yes or no, counts, amounts, proportions, grades such as none, mild and severe, kinds
  without an order, and the time until something happens. Lines can be curved, and the effect of one column can depend on another.
- **Rows that belong together**, such as visits of the same patient or pupils of the same class, can be taken together with `--subject`
  (mixed models).
- **`--difference` says by how many percentage points** a treatment changes the chance of a yes, which is easier to read than an odds ratio.
- **`--bayes` says how probable it is** that a difference or a relation is there. The answer names the prior, and how much
  other reasonable ones would change it.
- **`--start week=0`** compares patients who started the same, when there are several visits (baseline adjustment).
- **A condition can take the place of a column**: `--by "age>=65"` compares those of 65 and older with the others, and `--value "end=dead or end=ill" --is yes`
  counts either. `proportion` gives the difference and the risk ratio.
- **`--new "hourly=wage/hours"`** adds a column worked out from others, and tables of counts work too, with `--times`, `--of` and `--count`.
- **`proportion --against "white=0.72,black=0.07,other=0.21"`** compares a sample with a population (goodness of fit).
- **`--where "age>=60"`** uses only some of the rows, and **`--missing spent=0`** says what empty cells mean, with any command that reads a file.

For example, does a tablet help more than a placebo?

```console
$ bstats fit examples/relief.csv --y relief --is full --x treatment --x age --reference treatment=placebo --difference treatment
...
Chance of relief=full by treatment, tablet minus placebo, averaged over all 90 rows: 53% against 23.3%, a difference of
29.7 percentage points (95% interval 5.7 to 51.6)
...
```

## For agents

Output is text in a terminal and JSON when piped, unless you add `--text`. Errors are JSON too, and say what went wrong and often what to try. The guide is part of the program,
so it always matches the version you have:

| To | Run |
|---|---|
| Get started | `bstats guide quick` |
| Find the command for a question | `bstats guide choose` |
| Know what can go wrong | `bstats guide mistakes` |
| Understand a report | `bstats guide reports` |
| See how it is worked out | `bstats guide methods` |
| Find the standard name for a word used here | `bstats guide terms` |

There is also a [skill](skills/bstats/SKILL.md), which tells an agent when to use bstats and how. For Claude Code, copy the folder `skills/bstats` to `~/.claude/skills`.

## The library

The statistics behind the program can be used in other Blood programs. The library can't touch files or the network. Add it to `package.blood`:

```blood
Dep { name: "bstats", source: .Git { url: "https://github.com/guillechuma/bstats", tag: "v0.12.1", path: "lib" }, caps: [] }
```

Then run `blood pkg lock`, which notes the exact version in `package.lock`.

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
more digits. That is more than 125,000 comparisons, on real data and on random data made to be awkward. To repeat them, which takes 7
minutes and needs [uv](https://docs.astral.sh/uv/) and Docker:

```sh
uv run tools/verify/run.py
```

`bstats guide methods` says how each method works and where it is less exact, and [docs/references.md](docs/references.md) has the papers behind them.

## Speed and limits

The whole time to read a file with 9 columns and answer, on an Intel i7-12700:

| | 1,000 rows | 100,000 rows | 1,000,000 rows |
|---|---|---|---|
| `describe` | 2 ms | 81 ms | 0.8 s |
| `compare` | 1 ms | 37 ms | 0.4 s |
| `compare --method mann-whitney` | 2 ms | 0.1 s | 0.8 s |
| `fit` with 3 columns | 3 ms | 97 ms | 1.0 s |
| `fit --is` with 3 columns | 4 ms | 0.2 s | 2.1 s |
| `fit --counts` with 3 columns | 4 ms | 0.2 s | 1.9 s |
| the same with `--spread negative-binomial` | 12 ms | 1.0 s | 11 s |

- Models work out their answers on several cores. Everything else uses one, and so does the library.
- The whole file is read into memory, and has to be smaller than 4 GB.
- Models need more memory and time with more columns: up to 5 GB for a million rows with 20 of them, and more for `fit --several`.
  [docs/design.md](docs/design.md#speed) has the numbers.
- `compare` takes up to 12 groups pair by pair, and `crosstab` up to 50 categories.
- Not every option goes with every kind of y yet. `--subject` doesn't take ordered categories, kinds without an order, amounts or waits, for example. An error says
  so, and [docs/design.md](docs/design.md#not-here-yet) has the whole list.
- There are no plots, no time series or forecasts, and nothing that groups or sums up many columns, such as clustering or principal components.
- It doesn't prepare data, other than choosing rows with `--where`, filling empty cells with `--missing`, adding a column such as `--new "hourly=wage/hours"`, and splitting a column with a condition such as
  `--by "age>=65"`: joining files and reshaping them is for another tool.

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
