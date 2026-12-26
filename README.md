# bstats

Statistics for people and agents: a program that answers questions about a CSV file, and the library
of building blocks it is made of. Written in [Blood](https://github.com/anomalyco/blood).

```console
$ bstats compare examples/penguins.csv --value body_mass_g --by sex
333 of 344 rows used
...
Mean difference in body_mass_g, male minus female: 683.4 (95% interval 526.2 to 840.6), p < 0.0001. Hedges' g 0.9341
note: 11 rows had no `body_mass_g` or no `sex`
```

`--where "species=Adelie"` uses only some of the rows, with any command. With `--bayes`, `compare`, `paired`, `mean`,
`proportion`, `relate` and `fit` say how probable a difference or a relation is, and how much of that comes from the prior. `fit --subject patient`
takes into account that rows of the same patient, class or plate are alike (mixed models), also for yes or no, counts and proportions. y can also be a grade, such as none, mild or severe, or one of several kinds. Every answer has the size of the effect, how sure it is, and what was left out. Output is text in a terminal
and JSON when piped.

| To | Run |
|---|---|
| Get started | `bstats guide quick` |
| Find the command for a question | `bstats guide choose` |
| Understand a report | `bstats guide reports` |
| See how it is worked out | `bstats guide methods` |

Agents can use the [skill](skills/bstats/SKILL.md).

## In a Blood program

The library can't touch files or the network. Add it to `package.blood`:

```blood
Dep { name: "bstats", source: .Git { url: "https://github.com/guillechuma/bstats", tag: "v0.8.0", path: "lib" }, caps: [] }
```

```blood
let f = bstats.welch_test(a, b, tail: .Greater)?      // a finished test
f.estimate.interval.low

let t = bstats.dist.StudentT { df: 9.0 }              // or the parts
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

`bstats guide library` lists the parts.

## Building

Needs Blood 0.0.23.

```sh
blood test
blood build --release bstats_cli.main -o target/bstats
```

Results are checked against R, SciPy, statsmodels, NIST's certified data, and distributions worked out with 340
digits. `uv run tools/verify/run.py` repeats the comparison.
[Design notes](docs/design.md) · [Working on the code](AGENTS.md)

The `examples/pain`, `examples/exam`, `examples/falls`, `examples/costs`, `examples/healing`, `examples/migraine` and `examples/reading` files are made up. The two about pain hold the same data in both layouts. The seeds are from Crowder (1978), "Beta-binomial Anova for Proportions". The penguin data is from [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (CC0).
