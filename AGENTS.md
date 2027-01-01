# bstats

A statistics library (`lib/`, package `bstats`) and a program on top of it (`cli/`, package `bstats_cli`), in Blood.
To answer a question about data, follow `skills/bstats/SKILL.md`. To change the code, read on.

```sh
blood test                                               # all tests, about 80 seconds, or less when little changed. -k TEXT for some
blood lint                                               # has to be clean
blood build --release bstats_cli.main -o target/bstats
uv run tools/verify/run.py                               # against R, Python and NIST, 7 minutes. Needs Docker
uv run tools/verify/run.py --fresh 3                     # also on random data that is new each time, 18 minutes
uv run tools/agents/prepare.py FOLDER                   # data to see whether an agent can use it. tools/agents/README.md says how
blood map --sig 'bstats.*'                               # every signature
```

## Layers

Each file uses only those above it.

1. `error`, `sum`, `special`, `search`: `search` finds where a function passes 0, and the area under one
2. `dist`, `moments`, `order`, `orthogonal`: distributions, spread, sorted values, directions at right angles. `fitted` uses them, and `special`, to fit distributions to data. `curve` and `density` use `order`. `blend` has distributions that are made of others
3. `finding`: `Estimate`, `Finding`, `TestOptions` and `judge`, which turns an estimate, its error and a distribution into an interval and p-value
4. `relate`: correlations and lines. `posterior`: what is probable after seeing data, from a prior. `means`, `ranked`, `proportions`, `regression`, `likelihood` (the search that `logistic`, `ordered`, `categories`, `poisson`, `clumped`, `amounts`, `trials` and `cox` share), `averaged` (differences in chances, which `logistic`, `ordered`, `categories` and `trials` share), `logistic`, `ordered` (categories with an order), `categories` (without one), `poisson`, `clumped`, `amounts`, `trials`, `mixed` (rows of the same subject), `alike` (the same for yes or no, counts and trials), `waits`, `cox`, `overall`, `assumptions`, `crossed`, `repeated`, `crosstab`, `adjust`, `equivalence`, `resample`, `simulate`, `power`, `mixture`

## Rules

- **One word for each idea.** Names, docs and output use the terms in `GLOSSARY.md`. Read it before naming something, and add a term there when its meaning is settled, with its standard term. That goes in brackets in help texts, and in `TERMS` in `cli/guide.blood`.
- **The library is pure**, and stays on one core. `caps: []` stays empty. Files, printing and advice in words belong in `cli/`, and so does working out several answers at
  the same time (`cli/ready.blood`, with a limit on memory).
- **No NaN as an answer.** Fail with a `bstats.Error` that carries the numbers.
- **Changes come from `changes`.** Subtracting decimals directly hides ties and turns rounding into spread.
- **Small tails stay exact.** Use `sf` or the smaller side of `Tails`. `1 - cdf` is 0 below about 1e-16.
- **Nothing silent.** The program reports every row it leaves out and every choice it makes, in `notes`.
- **Any input gives a clear error or a sensible answer.** `tools/properties` tries awkward ones: ties, sizes near the limits, empty lists, messy files. Check with `check_to_square` when a method squares values.
- **No method switches itself** because of a test on the data. Add a note instead.
- **A prior is never hidden.** An answer that starts from one names it, and a note says how much other reasonable ones change.
- **Every number has a reference** from outside this code: at 1e-11 or better in the tests, and at 1e-9 in `tools/verify`, where agreeing with one library that
  doesn't stop early is enough, because libraries differ from each other.
- **Mark every item `pub` or `priv`.** Without either it is public too. Only what another namespace of the library needs has neither, and its comment says that it is for
  bstats itself. The same goes for methods of such a type.

## Adding a test

1. Write it in the file of its layer, ending in `Judgement.finding`, or giving an `Overall` when it has no direction. Take `o: TestOptions = TestOptions {}` last, so callers can write `tail: .Greater`.
2. Add cases to `tools/update_test_answers.py` (or `update_dist_answers.py`), run it with `uv run`, and compare in `lib/reference_tests.blood`. The `*answers_tests.blood` files are generated.
3. Add it to `swapping groups flips the sign` and the other rules in `lib/rules_tests.blood` that apply, and to `data without an answer fails`.
4. Add it to a property in `tools/properties/properties_tests.blood`. When one fails, it prints a small example: make that a test in `lib/rules_tests.blood`.
5. Add it to `tools/verify`: `runner/src/main.blood`, `cases.py`, `reference.py` and `reference.R`. Before a release, run it with `--fresh 3`. When a new set disagrees, `--seed N` repeats it: find out who is right, and give that case an exact answer in `exact.py` instead of a wider limit.
6. Offer it in `cli/commands.blood`, give its usual name in `known_as` in `cli/report.blood` and its paper in `docs/references.md`, add its command to `COMMANDS` in `tools/properties/program_tests.blood`, and add it to `CHOOSE`, `METHODS` and, when it is easy to misread, `MISTAKES` in `cli/guide.blood` and to the examples in `cli/main.blood`, which a test runs.

A distribution goes in `lib/dist.blood` instead, with `tails` for both sides, and its answers in `tools/update_dist_answers.py`.
Give it a `draw` when looking for a quantile each time is slow, a `fit` in `lib/fitted.blood`, and a name in `DistName`.

## Releasing

1. Run `uv run tools/verify/run.py --fresh 3`, and the test with agents when the program changed (`tools/agents`).
2. Change the version in both `package.blood` files, `VERSION` in `cli/main.blood`, and the tag in `README.md` and `cli/guide.blood`. Commit, push, and wait for the tests.
3. Push the tag, such as `v0.12.1`. `.github/workflows/release.yml` builds the download and puts it in a draft of the release.
4. Write the notes and publish: `gh release edit v0.12.1 --notes-file FILE --draft=false`.

`tools/release/pack.sh` makes the same download here, and `tools/release/try.sh` runs it on old and new systems.

## Blood 0.0.30

What the compiler's messages don't make obvious:

- `test` is a keyword, and a `let` can't be named `is`.
- A `priv` method can only be called in its own file, a `priv` free function in files of the same namespace. A `priv` field works in the whole package.
- A closure that captures can't be stored. One that captures nothing and can't fail can, with its type: `let f: fn(f64) -> f64 = { v => v * 2.0 }`, also in a field.
- Two parameters are `{ x, y => .. }`, or `{ (x: T, y: T) -> R => .. }` with types.
- `[..]` is a fixed array until a type says `Vec`, which matters when two branches have different lengths.
- A function that takes a closure which can fail writes `f: T -> U fails E` and `fails E` itself. `E` is not in the type parameters.
- A named argument only sets a field of the last struct parameter. Plain parameters go by position.
- A refined `f64` can't be a default field value, so options are plain `f64` and are checked.
- A property that fails is made smaller, but one that traps is not: run it with fewer trials to find the input.
- A path dependency only works inside one workspace. Other repositories use `.Git`.
