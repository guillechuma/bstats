# Why bstats is the way it is

`AGENTS.md` has the rules and how to change the code, and `bstats guide methods` the methods. This is
the reasoning.

## Parts first

A test is an estimate, how far off it can be, and a distribution. `judge` is exactly that, and the t-tests
and the slope of a line are a few lines each on top of it. The same parts are public, so a caller who needs
something that isn't here can put it together instead of waiting for it.

- **`Sorted` is a type, not a rule.** Having one proves that the values are finite, in order and not
  none, so quantiles can't fail and nothing is sorted twice.
- **`Moments` and `Sum` merge.** They work for one value at a time, for parts of a file, and for a list.
- **Distributions share a trait.** `quantile` comes from `pdf` and `tails`, so a new one needs four small functions.
- **Every test gives a `Finding`.** Code that shows or stores results handles all of them.

## Estimates before p-values

A p-value says nothing about size, so a `Finding` starts with the estimate and its interval. The program
writes that sentence, because it is what people copy into reports.

## Defaults

| Choice | Why |
|---|---|
| Welch's t-test | Nearly as good as Student's when spreads are equal, and right when they aren't |
| Holm's correction for several groups | As safe as Bonferroni's and never weaker |
| Wilson's interval for shares | The textbook one gives 0% to 0% for 0 of 10 |
| Text among numbers is an error | Leaving it out could change the answer without anyone noticing |
| Fixed seed for resampling | The same data gives the same answer |

## Numbers

Tails come from continued fractions and series on the side that is small, multiplied by Loader's form of the
density. That keeps about 13 digits, also at 1e-250 and with a million degrees of freedom.
`tools/update_dist_answers.py` works out the same with 340 digits to check it.

## Not here yet

Analysis of variance and its rank version, tables of counts (chi-squared and Fisher's exact test), sample sizes and power,
density curves and loess (which `bplot` now has its own versions of), and regression with several predictors.
