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
- **Kinds of answer.** A test with an estimate gives a `Finding`. A test of whether there is any difference
  at all gives an `Overall`, which has no estimate or interval, because no single number describes how several
  groups differ. `Normality` is one that has no effect size either.

## Estimates before p-values

A p-value says nothing about size, so a `Finding` starts with the estimate and its interval. The program
writes that sentence, because it is what people copy into reports.

## Defaults

| Choice | Why |
|---|---|
| Welch's t-test | Nearly as good as Student's when spreads are equal, and right when they aren't |
| Pairs are compared whatever the overall test says | Holm's correction already covers them, and a gate would hide real differences |
| Chi-squared without Yates's correction | The correction makes p-values too high. For small counts there is Fisher's test |
| Greenhouse and Geisser's correction, always | Without it p-values are too low when some times go together more than others, and testing for that first would be a method that switches itself |
| A subject with two numbers for one time is an error | Averaging them or taking the first would be a choice nobody sees |
| No power from finished data | It says nothing that the p-value and interval don't |
| Holm's correction for several groups | As safe as Bonferroni's and never weaker |
| Wilson's interval for proportions | The textbook one gives 0% to 0% for 0 of 10 |
| Text among numbers is an error | Leaving it out could change the answer without anyone noticing |
| A text column in `fit` is a category, and numbers are only with `--category` | Codes such as 1, 2 and 3 can be either, so a note asks |
| Welch and James for two categories | With uneven spreads and sizes, classic analysis of variance had p < 0.05 in 12% to 27% of simulations without a difference. This had 4% to 6% with 8 or more values in each combination |
| Few rows in perfect order get an interval below 1 | From 1 to 1 it held the truth in 45% to 86% of simulations with 4 rows, for true rank correlations from 0.48 to 0.95. Half a step short of perfect, 99% or more |
| `check` never chooses a test | With no real difference, 8 values with a spread of 1.7 and 24 with a spread of 1, choosing between Student's and Welch's test by Levene's had p < 0.05 in 10% of simulations. Always Welch's had 5.2% |
| McNemar's test is exact, with Tango's interval | The usual chi-squared version is rough for few changes. No exact interval for the difference is simple, so a note says when the two disagree |
| Logistic regression compares likelihoods | A standard error can grow faster than a strong effect, which then looks like none |
| Separated predictors are an error | The odds ratio is infinite, and stopping halfway gives a large number that means nothing |
| `resemble` gives no p-value | The usual one is for a distribution chosen beforehand. For a normal one fitted to 100 skewed values (gamma with shape 4) it was below 0.05 in only 8% of simulations. A note compares the gap with limits from simulating fits: 1.1 / √n for exponential and geometric, 0.95 / √n for the others. They are too wide for counts that are mostly 0 to 2 |
| A geometric distribution counts failures | As in R. The others from 0 do as well, so they can be compared on the same counts |
| Counts measure their own spread | Events come in clumps. With counts that vary 2 to 5 times as much as independent events, plain Poisson regression had p < 0.05 in 11% to 39% of simulations without a difference. This had about 5%, and 7.7% at worst, with averages of 0.5. With independent events it still had 5% |
| Student's t and F for counts, and no lowest dispersion | With 6 values in each group, the normal distribution had p < 0.05 in up to 10% of simulations without a difference, and taking the dispersion to be at least 1 in 1.9% |
| An interaction is asked for, one at a time | Trying them all finds some by chance, and with two of them no single place describes what a column does |
| No choosing of predictors | Keeping the ones with a low p-value makes the rest look surer than they are |
| Fixed seed for resampling | The same data gives the same answer |

## Numbers

Tails come from continued fractions and series on the side that is small, multiplied by Loader's form of the
density. That keeps about 13 digits, also at 1e-250 and with a million degrees of freedom.
`tools/update_dist_answers.py` works out the same with 340 digits to check it.

`Regression` splits the columns into directions at right angles, and then solves again for what rounding left over.
On NIST's eight harder sets every coefficient has at least 14 digits of the exact answer for the numbers as stored.
On the hardest, a polynomial of degree 10, R's `lm` gets 7 and statsmodels none. The errors of its coefficients
have 8 digits, because they are not solved for again.

`tools/verify` compares about 3,000 cases with R, Python and NIST's certified data. Where they disagree, exact
fractions or long integrals decide. Two differences have no exact answer, and were settled by simulation:

- **Welch's omega squared** uses the number of observations. R's `effectsize` uses the second degrees of freedom,
  and gave 0.33 on average where the truth was 0.085, with groups of 8, 40 and 80. This one gave 0.09.
- **The bootstrap** counts half of the draws equal to the estimate as below it, as SciPy does. R's `boot` counts
  none, and its 95% interval for a median of whole numbers held the truth 81% to 93% of the time, against 93% to 96%.

`tools/properties` makes up awkward data and asks of every test that it gives a clear error or a sensible answer. Its
first run found tests that stopped the program on values around 1e160, intervals of a logistic regression that were
not a number, a rank test on 5 values that asked for more pairs than there are, and a plan for 2 values that never
finished. It is a package of its own, so that using the library brings nothing else along.

The ends of a likelihood interval are searched for, and version 0.4.0 could stop at the wrong place: 18 of 10,585
intervals of odds ratios from random files with 12 to 100 rows had one wrong end. A property now asks that an
interval leaves out 1 exactly when p is low enough, and the search halves its range when Newton's method jumps about.

Two limits come from there. Methods that square values take them up to 1e60, with differences down to 1e-60, and
fail with `extreme` outside of that instead of giving an answer that lost its digits. All others go up to 1e300.

## Not here yet

Repeated measurements in groups or with gaps (mixed models), density curves and loess, curved relations in `fit`,
two categories by ranks, times until something happens (survival), fitting beta and uniform distributions, and
uncertainty for the parameters of a fitted one. Another regression that compares likelihoods
needs an `Outcome` for `lib/likelihood.blood`: how surprising a value is, and how that changes.
