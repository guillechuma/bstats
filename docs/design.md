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

Some of these are what most programs do, and some are not. The simulations are ones made for bstats, unless a paper is named.

### Data

| Choice | Why |
|---|---|
| A subject with two numbers for one time is an error | Averaging them or taking the first would be a choice nobody sees |
| Text among numbers is an error | Leaving it out could change the answer without anyone noticing |
| Words such as `None` count as missing, with a note | They are what programs write for no value, but can also be a group: "None" as a treatment. Whoever reads the note can tell |
| `--where` is part of the program | Choosing rows with another tool breaks on quoted commas and counts columns, so a mistake chooses other rows without a word. Here names and values are checked, and a note says how many rows were chosen. A missing cell is like no condition but `=NA`, also for `!=` |

| `--new` has arithmetic and a few functions, and no more | Ratios, sums and logarithms are what questions about data needed, and writing another file for them leaves no trace in the answer. Where a result is no number, such as the log of 0, the row is missing and a note says why |
| A name in a formula is the longest column that fits, and an error when a shorter one does too | `a-b` can be a column, or one minus another. Guessing would give an answer to another question |
| A carriage return in the middle of a line is an error, unless no line ends in another way | Some readers end a row there and some don't, so cells could go to the wrong column without a word |

### Comparing groups and numbers

| Choice | Why |
|---|---|
| Welch's t-test | Nearly as good as Student's when spreads are equal, and right when they aren't |
| Hedges' g with Welch's test is in standard deviations of an average group | The pooled one is mostly that of the larger group. With 5 values that have a standard deviation of 3 and 30 that have 1, it was 1.47 on average where the true one is 0.89, and this one 0.90. R's `effectsize` divides by the same, but corrects for small samples with the degrees of freedom of the test, which gave 0.85 |
| Pairs are compared whatever the overall test says | Holm's correction already covers them, and a gate would hide real differences |
| Holm's correction for several groups | As safe as Bonferroni's and never weaker |
| Greenhouse and Geisser's correction, always | Without it p-values are too low when some times go together more than others, and testing for that first would be a method that switches itself |
| Welch and James for two categories | With uneven spreads and sizes, classic analysis of variance had p < 0.05 in 12% to 27% of simulations without a difference. This had 4% to 6% with 8 or more values in each combination |
| `check` never chooses a test | With no real difference, 8 values with a spread of 1.7 and 24 with a spread of 1, choosing between Student's and Welch's test by Levene's had p < 0.05 in 10% of simulations. Always Welch's had 5.2% |
| An interval from few ranks gives its own level | For 2 against 2 values even the widest one, from the lowest to the highest difference, holds the truth in 67% of cases. Calling that 95% would be false, and an endless one would say nothing, so it says 67% and a note tells |
| Few rows in perfect order get an interval below 1 | From 1 to 1 it held the truth in 45% to 86% of simulations with 4 rows, for true rank correlations from 0.48 to 0.95. Half a step short of perfect, 99% or more |
| `--margin` needs a number, without a default | What difference matters depends on the subject. A default such as 0.2 standard deviations would be a choice nobody sees |
| No power from finished data | It says nothing that the p-value and interval don't |

### Proportions and tables

| Choice | Why |
|---|---|
| Chi-squared without Yates's correction | The correction makes p-values too high. For small counts there is Fisher's test |
| Wilson's interval for proportions | The textbook one gives 0% to 0% for 0 of 10 |
| Ratios of proportions come with the difference, without being asked for | Papers report either, and each alone misleads: twice as often can be from 1% to 2%. Koopman's interval leaves out 1 exactly when the p-value is low, which the one from logs (Katz) doesn't, and it also works when nobody in the first group has it |
| A condition goes where a column does, instead of `--is ">0"` | One rule covers the outcome, the groups and the event, for several values, several columns and limits. It is a column of yes and no, so that every command can use it. A note says how many rows are which |
| Splitting a number gets a note | How far from the limit a value is gets lost, and a limit chosen by looking at the answers makes p-values too low |
| `--subject site,id`, and a note when it may be missing | Numbers that start again at every site made 109 patients of a trial into 19, and an interval less than half as wide as it should be, without any sign of it. Patients who answer the same questions look just the same in the data, so it can't be an error |
| McNemar's test has a mid-p value, with Tango's interval | The exact one finds too little: with 30 to 200 subjects of whom 20% to 60% changed and a limit of 5%, its false alarms are 1.3% to 4%, and those of the mid-p value 3.1% to 4.9%. Fagerland, Lydersen and Laake (2013) advise against the exact one. A note says when p and the interval disagree |

### Regression

| Choice | Why |
|---|---|
| A text column in `fit` is a category, and numbers are only with `--category` | Codes such as 1, 2 and 3 can be either, so a note asks |
| Interactions are asked for, by name | Trying them all finds some by chance. What a column does is given for every combination of the places of those it depends on, because with two of them no single place describes it. More than 45 such answers are left out, with a note |
| Three columns in an interaction, and no more | The products of each two come along, without answers of their own: their tests would only be about one place of the third. Four can hardly be put in words |
| `--start` takes the starting value into account, and doesn't subtract it | The change from the start goes together with the start itself: who starts high by chance drops more. Comparing those who started the same avoids that, and has narrower intervals |
| `--missing` takes one column and one value | An empty cell can mean 0 or unknown, and only who made the file knows which. A note repeats what was taken as what |
| With more than two groups, an interaction gives the difference of every pair | The answers are for each group, and a low p in one next to a high one in another says nothing about their difference. Leaving groups out to get at one pair gave p = 0.022 where all rows gave 0.081 |
| No choosing of predictors | Keeping the ones with a low p-value makes the rest look surer than they are |
| A curve is asked for, and a note says when it would fit better | Bending by itself because of a test would be a method that switches itself. The note needs p < 0.05 after correction and at least 1% more of the variation, because with many rows every relation bends a little |
| Curves with 4 knots at fixed quantiles | Choosing the number of knots by how well they fit makes the answer look surer than it is. Straight ends keep the few values there from swinging the curve |
| No loess | `--curve` gives a smooth relation as well, with an interval, a test, and room for other columns |

### Yes or no, and categories

| Choice | Why |
|---|---|
| Logistic regression compares likelihoods | A standard error can grow faster than a strong effect, which then looks like none |
| Separated predictors are an error | The odds ratio is infinite, and stopping halfway gives a large number that means nothing |
| Whether an odds ratio is the same at every step is a score test with expected bends | When it was, comparing likelihoods gave p below 0.05 in 5% to 23% of simulations and the bends that were seen in 7% to 15%. This had 4% to 6% |
| `--ordered` needs every category, in order | An order can't be told from words, and a wrong guess gives a wrong answer that looks right |
| Differences in chances are averages over the rows, with intervals from likelihoods | A difference for an average row is about nobody when that row is half a woman. An interval of 1.96 errors on each side had the true one in 87% to 95% of simulations, and could go beyond 100%. This had 92% to 96% |
| The search for their ends starts at many places | An average can go up and down again as a model changes, so it can have several ends, and the furthest counts. From one place, 40 of 2,404 ends in random data with outliers were too close, and 13 of 631 sets had no answer that do from many. Where the furthest place found is not an end, there is an error and no interval |
| Every start is followed, by steps that can't be too long | Steps by the shape of the likelihood go far past the nearest top where chances are near 0 or 1, as that is all but flat. And the furthest end can be one that few starts lead to: stopping after some that agree gave 0.970 where 0.608 fits too. Where the average is measured to be nearly straight, as with many rows, one start is enough |
| Chances of one of several categories have intervals from the bend at the top | They depend on several logs at once, so there is no single sum whose likelihoods could be compared. As logs of odds they stay between 0 and 1 |

### Counts, amounts and trials

| Choice | Why |
|---|---|
| Counts measure their own spread | Events come in clumps. With counts that vary 2 to 5 times as much as independent events, plain Poisson regression had p < 0.05 in 11% to 39% of simulations without a difference. This had about 5%, and 7.7% at worst, with averages of 0.5. With independent events it still had 5% |
| Student's t and F for counts, and no lowest dispersion | With 6 values in each group, the normal distribution had p < 0.05 in up to 10% of simulations without a difference, and taking the dispersion to be at least 1 in 1.9% |
| Negative binomial regression has to be asked for | It is another idea of why counts vary, with other answers. A note never says to switch to it, since choosing by a test would be a method that switches itself. With 12 rows and 2 coefficients it had p < 0.05 in 10% of simulations without a difference, where measuring the spread had 6% to 8%, so that stays the default. From 30 rows on it had 5% to 7% |
| Its tests and intervals look for the clumping again | Keeping it as it is, as intervals in R's `glm.nb` do, leaves out that it isn't known |
| It goes through every size of clumps | One row far out can make two sizes better than those around them, which happened in 0.5% of small random sets. A search from one place finds one of them, and doesn't say that there is another. An interval goes on from the others when they fit too: with 12 rows and 5 columns, ratios up to 9 and from 20 to 116 both did |
| Amounts by gamma regression with a measured variation | It is about means, which is what costs add up to, and a line through logs is not. Only the variance has to grow with the square of the mean. False alarms were as frequent for log-normal values as for gamma ones |
| Amounts of 0 are an error | No mean is a number of times higher than 0. How often there is none and how high the others are, are two questions, and the message gives both commands |
| Trials of a row measure their own spread | Seeds on a plate or children in a class have something in common. Taking them to be independent had p < 0.05 in 7% to 65% of simulations without a difference, more with more trials in a row. This had 4% to 9% |
| No beta-binomial regression | It would say the same as this about odds ratios with one more number to look for, and measuring the spread holds for more kinds of data |

### Rows of the same subject

| Choice | Why |
|---|---|
| Subjects in several rows by a mixed model with Kenward and Roger's correction | With a treatment for whole subjects and no real difference, p was below 0.05 in 24% to 31% of simulations when rows counted as independent. This had 4.2% to 5.1% with 6, 12 and 40 subjects. A z-test, as in several programs, is too sure with few |
| Slopes that differ need `--varying`, and a note says when they seem to | When they did differ, p for a slope that is 0 on average was below 0.05 in 23% of simulations without it, with 6 subjects as well as with 40, and in 4% to 6% with it. With 6 subjects whose slopes don't differ it is careful: 0.9%. Adding it by itself would be a method that switches itself |
| The share of a column in a mixed model is out of all that is left, between subjects too | The usual formula from F went from 22% to 72% for the same effect when its slope was let vary, so it isn't a share of anything |
| Slopes that the data can't tell apart are an error | When two columns say the same inside every subject, their slopes have many equally likely answers. R's `lmer` gives one of them, which depends on where it starts |
| Variation between subjects of 0 is an answer, and variation inside them of 0 is an error | The first means that they differ no more than chance would make them. The second leaves nothing to judge by, and R refuses it too. It is only possible when bases, slopes and lines together go through every row, so that is looked at first: far from the answer, rounding can make it look the most likely. In 12,913 random models a separate search with 18 digits agrees with all 918 refusals. Of 20 that were refused by mistake before and get an answer now, it refuses 4, with 9 rows each. Bases and slopes can leave nothing by all but cancelling out, so the search starts where they go together too: without that, 2 of 5,160 models with 6 to 9 rows got an answer that they shouldn't |
| Fewer than half a degree of freedom is an error | An interval was up to 1e100 times as wide as the estimate, which says nothing |
| The errors of a mixed model of up to 60 rows come from all rows at once | The lines can take over nearly all that few rows say about a variance. Taking subjects out one by one then left a small difference of large numbers, and an interval was off in the 5th digit |
| Mixed ratios work out the whole likelihood | The usual shortcut (Laplace, one place for the base of each subject) is off with few rows for each. Many evenly spaced places have it to 11 digits or more, against a separate calculation with 18 digits |
| Their tests use Student's t and F with what is left of subjects or rows | In simulations without a difference a z-test had p < 0.05 in up to 14.5%, with 6 to 40 subjects. This had 1% to 6.7% for yes or no, counts and trials, for what differs between subjects and what changes inside them |
| Counts of the same subject vary as much as measured there | The dispersion compares sums over all rows and not a mean of ratios (Pearson), which had 7% to 10% false alarms when events come in clumps, and this 5% to 7% |
| Slopes that differ only get a note with yes or no and counts | Letting them vary takes an area in two dimensions for every subject. When they do differ, 7% to 48% of simulations had a false alarm. The note came in 57% to 100% of those with 40 subjects for counts and trials but only in 27% for yes or no, and in 1% to 6% without a difference |
| A model where hardly any subject has both a yes and a no is an error | The odds of the others can then lie as far apart as one likes |

### Waits

| Choice | Why |
|---|---|
| The interval around a curve of waits is Fay's beta product, in its mid-p form | The usual one (log-log) doesn't exist before the first event or after the last, which was up to half of small samples, and one from likelihoods missed the truth 13% of the time before anything had happened. In 27 simulated settings this one always existed, was about as wide, and missed at most 3.6% on each side, where 2.5% was asked for |
| Hazard ratios by Cox regression, also for two groups | The ratio of the log-rank test's own numbers is too close to 1 for strong differences |
| Events at the same time by Efron's method | Breslow's pulls ratios toward 1 when there are many ties |
| A hazard ratio that changes over time gets a note, not another method | It is still an average. `--until` compares average waits, which need no steady ratio, but choosing it because of a test would be a method that switches itself |
| Which value means that it happened has to be said, unless it is 1 | Files use 1 and 2, or 0 and 1, and guessing wrong turns the answer around |
| A predictor that never differs inside a stratum is an error | Rows are only compared inside a stratum, so nothing says what it does. Rounding gave it a hazard ratio anyway, and changed those of others |
| Averages of those waiting count from the one with the most weight | That one can have nearly all of it. The usual sum of squares minus the square of the mean then left the test of steady ratios with 8 digits, and this leaves 12 |

### Beliefs

| Choice | Why |
|---|---|
| `--bayes` is asked for, and never mixed with p-values | They answer different questions. Side by side, whoever reads them takes the nicer one |
| A Cauchy prior of width 0.707 for means | It is what most papers and R's `BayesFactor` use, so others can check it. It counts in standard deviations, so it needs no knowledge of the unit |
| A Cauchy prior of width 0.354 for slopes | It is what `BayesFactor` uses, and for two groups of the same size it is the same prior as 0.707 for their difference, so `fit` and `compare` agree |
| A flat prior for proportions | Beta 1, 1 is the simplest to explain, and with some data the probabilities hardly depend on it. The Bayes factor does for rare events, so it is tried with a prior around the proportion of both groups together as well. That one looks at the data, so it only shows how much the prior matters and is never the answer |
| A flat prior for correlations and rates | Every correlation is as likely, as Jeffreys had it and as JASP does. R's `BayesFactor` starts from a width of 1/3, which is `--prior 0.333`. For rates no exposure is a natural one to start from, so there is no Bayes factor until `--prior` gives one |
| A conclusion has to change clearly to be called another one | An interval from -0.004 instead of 0.2 was reported as a conclusion that depends on the prior, with 97.4% instead of 99%. So a tail has to be twice, or half, what the interval leaves out |
| A note about other priors, always | With few rows an answer can come from the prior alone, and only trying another one shows it |
| No Bayes factor with a flat prior for means | It would depend on an arbitrary constant, and always speak for no difference |
| Rates with `--bayes` take events to be independent | Only then is there a formula (a gamma distribution). Counts often vary more, so they are checked, and a note says that the answer is too sure and how to do without |
| A posterior is described by its median | The mean of a t distribution doesn't exist for 2 values, and the peak changes with the scale |
| Models that need random walks (MCMC) are left out | Whether such a run has settled can't be decided for sure, so a wrong answer would look like a right one |

### Distributions and hidden groups

| Choice | Why |
|---|---|
| Silverman's rule for the width of a density | It is a formula that anyone can check, and R's default. It flattens several peaks, so there is `--width` |
| A geometric distribution counts failures | As in R. The others from 0 do as well, so they can be compared on the same counts |
| `resemble` gives no p-value | The usual one is for a distribution chosen beforehand. For a normal one fitted to 100 skewed values (gamma with shape 4) it was below 0.05 in only 8% of simulations. A note compares the gap with limits from simulating fits: 1.1 / √n for exponential and geometric, 0.95 / √n for the others. They are too wide for counts that are mostly 0 to 2 |
| `mixture` compares by BIC and has no p-value | The usual test of 1 against 2 groups doesn't follow a chi-squared distribution, since the share of a group that isn't there can't go below 0 |
| `mixture` warns about long tails | 500 values from a gamma distribution with shape 4 always looked like 2 to 4 groups here, and 2 or 3 in `mclust`. So one log-normal, gamma and Weibull distribution are compared as well |
| A hidden group needs 5 values and a spread | With standard deviations of their own, the likelihood grows without end when a group shrinks onto one value. The search has about 100 starts, and looks for tight groups only from 10 values on |
| The search for a mixture changes the best one it finds | Up to 0.8.0 it could miss the most likely 4 groups with one spread. It now also starts from the best way to cut the values, and tries joining two groups and splitting another. Against a search with 300 random starts on 2000 new sets, it missed 4 of 3000 answers with one spread before and none now, and with spreads of their own 238 before and 150 now. All but 2 of those have a group far narrower than the rest, mostly a few values that happen to lie close together. It takes about twice as long |

### Simulations

| Choice | Why |
|---|---|
| Fixed seed for resampling and simulations | The same question gives the same answer |
| A simulation is given as a closure, and only in the library | It can be anything, also something that uses the tests here. The program would need a language of its own for that |
| The average of equal draws is an error | Something rare that didn't happen yet would be 0 give or take 0. `chance` gives an interval that says how likely it can still be |
| Quantiles of a simulation have an interval from one draw to another | It holds for every distribution. With 100 to 1,000 draws from an exponential distribution, 95% intervals for its median and its 0.9 quantile held the truth 95% to 97% of the time |

## Numbers

Tails come from continued fractions and series on the side that is small, multiplied by Loader's form of the
density. That keeps about 13 digits, also at 1e-250 and with a million degrees of freedom.
`tools/update_dist_answers.py` works out the same with 340 digits to check it.

`Regression` splits the columns into directions at right angles, and then solves again for what rounding left over.
On NIST's eight harder sets every coefficient has at least 14 digits of the exact answer for the numbers as stored.
On the hardest, a polynomial of degree 10, R's `lm` gets 7 and statsmodels none. The errors of its coefficients
have 8 digits, because they are not solved for again.

`tools/verify` compares about 5,000 cases with R, Python and NIST's certified data. Where they disagree, exact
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

For Cox regression it found that the interval of a prediction far outside the data was not a number, and for smooth curves that a
width near the largest number there is gave a range without end.

`--fresh N` compares new random data, since the 5,000 cases stay the same and only show what was wrong once. In its first
sets R's search for a negative binomial distribution ran off to sizes of a billion, `afex` left out its correction, and `lm` and
statsmodels lost digits far from 0. bstats was wrong twice: an interval from ranks was wider than needed when
`1 - level` rounds down, as at 80%, and Levene's test rounded a median between two values far from 0.
Our own reference for Poisson regression also stopped short on counts that vary 250 times or more as much as independent
events. `settle.py` decides there, with 120 digits.

It also found a perfect split with an absurd answer instead of an error. How the search for coefficients goes can't tell a split
from a likelihood that is only very flat, whatever the limit. So when it gets that flat, `way_out` in `lib/likelihood.blood` decides
by itself, with least squares. What is not split, but still lost in rounding, is `too_flat`, and so is the end of an interval that
was called open before without having been shown to be. On 39,777 random regressions this agrees with linear programming
every time, and none is too flat. Of 545,000 made to be hard, with values
thousands of times further out than the rest, 38 are too flat, and 4 that are split by exact fractions still get an answer.

Posteriors are integrals without a formula. `slices` climbs to the peak of what is to be integrated, puts places around it that get
further apart, and halves the step until the area stays the same. `tools/bayes.py` works out the same from the definition,
over a grid of every spread and every true value. R's `BayesFactor` and `asht` agree with both, as far as their own integrals go.
For a correlation the library adds up Hotelling's series, and the reference integrates Fisher's formula instead.

Two limits come from there. Methods that square values take them up to 1e60, with differences down to 1e-60, and
fail with `extreme` outside of that instead of giving an answer that lost its digits. All others go up to 1e300.

## Speed

A model has many answers: one for each column, each with two ends of an interval that are searched for, and a check for a curve. They don't
depend on each other, so the program works them out on several cores, and writes them in the same order as before. The library stays
on one, because whoever calls it knows better what else is running.

Each answer that is being worked out needs a copy of the columns. For a million rows with 20 of them, 20 at once took 21 seconds and 13 GB, and 4 took
23 seconds and 5 GB. So how many run together depends on the size of the data, up to about 4 GB (`at_once` in `cli/ready.blood`).

| With 20 columns | 100,000 rows | 1,000,000 rows |
|---|---|---|
| `fit --is` | 1.8 s, 1.3 GB | 22 s, 5 GB |
| `fit --several` | 48 s, 5 GB | can need more memory than there is |

## Not here yet

The program says so when options don't go together.

- **Rows of the same subject**: ordered categories, categories without an order, amounts and waits. For yes or no, counts and trials: several kinds of
  subject, slopes that vary, and differences in chances.
- **Categories without an order**: curves and interactions.
- **Interactions** with a curve, and two categories by ranks.
- **`--start`** with waits, trials, exposures, ordered categories and kinds without an order.
- **Beliefs** about regressions with several predictors.
- **Equivalence of proportions**, other than with `--bayes`.
- **Distributions**: fitting beta and uniform ones, and how uncertain the parameters of a fitted one are.
- **Waits**: subjects that are seen from later on, predictors that change over time, and several kinds of event.

Another regression that compares likelihoods needs an `Outcome` for `lib/likelihood.blood`, which says how surprising a
value is and how that changes, or `Outcomes` when rows depend on each other, as in Cox regression.
