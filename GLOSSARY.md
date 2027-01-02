# bstats

The words bstats uses for statistical questions and their answers, where a word has several meanings
elsewhere or several words have the same one. Where books have another name for the same idea, it is given as the
standard term: fine in a sentence for experts, and next to ours the first time in help and guides.

## Data

**Observation**:
One independent thing that was measured, which is one row. Two rows about the same subject are not two observations.
_Avoid_: Sample, record, data point

**Sample**:
All the observations at hand, taken from a larger population that the question is really about.
_Avoid_: Using it for a single value

**Group**:
The observations that share a value in one column.
_Avoid_: Class, level, arm

**Pair**:
Two measurements of the same subject.
_Avoid_: Using it for two groups being compared, which is a comparison

**Crosstab**:
The number of observations with each combination of two sets of categories.
_Standard term_: Contingency table
_Avoid_: Pivot table

**Table of counts**:
A file where a row stands for several observations, and a column says for how many, or has the count of one category.
_Standard term_: Aggregated or grouped data, frequency weights

**Subject**:
Whoever or whatever is measured. One subject measured several times is one observation.
A class, a plate or a question can be one too, when rows that share it are alike.
_Standard term_: Cluster, or level of a grouping factor. Its random effect is its **base**
_Avoid_: Participant, sample, case

**Joined subject**:
A subject that only several columns together tell apart, such as a site and a patient number that starts again at every site.
_Avoid_: Composite key, nested subject

**Condition**:
What a row has to be like, such as `age>=65`. In the place of a column it is a yes or a no for each row.
_Standard term_: Dichotomized variable, when it splits a number at a limit
_Avoid_: Filter, which is only one use of it

**New column**:
One that `--new` works out from others for each row, such as `wage/hours`. Where that has no answer, it is missing.
_Standard term_: Derived or transformed variable
_Avoid_: Feature, and made column, which is the one of a condition

**Kind of subject**:
One of several ways in which rows belong together, such as by pupil and by class. They can lie inside each other or cross.
_Standard term_: Grouping factor
_Avoid_: Level

**Base**:
How much higher or lower a subject is than others that are alike in every predictor.
_Standard term_: Random intercept
_Avoid_: Level, which is of an interval

**Varying**:
Of a predictor: what it does differs from subject to subject, so each has a slope of its own around the one for all.
_Standard term_: Random slope

**Subject in the middle**:
One with a base of 0, so half of all subjects have a higher chance or rate. For chances and rates it is not the average over all subjects.
_Standard term_: Conditional prediction
_Avoid_: Typical subject

**Ratio for one subject**:
How many times higher the odds or rate of a subject get, or those of another that is alike. For odds it is further from 1 than the ratio of averages over all subjects.
_Standard term_: Conditional or subject-specific effect. Between averages: marginal or population-averaged

**Apart**:
Of odds or rates: how many times those of one subject are those of another that is alike in every predictor, or more, in half of all pairs.
_Standard term_: Median odds ratio

**Share**:
A part of a whole that is not a count of observations, from 0 to 1, such as the variation that a predictor accounts for, or how much of a mixture is one hidden group.
Of a kind of subject: how much of the variation that the predictors leave is between its subjects, and not inside them.
_Standard term_: For a kind of subject, intraclass correlation, ICC
_Avoid_: Using it for a proportion of observations

**Time**:
One of several occasions on which the same subjects are measured.
_Avoid_: Condition, level, group

**Wait**:
How long it takes a subject to have an event, or how long the subject was seen without having it.
_Standard term_: Survival time, time to event
_Avoid_: Duration

**Open**:
Of a wait: the event had not happened when the subject was last seen, so the real wait is at least this long.
_Standard term_: Censored
_Avoid_: Incomplete, missing

**Within**:
Only comparing subjects that share a value in another column, such as a hospital, because how soon things happen can be anything from one to the next.
_Standard term_: Strata, stratification
_Avoid_: Blocks, taking into account, which is what a predictor does

**Still waiting**:
Not having had the event after a given time. The proportion that is still waiting starts at 1 and only goes down.
_Standard term_: Survival
_Avoid_: Surviving

**Predictor**:
A column that y is worked out from, together with the others.
_Standard term_: Independent variable, covariate
_Avoid_: Feature

**Category**:
A column that says which group a row is in, as opposed to a number. As y, it is what the odds are about.
_Standard term_: Factor
_Avoid_: Dummy variable

**Ordered category**:
One of several that go from low to high, without a distance between them, such as none, mild and severe. From each to the next is a **step**.
_Standard term_: Ordinal variable
_Avoid_: Level, grade, which only some of them are

**Curve**:
A smooth relation between a number and y that can bend, unlike a straight line. The places where it can bend are its **knots**.
_Standard term_: Spline
_Avoid_: Nonlinear effect

**Combination**:
A group of one category together with a group of another, such as treated women.
_Avoid_: Cell

**Reference group**:
The group of a category that the other ones are compared with.
_Standard term_: Baseline or reference level
_Avoid_: Baseline alone, which is also a time

**Starting value**:
What a subject had before anything was done to it, such as its pain at week 0. Subjects that started the same can be compared later.
_Standard term_: Baseline value. Taking it into account is baseline adjustment, or analysis of covariance (ANCOVA)
_Avoid_: Baseline alone, which is also a reference group

**Missing**:
A value that is known to be absent, unless `--missing` says what an empty cell means. Unexpected text among numbers is not missing, it is a mistake in the data.
_Avoid_: Null, invalid

**Outlier**:
A value more than 1.5 times the width of the middle half away from that half. It is unusual, not wrong.
When that half is a single value, there is no telling.
_Avoid_: Error, bad value

## Answers

**Finding**:
The whole answer of a test: an estimate with its interval, a p-value and usually an effect size.
_Avoid_: Result, significant result

**Chance**:
How often something with these values of the predictors would be a yes, from 0 to 1. It is worked out by a model, and a proportion is counted.
_Avoid_: Risk, odds

**Separated**:
Predictors tell yes from no without a mistake, or who has an event first, or set apart rows where nothing ever happens. The ratio that fits best is then 0 or infinite.
_Standard term_: Complete or quasi-complete separation
_Avoid_: Perfect prediction, which sounds like good news

**Too flat**:
The outcomes are about as likely over a very wide range of coefficients, so rounding hides which ones fit best. There is an answer, unlike with separated predictors, but not one that can be trusted.
_Avoid_: Not converged, singular

**Concordance**:
How often a random yes gets a higher chance than a random no, the higher of two ordered categories higher odds, or the one of two subjects who has the event first a higher hazard. 0.5 is guessing and 1 is always.
_Standard term_: C-statistic, AUC

**Overall test**:
A test of whether there is any difference or relation at all, among several groups or categories. It has no estimate, and doesn't say where the difference is.
_Standard term_: Omnibus test
_Avoid_: Global test

**Interaction**:
What one category or predictor does depends on another one. Between two categories it is a difference between differences. That can depend on a third one in turn.
_Standard term_: The same. Effect modification is close, but is about one cause whose effect differs between groups
_Avoid_: Synergy

**Contrast**:
A weighted difference between the means of several groups, with weights that add up to 0.
_Standard term_: Planned comparison

**Measure**:
What an estimate is about, such as a mean, a difference between means, or a correlation.
_Avoid_: Metric, parameter

**Estimate**:
The value of a measure worked out from the sample, as opposed to the true value in the population.
_Avoid_: Result, statistic

**Standard error**:
How far an estimate typically is from the true value. It shrinks with more observations, and the standard deviation doesn't.
_Avoid_: Error alone, standard deviation

**Interval**:
A confidence interval: a range made by a method that catches the true value in a given share of samples, its level.
_Standard term_: Confidence interval
_Avoid_: Range, error bar, margin, which is chosen beforehand, credible interval, which is about beliefs

**Level**:
How often the method behind an interval catches the true value, such as 0.95.
_Standard term_: Confidence level, 1 - alpha
_Avoid_: Alpha, significance level, certainty

**Effect size**:
How large a difference or relation is without its unit, so that it can be compared across subjects.
_Avoid_: Effect alone, importance

**Difference**:
The first group minus the second, or after minus before. A positive one means the first, or after, is higher.
_Avoid_: Change, for groups that are not pairs

**Median difference**:
Between groups, the median of every difference between a value of one and a value of the other. It is not the difference between their two medians.
_Standard term_: Hodges-Lehmann estimate
_Avoid_: Difference in medians

**Superiority**:
How often a random value of the first group is above one of the second, with half of the ties. 0.5 is no difference. It says nothing about being better.
_Standard term_: Probability of superiority, common language effect size
_Avoid_: Using it for a study that has to show that something is better

**Coefficient**:
How much y changes for 1 more of a predictor, with the other predictors equal. For a category, the difference with the reference group.
_Avoid_: Effect, beta, weight

**Gained and lost**:
For yes or no before and after: the subjects who went from no to yes, and those who went from yes to no.
_Standard term_: Discordant pairs

**Overlap**:
How far a predictor can be worked out from the other ones. The more, the wider its interval.
_Standard term_: Collinearity
_Avoid_: Confounding, which is about causes

**Geometric mean**:
The middle of values that differ by factors: twice as much and half as much are equally far from it. Only for values above 0.
_Avoid_: Log mean

**Quantile**:
The value with a given share of the others below it. The median is the one for 0.5.
_Avoid_: Percentile, which counts from 0 to 100

**Spread**:
How far values typically are from their middle. The standard deviation measures it.
_Avoid_: Variability, scatter, and dispersion, which is about counts

**Density**:
How common values are around each place, as a smooth curve over the data itself. Its **width** is how far each value counts for its neighborhood.
_Standard term_: Kernel density estimate, its bandwidth
_Avoid_: Distribution

**Distribution**:
How likely each value is, as a rule with a few parameters such as a mean. The normal, binomial and gamma distributions are some.
_Avoid_: Using it for the histogram of a sample

**Random value**:
A number drawn from a distribution. The same seed gives the same ones.
_Avoid_: Sample

**Simulation**:
Letting something with chance in it happen many times by given rules, to see what to expect. Each time is a **draw**.
_Standard term_: Monte Carlo
_Avoid_: Iteration, replicate, and trial, which is a hit or a miss

**Simulation error**:
How far an answer can be from what endlessly many draws would give. It says nothing about whether the rules describe the real thing.
_Avoid_: Using it for the uncertainty of data

**Mixture**:
A distribution made of several normal ones, each for a share of the whole.
_Standard term_: Gaussian mixture model
_Avoid_: Blend, GMM

**Hidden group**:
One of the normal distributions in a mixture: a group that no column says, and that may not be real.
_Standard term_: Component
_Avoid_: Cluster, class

**BIC**:
How badly a model describes the data, with a penalty for every parameter that grows with the number of values. Only differences between models of the same data mean something, and the lowest is best.
_Avoid_: Turning its sign around, as some programs do

**Fitted**:
Of a distribution: with the parameters that make the data as likely as possible. It says nothing about whether it describes them well.
_Avoid_: Using it for a good fit

**Gap**:
The largest difference, for any value, between the proportion of the data up to it and the probability that a distribution gives to that.
_Standard term_: Kolmogorov-Smirnov statistic
_Avoid_: Distance

**Normal**:
Following the bell curve that is fixed by a mean and a standard deviation. It says nothing about being usual or healthy.
_Avoid_: Gaussian, parametric

**Normal score**:
Where a value of a given rank is expected if the data were normal, in standard deviations from the mean.
_Avoid_: Z-score, which is about the value itself

**Proportion**:
The part of observations that have a certain value, from 0 to 1.
_Avoid_: Share, rate, percentage

**Known proportion**:
A proportion from outside the data, such as from a census, that the one in the data is compared with. It has no uncertainty of its own.
_Standard term_: Expected or hypothesized proportion, and goodness of fit for the test of several
_Avoid_: Expected proportion, because an expected count is worked out

**Ratio of proportions**:
One proportion divided by another: how many times as often something happens in one group as in the other. 1 is no difference.
_Standard term_: Risk ratio, relative risk
_Avoid_: Using it for an odds ratio, which is further from 1

**Odds**:
How often something happens, divided by how often it doesn't. A chance of 80% is odds of 4. With several categories, how often it is one of them, divided by how often it is a named other one.
_Avoid_: Using it for a chance

**Odds ratio**:
The odds in one case divided by those in another, such as between the rows of a table or for 1 more of a predictor. 1 is no difference.
_Avoid_: Relative risk, which is a ratio of proportions

**Difference in chances**:
How much higher a chance is in one case than in another, in percentage points, averaged over all rows with everything else about them as it is. From 10% to 15% is 5 points, and not 50%. The same odds ratio is a small difference where a chance is near 0% or 100%, and a large one near 50%.
_Standard term_: Risk difference, average marginal effect
_Avoid_: Marginal effect

**Count**:
How many times something happened, as one value of an observation: 0, 1, 2 and on. The things that are counted are **events**.
_Avoid_: Frequency

**Exposure**:
How long, or how much, a count is about, such as days or kilometers.
_Standard term_: Person-time, offset

**Rate**:
Events for each 1 of exposure, or for each observation when there is no exposure.
_Avoid_: Using it for a proportion

**Rate ratio**:
The rate in one case divided by that in another, such as between groups or for 1 more of a predictor. 1 is no difference.
_Standard term_: Incidence rate ratio
_Avoid_: Relative risk

**Amount**:
A value above 0 whose differences make sense as factors, such as a cost, a duration or a concentration. High ones mostly vary more than low ones.
_Standard term_: Positive, right-skewed variable
_Avoid_: Positive outcome, which sounds like good news

**Mean ratio**:
The mean in one case divided by that in another, such as between groups or for 1 more of a predictor. 1 is no difference.
_Avoid_: Fold change, which is mostly about geometric means

**Variation**:
Of amounts: the standard deviation of rows that are alike in every predictor, with their mean as the unit. 0.5 is a standard deviation of half the mean.
_Standard term_: Coefficient of variation
_Avoid_: Dispersion, which is about counts

**Hazard**:
How often an event happens at a moment, among those still waiting. It can go up and down over time.
_Avoid_: Risk, rate, which is an average over all of the exposure

**Hazard ratio**:
The hazard in one case divided by that in another, such as between groups or for 1 more of a predictor. 1 is no difference, and below 1 is a longer wait.
_Avoid_: Relative risk, times as fast

**Steady**:
Of a hazard ratio: the same at every time. Of the odds ratio of a higher category: the same at every step. One that isn't is an average.
_Standard term_: Proportional hazards, proportional odds
_Avoid_: Parallel lines

**Trial**:
One of the tries that a row is about, which was a **hit** or a miss, such as one of 20 seeds that germinated or not.
_Avoid_: Attempt, success and failure, and using it for a clinical study

**Dispersion**:
How many times as much counts vary around what a model gives as independent events would, or hits as those of independent trials. 1 is as much. More means that events come in clumps, that trials of one row have something in common, or that a predictor is missing.
_Avoid_: Overdispersion, which is only when it is above 1

**Clump**:
Events that come together, because one brings on the next or because some rows have a higher rate than others that look the same. Counts then vary more than those of independent events.
_Avoid_: Cluster, which is a group of rows

**Clumping**:
How much rates differ between rows that are alike in every predictor: their variance, with the square of their average as the unit. 0 is no clumps, and at 1 their standard deviation is as large as their average. The variance of a count is its average plus clumping times the square of that average.
_Standard term_: Alpha of the negative binomial distribution, which is 1 / theta or 1 / size in R
_Avoid_: Dispersion, which is about counts and not rates

## Beliefs

**Prior**:
How likely each true value was before seeing the data. It is chosen, so it is always named with the answer, and so is how much another one would change.
_Avoid_: Assumption, guess

**Flat**:
Of a prior: every value is as likely, for a correlation from -1 to 1. It is a choice like any other, and not the absence of one.
_Standard term_: Uniform or noninformative prior
_Avoid_: Objective, no prior

**Posterior**:
How likely each true value is after seeing the data: the prior, changed by how well each value explains the data.
_Avoid_: Updated belief, distribution alone

**Probability**:
How sure it is that something about the true value holds, such as being above 0, given the data and the prior. A p-value is not one.
_Avoid_: Chance, which is how often something happens, and confidence, likelihood

**Credible interval**:
A range that holds the true value with a given probability, its level, given the data and the prior.
_Avoid_: Interval alone, which is a confidence interval

**Bayes factor**:
How many times as probable the data is with a difference, or a relation, as without one. It says how much the data should change a belief, not what to believe, and it depends on the prior far more than a probability or an interval does. The two can point in different directions.
_Avoid_: Probability of a difference, odds

## Evidence

**Against**:
The true value that a test takes for granted, to see how surprising the data then is. Usually 0.
_Standard term_: Null hypothesis, null value

**P-value**:
How often data at least this extreme would turn up if the true value were the one tested against. It is not the chance that there is no difference.
_Avoid_: Significance, probability of being wrong

**Tail**:
The direction in which data counts as extreme: greater, less, or both.
_Standard term_: Alternative hypothesis
_Avoid_: Side

**Margin**:
The largest difference that doesn't matter. It comes from the subject, not from the data.
_Standard term_: Equivalence bounds
_Avoid_: Tolerance, error margin

**Equivalence**:
The true difference is within the margin, so groups are the same for all that matters. A high p-value of an ordinary test doesn't show it.
_Avoid_: No difference, not significant

**Power**:
How often a test would find a difference of a given size if it is really there. It belongs to a plan, not to finished data.
_Avoid_: Sensitivity, observed power

**Comparison**:
One question put to the data with a test. Several at once need a correction.
_Avoid_: Pair, contrast

**Adjusted p-value**:
A p-value corrected for the number of comparisons made together. It is read against the same limit as an ordinary one.
_Avoid_: Q-value, corrected alpha

**Note**:
Something about the data or the method that could change how a finding should be read.
_Avoid_: Warning, error
