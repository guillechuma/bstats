---
name: bstats
description: Statistics on a CSV or TSV file with the bstats command. Use to summarize columns, compare groups (t-test, Mann-Whitney, one- and two-way ANOVA, Kruskal-Wallis), test categories or counts (chi-squared, Fisher), test before and after (numbers, or yes and no with McNemar) or repeated measurements, check normality and equal spread (Shapiro-Wilk, Levene), plan a sample size or power, get a confidence interval for a mean or a proportion, correlate, fit a line or a regression with several predictors, predict a yes or no (logistic regression), compare how often something happens or model counts and rates (Poisson regression), ask whether one effect depends on another (interaction), compare groups while taking other columns into account, correct p-values for multiple testing, find which distribution values look like (fit normal, log-normal, gamma, Weibull, Poisson and others), look up a probability or quantile (normal, t, binomial, Poisson and others), or draw random values.
---

# bstats

1. Run `bstats guide quick`, then `bstats guide choose` to match the question to a command. Done when you can name the command and what one row of the data stands for.
2. Run `bstats describe FILE`. Done when every column you will use is listed with the type, groups and missing values you expect.
3. Run the command. Pick the method from the question and the summary, before seeing a p-value.
4. Report the estimate with its interval and unit first, then p (`p_adjusted` when present). Done when every entry in `notes` is either dealt with or passed on to the user.

`bstats guide reports` explains each key of the output, and `bstats guide library` how to use the same functions from a Blood program.
