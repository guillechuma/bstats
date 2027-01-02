---
name: bstats
description: Statistics on a CSV or TSV file with the bstats command. Use to summarize columns, compare groups (t-test, Mann-Whitney, ANOVA, Kruskal-Wallis), show that groups are the same (equivalence, TOST), test categories or counts (chi-squared, Fisher), also against known proportions (goodness of fit), compare before and after (paired, McNemar) or repeated measurements, take rows of the same subject, class or plate together (mixed models, also logistic and Poisson), check normality and equal spread, plan a sample size or power, get a confidence interval, answer how probable a difference is with Bayesian statistics (posterior, credible interval, Bayes factor, A/B test), correlate, fit a line, a curve or a regression with several predictors and interactions, predict a yes or no (logistic regression), a grade such as mild or severe (ordinal regression) or one of several categories (multinomial regression) or how many of how many (binomial regression), model counts and rates (Poisson, negative binomial), or costs and other amounts with a long tail (gamma regression), analyze how long until something happens when for some it hasn't yet (survival analysis: Kaplan-Meier, log-rank, Cox regression, hazard ratios), correct p-values for multiple testing, find which distribution values look like (normal, log-normal, gamma, Weibull, Poisson and others), find hidden groups in a column of numbers (Gaussian mixture, bimodal data, clusters), look up a probability or quantile (normal, t, binomial and others), or draw random values.
---

# bstats

Without the `bstats` command, install it first: https://github.com/guillechuma/bstats#install

1. Run `bstats guide quick`, then `bstats guide choose` to match the question to a command. Done when you can name the command and what one row of the data stands for.
2. Run `bstats describe FILE`. Done when every column you will use is listed with the type, groups and missing values you expect.
3. Run the command, with `--text` when sentences are enough. Pick the method from the question and the summary, before seeing a p-value.
4. Run `bstats guide mistakes`, and read its first part and the one for your command. Done when none of them applies, or you have dealt with it.
5. Report the estimate with its interval and unit first, then p (`p_adjusted` when present). Done when every entry in `notes` is either dealt with or passed on to the user.

`bstats guide reports` explains each key of the output, and `bstats guide library` how to use the same functions from a Blood program. `bstats guide terms` has the standard name for each word it uses, for a report to experts.
