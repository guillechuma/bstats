# References

The papers and books behind each method. `bstats guide methods` says how each one is used here, and [design.md](design.md) why it was chosen.

## Means

| Method | Source |
|---|---|
| Welch's t-test | Welch (1947), The generalization of 'Student's' problem when several different population variances are involved. *Biometrika* 34, 28–35. [doi](https://doi.org/10.1093/biomet/34.1-2.28) |
| Welch's test as the default | Delacre, Lakens and Leys (2017), Why psychologists should by default use Welch's t-test instead of Student's t-test. *International Review of Social Psychology* 30, 92–101. [doi](https://doi.org/10.5334/irsp.82) |
| Hedges' g | Hedges (1981), Distribution theory for Glass's estimator of effect size and related estimators. *Journal of Educational Statistics* 6, 107–128. [doi](https://doi.org/10.3102/10769986006002107) |
| Hedges' g with Welch's test | Delacre, Lakens, Ley, Liu and Leys (2021), Why Hedges' g\*s based on the non-pooled standard deviation should be reported with Welch's t-test. Preprint. [doi](https://doi.org/10.31234/osf.io/tu6mp). The factor for small samples is the one in the authors' package [deffectsize](https://github.com/mdelacre/deffectsize) |
| Welch's analysis of variance | Welch (1951), On the comparison of several mean values: an alternative approach. *Biometrika* 38, 330–336. [doi](https://doi.org/10.1093/biomet/38.3-4.330) |
| Welch and James's test for two categories | Johansen (1980), The Welch-James approximation to the distribution of the residual sum of squares in a weighted linear regression. *Biometrika* 67, 85–92. [doi](https://doi.org/10.1093/biomet/67.1.85) |
| Repeated measurements | Greenhouse and Geisser (1959), On methods in the analysis of profile data. *Psychometrika* 24, 95–112. [doi](https://doi.org/10.1007/bf02289823) |
| Equivalence by two one-sided tests | Schuirmann (1987), A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics* 15, 657–680. [doi](https://doi.org/10.1007/bf01068419) |

## Ranks

| Method | Source |
|---|---|
| Mann-Whitney test | Mann and Whitney (1947), On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics* 18, 50–60. [doi](https://doi.org/10.1214/aoms/1177730491) |
| Signed-rank test | Wilcoxon (1945), Individual comparisons by ranking methods. *Biometrics Bulletin* 1, 80. [doi](https://doi.org/10.2307/3001968) |
| Median differences and changes | Hodges and Lehmann (1963), Estimates of location based on rank tests. *Annals of Mathematical Statistics* 34, 598–611. [doi](https://doi.org/10.1214/aoms/1177704172) |
| Kruskal-Wallis test | Kruskal and Wallis (1952), Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association* 47, 583–621. [doi](https://doi.org/10.1080/01621459.1952.10483441) |
| Friedman test | Friedman (1937), The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association* 32, 675–701. [doi](https://doi.org/10.1080/01621459.1937.10503522) |
| Intervals for Spearman's correlation | Bonett and Wright (2000), Sample size requirements for estimating Pearson, Kendall and Spearman correlations. *Psychometrika* 65, 23–28. [doi](https://doi.org/10.1007/bf02294183) |

## Proportions

| Method | Source |
|---|---|
| Interval for a proportion | Wilson (1927), Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22, 209–212. [doi](https://doi.org/10.1080/01621459.1927.10502953) |
| Interval for a difference | Newcombe (1998), Interval estimation for the difference between independent proportions: comparison of eleven methods. *Statistics in Medicine* 17, 873–890. [doi](https://doi.org/10.1002/%28SICI%291097-0258%2819980430%2917:8%3C873::AID-SIM779%3E3.0.CO;2-I) |
| Test of a difference against something other than 0 | Farrington and Manning (1990), Test statistics and sample size formulae for comparative binomial trials with null hypothesis of non-zero risk difference or non-unity relative risk. *Statistics in Medicine* 9, 1447–1454. [doi](https://doi.org/10.1002/sim.4780091208) |
| Interval for a ratio of proportions | Koopman (1984), Confidence intervals for the ratio of two binomial proportions. *Biometrics* 40, 513–517. [doi](https://doi.org/10.2307/2531405) |
| McNemar's test with a mid-p value | Fagerland, Lydersen and Laake (2013), The McNemar test for binary matched-pairs data: mid-p and asymptotic are better than exact conditional. *BMC Medical Research Methodology* 13, 91. [doi](https://doi.org/10.1186/1471-2288-13-91) |
| Interval for a change in a proportion | Tango (1998), Equivalence test and confidence interval for the difference in proportions for the paired-sample design. *Statistics in Medicine* 17, 891–908. [doi](https://doi.org/10.1002/%28SICI%291097-0258%2819980430%2917:8%3C891::AID-SIM780%3E3.0.CO;2-B) |
| Chi-squared test, also against known proportions | Pearson (1900), On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine* 50, 157–175. [doi](https://doi.org/10.1080/14786440009463897) |
| Fisher's exact test | Fisher (1935), The logic of inductive inference. *Journal of the Royal Statistical Society* 98, 39. [doi](https://doi.org/10.2307/2342435) |

## Regression

| Method | Source |
|---|---|
| Interval for a correlation | Fisher (1921), On the "probable error" of a coefficient of correlation deduced from a small sample. *Metron* 1, 3–32 |
| Logistic regression | Cox (1958), The regression analysis of binary sequences. *Journal of the Royal Statistical Society B* 20, 215–232. [doi](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x) |
| Counts, trials and amounts (generalized linear models) | Nelder and Wedderburn (1972), Generalized linear models. *Journal of the Royal Statistical Society A* 135, 370. [doi](https://doi.org/10.2307/2344614) |
| Several categories, and McFadden's R² | McFadden (1974), Conditional logit analysis of qualitative choice behavior. In Zarembka (editor), *Frontiers in Econometrics*, 105–142. Academic Press |
| Curves | Harrell (2015), *Regression Modeling Strategies*, 2nd edition. Springer. [doi](https://doi.org/10.1007/978-3-319-19425-7) |
| Counts and trials that measure their own spread | Wedderburn (1974), Quasi-likelihood functions, generalized linear models, and the Gauss-Newton method. *Biometrika* 61, 439–447. [doi](https://doi.org/10.1093/biomet/61.3.439) |
| Negative binomial regression | Lawless (1987), Negative binomial and mixed Poisson regression. *Canadian Journal of Statistics* 15, 209–225. [doi](https://doi.org/10.2307/3314912) |
| Proportional odds regression | McCullagh (1980), Regression models for ordinal data. *Journal of the Royal Statistical Society B* 42, 109–127. [doi](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x) |
| Test of proportional odds | Peterson and Harrell (1990), Partial proportional odds models for ordinal response variables. *Applied Statistics* 39, 205–217. [doi](https://doi.org/10.2307/2347760) |
| Differences in chances | Muller and MacLehose (2014), Estimating predicted probabilities from logistic regression: different methods correspond to different target populations. *International Journal of Epidemiology* 43, 962–970. [doi](https://doi.org/10.1093/ije/dyu029) |
| Deviance R² | Cameron and Windmeijer (1997), An R-squared measure of goodness of fit for some common nonlinear regression models. *Journal of Econometrics* 77, 329–342. [doi](https://doi.org/10.1016/s0304-4076%2896%2901818-0) |
| Mixed models with few subjects | Kenward and Roger (1997), Small sample inference for fixed effects from restricted maximum likelihood. *Biometrics* 53, 983–997. [doi](https://doi.org/10.2307/2533558) |
| How far subjects are apart (median odds ratio) | Larsen and Merlo (2005), Appropriate assessment of neighborhood effects on individual health. *American Journal of Epidemiology* 161, 81–88. [doi](https://doi.org/10.1093/aje/kwi017) |
| Taking the starting value into account | Vickers and Altman (2001), Analysing controlled trials with baseline and follow up measurements. *BMJ* 323, 1123–1124. [doi](https://doi.org/10.1136/bmj.323.7321.1123) |

## Waits

| Method | Source |
|---|---|
| The curve | Kaplan and Meier (1958), Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association* 53, 457–481. [doi](https://doi.org/10.1080/01621459.1958.10501452) |
| Its interval | Fay, Brittain and Proschan (2013), Pointwise confidence intervals for a survival distribution with small samples or heavy censoring. *Biostatistics* 14, 723–736. [doi](https://doi.org/10.1093/biostatistics/kxt016). The mid-p form: Fay and Brittain (2016), Finite sample pointwise confidence intervals for a survival distribution with right-censored data. *Statistics in Medicine* 35, 2726–2740. [doi](https://doi.org/10.1002/sim.6905) |
| Log-rank test | Peto and Peto (1972), Asymptotically efficient rank invariant test procedures. *Journal of the Royal Statistical Society A* 135, 185. [doi](https://doi.org/10.2307/2344317) |
| Cox regression | Cox (1972), Regression models and life-tables. *Journal of the Royal Statistical Society B* 34, 187–202. [doi](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) |
| Ties in it | Efron (1977), The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association* 72, 557–565. [doi](https://doi.org/10.1080/01621459.1977.10480613) |
| Whether hazard ratios are steady | Grambsch and Therneau (1994), Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika* 81, 515–526. [doi](https://doi.org/10.1093/biomet/81.3.515) |
| R² from events | O'Quigley, Xu and Stare (2005), Explained randomness in proportional hazards models. *Statistics in Medicine* 24, 479–489. [doi](https://doi.org/10.1002/sim.1946) |
| Average waits up to a time | Royston and Parmar (2013), Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome. *BMC Medical Research Methodology* 13, 152. [doi](https://doi.org/10.1186/1471-2288-13-152) |
| Planning | Schoenfeld (1983), Sample-size formula for the proportional-hazards regression model. *Biometrics* 39, 499. [doi](https://doi.org/10.2307/2531021) |

## Beliefs

| Method | Source |
|---|---|
| Means | Rouder, Speckman, Sun, Morey and Iverson (2009), Bayesian t tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review* 16, 225–237. [doi](https://doi.org/10.3758/pbr.16.2.225) |
| Correlations | Ly, Verhagen and Wagenmakers (2016), Harold Jeffreys's default Bayes factor hypothesis tests. *Journal of Mathematical Psychology* 72, 19–32. [doi](https://doi.org/10.1016/j.jmp.2015.06.004) |
| Slopes | Liang, Paulo, Molina, Clyde and Berger (2008), Mixtures of g priors for Bayesian variable selection. *Journal of the American Statistical Association* 103, 410–423. [doi](https://doi.org/10.1198/016214507000001337) |

## Data and the rest

| Method | Source |
|---|---|
| Quantiles (type 7) | Hyndman and Fan (1996), Sample quantiles in statistical packages. *The American Statistician* 50, 361–365. [doi](https://doi.org/10.1080/00031305.1996.10473566) |
| Width of bins | Freedman and Diaconis (1981), On the histogram as a density estimator: L2 theory. *Zeitschrift für Wahrscheinlichkeitstheorie und verwandte Gebiete* 57, 453–476. [doi](https://doi.org/10.1007/bf01025868) |
| Width of a smooth curve | Silverman (1986), *Density Estimation for Statistics and Data Analysis*. Chapman and Hall. [doi](https://doi.org/10.1201/9781315140919) |
| Normality | Shapiro and Wilk (1965), An analysis of variance test for normality (complete samples). *Biometrika* 52, 591–611. [doi](https://doi.org/10.1093/biomet/52.3-4.591). The version here: Royston (1995), Remark AS R94. *Applied Statistics* 44, 547. [doi](https://doi.org/10.2307/2986146) |
| Equal spreads | Brown and Forsythe (1974), Robust tests for the equality of variances. *Journal of the American Statistical Association* 69, 364–367. [doi](https://doi.org/10.1080/01621459.1974.10482955) |
| Correction for several comparisons | Holm (1979), A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6, 65–70 |
| The same for the false discovery rate | Benjamini and Hochberg (1995), Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society B* 57, 289–300. [doi](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) |
| Comparing mixtures (BIC) | Schwarz (1978), Estimating the dimension of a model. *Annals of Statistics* 6, 461–464. [doi](https://doi.org/10.1214/aos/1176344136) |
| Comparing distributions (AIC) | Akaike (1974), A new look at the statistical model identification. *IEEE Transactions on Automatic Control* 19, 716–723. [doi](https://doi.org/10.1109/tac.1974.1100705) |
| Bootstrap | Efron (1979), Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7, 1–26. [doi](https://doi.org/10.1214/aos/1176344552) |

## Without a paper behind it

One choice rests on simulations made for bstats and not on a publication: `fit --subject` with `--counts` or `--of` also measures how much rows of the
same subject vary, and tests with Student's t and F. R's `glmer` has no such option. `--spread poisson` or `--spread binomial` gives the usual model.
