# What R and its packages answer. Only their own functions, no formulas of ours, apart from two places that say why.
.libPaths(c("/v/rlib", .libPaths())); suppressMessages({library(jsonlite); library(parallel)}); options(warn=-1)
C <- fromJSON("/v/cases.json", simplifyVector=FALSE); mine <- fromJSON("/v/bstats.json", simplifyVector=FALSE); X <- setNames(lapply(mine, function(m) setNames(m$values, unlist(m$keys))), sapply(mine, `[[`, "id"))
n1 <- function(x) as.numeric(unlist(x)); alt <- c(two_sided="two.sided", less="less", greater="greater")
hedges <- function(...) effectsize::hedges_g(..., ci=NULL, verbose=FALSE)[[1]]
run <- function(c) { o <- list(); lib <- "R"
  put <- function(...) { v <- list(...); for (k in names(v)) o[[paste0(lib, "|", k)]] <<- as.numeric(v[[k]])[1] }
  go <- function(name, e) tryCatch(force(e), error=function(x) o[[paste("error|", name, substr(conditionMessage(x),1,70))]] <<- 0)
  k <- c$kind; t <- alt[[c$tail]]; lv <- c$level; a <- n1(c$a); b <- n1(c$b); q <- n1(c$q)
  tt <- function(p, r, value) { put_(p, value=value, p=r$p.value, stat=r$statistic, df=r$parameter, low=r$conf.int[1], high=r$conf.int[2], se=r$stderr) }
  put_ <- function(.pre, ...) { v <- list(...); for (k in names(v)) o[[paste0(lib, "|", .pre, ".", k)]] <<- as.numeric(v[[k]])[1] }
  # When leaving out one more pair gives exactly the level asked for, R's quantile stops a pair early, which is also valid but wider.
  ends <- function(pairs, below, ci) { q <- (1-lv)/(if (t=="two.sided") 2 else 1); k <- which(abs(below(0:(length(pairs)-1)) - q) < 1e-12); if (length(k)) ifelse(is.finite(ci), c(pairs[k[1]], rev(pairs)[k[1]]), ci) else ci }
  dec <- if (length(a)) max(abs(a - round(a, 6))) == 0 else FALSE
  if (k=="describe") { put(mean=mean(a), var=var(a), sd=sd(a), se=sd(a)/sqrt(length(a)), mad=mad(a, constant=1), iqr=IQR(a))
    for (i in seq_along(q)) o[[paste0("R|q", i-1)]] <- as.numeric(quantile(a, q[i])); r <- rank(a); for (i in seq_len(min(60,length(a)))) o[[paste0("R|rank", i-1)]] <- r[i]
    if (min(a) > 0) { g <- t.test(log(a)); put_("geo", value=exp(g$estimate), low=exp(g$conf.int[1]), high=exp(g$conf.int[2]), sd=exp(sd(log(a)))) }
    lib <- "e1071"; if (length(a) > 3) put(skew=e1071::skewness(a, type=2), kurt=e1071::kurtosis(a, type=2)) }
  if (k=="one") { r <- t.test(a, mu=c$against, alternative=t, conf.level=lv); tt("t", r, r$estimate); lib <- "effectsize"; go("g", put_("t", effect=hedges(a, mu=c$against))) }
  if (k=="two") { r <- t.test(a, b, alternative=t, conf.level=lv); tt("welch", r, r$estimate[1]-r$estimate[2]); r <- t.test(a, b, var.equal=TRUE, alternative=t, conf.level=lv); tt("pooled", r, r$estimate[1]-r$estimate[2])
    lib <- "effectsize"; go("g", { g <- hedges(a, b); put_("welch", effect=g); put_("pooled", effect=g) }); lib <- "R"
    r <- wilcox.test(a, b, alternative=t, conf.int=TRUE, conf.level=lv); ex <- length(a) < 50 && length(b) < 50 && !anyDuplicated(c(a, b)); lib <- "R"; put_("mw", p=r$p.value, stat=r$statistic); lib <- if (ex) "R" else "R (search)"; e <- if (ex) ends(sort(outer(a, b, "-")), function(k) pwilcox(k, length(a), length(b)), r$conf.int) else r$conf.int; put_("mw", value=r$estimate, low=e[1], high=e[2])
    lib <- "effectsize"; go("cles", put_("mw", effect=(effectsize::rank_biserial(a, b, ci=NULL, verbose=FALSE)[[1]]+1)/2)) }
  if (k=="pairs") { r <- t.test(b, a, paired=TRUE, alternative=t, conf.level=lv); tt("paired", r, r$estimate); lib <- "effectsize"; go("g", put_("paired", effect=hedges(b - a))); lib <- "R"
    # As many decimals as the largest value still has. Then equal changes of decimals tie, and tiny ones still count.
    d <- round(b - a, 14 - ceiling(log10(max(abs(c(a, b)), 1)))); ex <- length(d) < 50 && !any(d==0) && !anyDuplicated(abs(d)); if (ex) d <- b - a; r <- wilcox.test(d, alternative=t, conf.int=TRUE, conf.level=lv); put_("signed", p=r$p.value, stat=r$statistic); lib <- if (ex) "R" else "R (search)"; e <- if (ex) ends(sort(outer(d, d, "+")[lower.tri(diag(length(d)), TRUE)]/2), function(k) psignrank(k, length(d)), r$conf.int) else r$conf.int; put_("signed", value=r$estimate, low=e[1], high=e[2]); lib <- "R"
    go("pearson", { r <- cor.test(a, b, alternative=t, conf.level=lv); put_("pearson", value=r$estimate, p=r$p.value, stat=r$statistic, df=r$parameter, low=r$conf.int[1], high=r$conf.int[2]) })
    # R counts every order up to 9 pairs without ties. bstats does up to 12, also with ties, and exact.py checks those.
    n <- length(a); ties <- anyDuplicated(a) || anyDuplicated(b); r <- cor.test(a, b, method="spearman", exact=n < 10 && !ties, alternative=t); put_("spearman", value=r$estimate)
    if (n > 12 || (n < 10 && !ties)) put_("spearman", p=r$p.value); if (n <= 12) put_("spearman", stat=sum((rank(a)-rank(b))^2)); full <- abs(r$estimate) > 1-6/(n^3-n)
    lib <- "statpsych"; if (!full) go("spear", { r <- statpsych::ci.spear(if (t=="two.sided") 1-lv else 2*(1-lv), a, b); put_("spearman", low=if (t=="less") -1 else r[1,"LL"], high=if (t=="greater") 1 else r[1,"UL"]) }); lib <- "R"
    m <- lm(b ~ a); s <- summary(m); ci <- confint(m, "a", level=lv); put(line.intercept=coef(m)[1], line.sd=s$sigma, line.r2=s$r.squared); put_("slope", value=coef(m)[2], se=s$coefficients[2,2], stat=s$coefficients[2,3]); if (t=="two.sided") put_("slope", p=s$coefficients[2,4], low=ci[1], high=ci[2])
    p <- predict(m, data.frame(a=q[1]), interval="confidence", level=lv); put_("at", value=p[1], low=p[2], high=p[3]); p <- predict(m, data.frame(a=q[1]), interval="prediction", level=lv); put_("next", low=p[2], high=p[3]) }
  if (k=="prop") { h <- c$counts[[1]]; r <- binom.test(h[[1]], h[[2]], c$against, alternative=t); put_("prop", value=r$estimate, p=r$p.value); r <- prop.test(h[[1]], h[[2]], alternative=t, conf.level=lv, correct=FALSE); put_("prop", low=r$conf.int[1], high=r$conf.int[2]) }
  if (k=="props") { m <- matrix(n1(c$counts), 2, byrow=TRUE); r <- prop.test(m[,1], m[,2], alternative=t, correct=FALSE); put_("props", value=r$estimate[1]-r$estimate[2], p=r$p.value)
    lib <- "DescTools"; r <- DescTools::BinomDiffCI(m[1,1], m[1,2], m[2,1], m[2,2], conf.level=lv, sides=c(two.sided="two.sided", less="right", greater="left")[[t]], method="score"); put_("props", low=r[2], high=r[3]) }
  if (k=="logit" && length(X[[c$id]])) { x <- sapply(c$groups, n1); p <- ncol(x); colnames(x) <- paste0("x", seq_len(p)); d <- data.frame(y=a, x); fine <- glm.control(epsilon=1e-15, maxit=100); m <- glm(y ~ ., binomial, d, control=fine); nd <- as.data.frame(t(q)); names(nd) <- colnames(x)
    put_("log", intercept=coef(m)[1], log=as.numeric(logLik(m))); put_("log.at", value=predict(m, nd, type="response")); z <- drop1(m, test="LRT")
    for (i in seq_len(p)) { s <- sign(coef(m)[[i+1]])*sqrt(max(z$LRT[i+1], 0)); put_(paste0("log.x", i-1), log=coef(m)[[i+1]], value=exp(coef(m)[[i+1]]), stat=s, p=switch(t, two.sided=z[i+1,5], less=pnorm(s), greater=pnorm(s, lower.tail=FALSE))) }
    u <- anova(glm(y ~ 1, binomial, d), m, test="LRT"); put_("log.all", stat=u$Deviance[2], p=u[2,5], df=u$Df[2])
    if (length(b)) go("some", { y <- a; rest <- x[, -(b+1), drop=FALSE]; u <- anova(if (ncol(rest)) glm(y ~ rest, family=binomial, control=fine) else glm(y ~ 1, family=binomial), m, test="LRT"); put_("log.some", stat=u$Deviance[2], p=u[2,5], df=u$Df[2]) })
    # Its intervals go between points of a curve, so they are only right to a few digits.
    lib <- "R (search)"; go("profile", { ci <- suppressMessages(confint(m, level=if (t=="two.sided") lv else 2*lv-1)); for (i in seq_len(p)) put_(paste0("log.x", i-1), low=if (t=="less") 0 else exp(ci[i+1,1]), high=if (t=="greater") Inf else exp(ci[i+1,2])) })
    lib <- "DescTools"; go("c", put_("log", r2=DescTools::PseudoR2(m, "McFadden"), concordance=DescTools::Cstat(m)))
    if (p > 1) { lib <- "car"; go("vif", { v <- sqrt(car::vif(lm(y ~ ., d))); for (i in seq_len(p)) o[[paste0("car|log.wider", i-1)]] <- v[[i]] }) } else o[["car|log.wider0"]] <- 1 }
  if (k=="counts" && c$name=="clumped" && length(X[[c$id]])) go("negative binomial", { y <- n1(c$counts[[1]]); x <- sapply(c$groups, n1); p <- ncol(x); colnames(x) <- paste0("x", seq_len(p)); d <- data.frame(y=y, x, per=if (length(a)) a else 1)
    # Its search stops early, and without clumps it goes on for ever.
    lib <- "MASS (search)"; fine <- glm.control(epsilon=1e-14, maxit=200); fit <- function(on) suppressWarnings(MASS::glm.nb(reformulate(c("1", on, "offset(log(per))"), "y"), d, control=fine)); m <- fit(colnames(x))
    if (m$theta < 1e4) { put_("cnt", intercept=coef(m)[1], clumping=1/m$theta, dispersion=sum(residuals(m, "pearson")^2)/m$df.residual, log=as.numeric(logLik(m))); w0 <- fit(character(0)); top <- sum(dpois(y, y, log=TRUE)); if (w0$theta < 1e4) put_("cnt", r2=as.numeric((logLik(m)-logLik(w0))/(top-logLik(w0)))); for (i in seq_len(p)) put_(paste0("cnt.x", i-1), log=coef(m)[[i+1]], value=exp(coef(m)[[i+1]]))
      nd <- data.frame(t(q), per=1); names(nd) <- c(colnames(x), "per"); put_("cnt.at", value=predict(m, nd, type="response")); against <- function(out) { w <- fit(setdiff(colnames(x), out)); u <- max(0, 2*as.numeric(logLik(m)-logLik(w))); if (w$theta < 1e4) c(u, pchisq(u, length(out), lower.tail=FALSE)) }
      if (length(z <- against(colnames(x)))) put_("cnt.all", stat=z[1], p=z[2], df=p); if (p > 1 && length(z <- against(paste0("x", p-1:0)))) put_("cnt.some", stat=z[1], p=z[2], df=2) } })
  if (k=="counts" && c$name!="clumped" && length(X[[c$id]])) { y <- n1(c$counts[[1]]); x <- sapply(c$groups, n1); p <- ncol(x); colnames(x) <- paste0("x", seq_len(p)); d <- data.frame(y=y, x, per=if (length(a)) a else 1); poi <- c$name=="poisson"; fam <- if (poi) poisson else quasipoisson; T <- if (poi) "Chisq" else "F"
    fine <- glm.control(epsilon=1e-15, maxit=100); fit <- function(on) glm(reformulate(c("1", on, "offset(log(per))"), "y"), fam, d, control=fine); m <- fit(colnames(x)); nd <- data.frame(t(q), per=1); names(nd) <- c(colnames(x), "per")
    put_("cnt", intercept=coef(m)[1], r2=1-m$deviance/m$null.deviance, dispersion=sum(residuals(m, "pearson")^2)/m$df.residual, log=sum(dpois(y, fitted(m), log=TRUE))); put_("cnt.at", value=predict(m, nd, type="response"))
    drop <- function(out) { u <- anova(fit(setdiff(colnames(x), out)), m, test=T); if (poi) c(u$Deviance[2], u[2,5]) else c(u$F[2], u[2,6]) }
    for (i in seq_len(p)) { z <- drop(paste0("x", i)); s <- sign(coef(m)[[i+1]])*sqrt(max(z[1], 0)); lo <- if (poi) pnorm(s) else pt(s, m$df.residual); hi <- if (poi) pnorm(s, lower.tail=FALSE) else pt(s, m$df.residual, lower.tail=FALSE); put_(paste0("cnt.x", i-1), log=coef(m)[[i+1]], value=exp(coef(m)[[i+1]]), stat=s, p=switch(t, two.sided=z[2], less=lo, greater=hi)) }
    z <- drop(colnames(x)); put_("cnt.all", stat=z[1], p=z[2], df=p); if (!poi) put_("cnt.all", df2=m$df.residual); if (p > 1) { z <- drop(paste0("x", p-1:0)); put_("cnt.some", stat=z[1], p=z[2], df=2); if (!poi) put_("cnt.some", df2=m$df.residual) }
  }
  if (k=="amounts" && length(X[[c$id]])) go("gamma", { x <- sapply(c$groups, n1); p <- ncol(x); colnames(x) <- paste0("x", seq_len(p)); d <- data.frame(y=a, x)
    # Fisher's scoring takes even steps here and stops by the deviance, which is flat at the top.
    fine <- glm.control(epsilon=1e-15, maxit=500); fit <- function(on) glm(reformulate(c("1", on), "y"), Gamma("log"), d, control=fine); m <- fit(colnames(x)); nd <- data.frame(t(q)); names(nd) <- colnames(x); left <- m$df.residual; lib <- "R (search)"
    put_("amt", intercept=coef(m)[1], r2=1-m$deviance/m$null.deviance, variation=sqrt(summary(m)$dispersion)); put_("amt.at", value=predict(m, nd, type="response"))
    drop <- function(out) { u <- anova(fit(setdiff(colnames(x), out)), m, test="F"); c(u$F[2], u[2,6]) }
    for (i in seq_len(p)) { z <- drop(paste0("x", i)); s <- sign(coef(m)[[i+1]])*sqrt(max(z[1], 0)); put_(paste0("amt.x", i-1), log=coef(m)[[i+1]], value=exp(coef(m)[[i+1]]), stat=s, p=switch(t, two.sided=z[2], less=pt(s, left), greater=pt(s, left, lower.tail=FALSE))) }
    z <- drop(colnames(x)); put_("amt.all", stat=z[1], p=z[2], df=p, df2=left); if (p > 1) { z <- drop(paste0("x", p-1:0)); put_("amt.some", stat=z[1], p=z[2], df=2, df2=left) } })
  if (k=="regress") { X <- sapply(c$groups, n1); p <- ncol(X); colnames(X) <- paste0("x", seq_len(p)); d <- data.frame(y=a, X); m <- lm(y ~ ., d, tol=1e-12); s <- summary(m); lib <- if (startsWith(c$id, "regress: NIST")) "R (NIST)" else "R"
    put_("reg", intercept=coef(m)[1], r2=s$r.squared, adjusted=s$adj.r.squared, sd=s$sigma); for (i in seq_len(p)) o[[paste0(lib, "|reg.value", i-1)]] <- coef(m)[[i+1]]
    if (s$sigma > 1e-6) { f <- s$fstatistic; put_("reg.all", stat=f[1], df=f[2], df2=f[3], p=pf(f[1], f[2], f[3], lower.tail=FALSE), effect=s$r.squared); ci <- confint(m, level=if (t=="two.sided") lv else 2*lv-1); nd <- as.data.frame(t(q)); names(nd) <- colnames(X)
      for (i in seq_len(p)) { z <- s$coefficients[i+1,]; pv <- switch(t, two.sided=z[4], less=pt(z[3], m$df.residual), greater=pt(z[3], m$df.residual, lower.tail=FALSE)); put_(paste0("reg.x", i-1), value=z[1], se=z[2], stat=z[3], df=m$df.residual, p=pv); if (t!="less") put_(paste0("reg.x", i-1), low=ci[i+1,1]); if (t!="greater") put_(paste0("reg.x", i-1), high=ci[i+1,2]) }
      go("predict", { u <- predict(m, nd, interval="confidence", level=lv); put_("reg.at", value=u[1], low=u[2], high=u[3]); u <- predict(m, nd, interval="prediction", level=lv); put_("reg.next", low=u[2], high=u[3]) })
      lib0 <- lib; for (i in seq_len(p)) { z <- s$coefficients[i+1,3]; lib <- "effectsize"; put_(paste0("reg.x", i-1), effect=effectsize::t_to_eta2(z, m$df.residual, ci=NULL)[[1]]) }
      if (p > 1) { lib <- "car"; go("vif", { v <- sqrt(car::vif(m)); for (i in seq_len(p)) o[[paste0("car|reg.wider", i-1)]] <- v[[i]] }) } else o[["car|reg.wider0"]] <- 1
      if (length(b)) { S <- X[, b+1, drop=FALSE]; lib <- lib0; go("some", { y <- a; rest <- X[, -(b+1), drop=FALSE]; small <- if (ncol(rest)) lm(y ~ rest, tol=1e-12) else lm(y ~ 1); z <- anova(small, m); put_("reg.some", stat=z$F[2], p=z$`Pr(>F)`[2], df=z$Df[2], df2=z$Res.Df[2]); lib <- "effectsize"; put_("reg.some", effect=effectsize::F_to_eta2(z$F[2], z$Df[2], z$Res.Df[2], ci=NULL)[[1]])
        o[["car|reg.somewider"]] <- if (ncol(rest)) car::vif(lm(a ~ S + rest, tol=1e-12))[1,3] else 1 }) } } }
  if (k=="several") { v <- n1(c$groups); g <- factor(rep(seq_along(c$groups), lengths(c$groups))); for (e in c(FALSE,TRUE)) { r <- oneway.test(v ~ g, var.equal=e); put_(if (e) "pooled" else "welch", stat=r$statistic, p=r$p.value, df=r$parameter[1], df2=r$parameter[2]) }
    r <- kruskal.test(v, g); put_("kw", stat=r$statistic, p=r$p.value, df=r$parameter); lib <- "effectsize"
    go("omega", put_("pooled", effect=effectsize::omega_squared(aov(v ~ g), ci=NULL, verbose=FALSE)$Omega2)); go("eps", put_("kw", effect=effectsize::rank_epsilon_squared(v ~ g, ci=NULL, verbose=FALSE)$rank_epsilon_squared)) }
  if (k=="crossed") { v <- n1(c$groups); s <- lengths(c$groups); A <- c$q[[1]]; B <- c$q[[2]]; d <- data.frame(v=v, x=factor(rep(rep(1:A, each=B), s)), y=factor(rep(rep(1:B, A), s))); terms <- c("first","second","both")
    lib <- "car"; go("car", { t <- car::Anova(lm(v ~ x*y, d, contrasts=list(x="contr.sum", y="contr.sum")), type=3); for (i in 1:3) put_(paste0("pooled.", terms[i]), stat=t[i+1,3], p=t[i+1,4], df=t[i+1,2], df2=t[5,2]) })
    lib <- "effectsize"; go("omega", { e <- effectsize::omega_squared(t, partial=TRUE, ci=NULL, verbose=FALSE); for (i in 1:3) put_(paste0("pooled.", terms[i]), effect=e[[2]][i]) })
    # It fails on names of one letter. Its own p-value is 1 - pf(..), which has no digits left when it is small.
    lib <- "welchADF"; go("wj", { t <- welchADF::welchADF.test(value ~ first*second, data=setNames(d, c("value","first","second"))); for (i in 1:3) { u <- t[[c("first","second","first:second")[i]]]; put_(paste0("welch.", terms[i]), stat=u$welch.T, p=pf(u$welch.T, u$numeratorDF, u$denominatorDF, lower.tail=FALSE), df=u$numeratorDF, df2=u$denominatorDF) } })
    lib <- "statpsych"; g <- lapply(c$groups, n1); two <- c$tail=="two_sided"
    go("contrast", { t <- statpsych::ci.lc.mean.bs(if (two) 1-lv else 2*(1-lv), sapply(g, mean), sapply(g, sd), s, b)
      for (i in 1:2) { u <- t[i,]; half <- pt(-abs(u[["t"]]), u[["df"]]); put_(c("pooledcontrast","contrast")[i], value=u[["Estimate"]], se=u[["SE"]], df=u[["df"]], stat=u[["t"]], low=if (c$tail=="less") -Inf else u[["LL"]], high=if (c$tail=="greater") Inf else u[["UL"]], p=if (two) 2*half else if ((u[["t"]] > 0) == (c$tail=="greater")) half else 1-half) } }) }
  if (k=="times") { m <- sapply(c$groups, n1); r <- friedman.test(m); put_("friedman", stat=r$statistic, p=r$p.value, df=r$parameter)
    if (nrow(m) > ncol(m)) go("mlm", { z <- anova(lm(m ~ 1), X=~1, test="Spherical"); e <- as.numeric(sub(".*: *", "", grep("Greenhouse", attr(z, "heading"), value=TRUE))); put_("rm", stat=z$F[1], p=z$`G-G Pr`[1]) })
    lib <- "afex/car"; if (nrow(m) > ncol(m)) go("afex", { d <- data.frame(s=factor(c(row(m))), t=factor(c(col(m))), x=c(m)); z <- suppressMessages(afex::aov_ez("s","x",d,within="t",anova_table=list(correction="GG",es="pes")))$anova_table; put_("rm", stat=z$F, p=z$`Pr(>F)`, df=z$`num Df`, df2=z$`den Df`, effect=z$pes) })
    lib <- "effectsize"; go("W", put_("friedman", effect=effectsize::kendalls_w(m, ci=NULL, verbose=FALSE)$Kendalls_W)) }
  if (k=="table") { m <- do.call(rbind, lapply(c$counts, n1)); r <- chisq.test(m, correct=FALSE); put_("chi", stat=r$statistic, p=r$p.value, df=r$parameter); for (i in seq_len(nrow(m))) for (j in seq_len(ncol(m))) { o[[paste0("R|expected",i-1,j-1)]] <- r$expected[i,j]; o[[paste0("R|residual",i-1,j-1)]] <- r$stdres[i,j] }
    lib <- "DescTools"; put_("chi", effect=DescTools::CramerV(m)) }
  if (k=="fisher") { m <- do.call(rbind, lapply(c$counts, n1)); r <- fisher.test(m, alternative=t, conf.level=lv); put_("fisher", p=r$p.value); lib <- "R (search)"; put_("fisher", value=r$estimate, low=r$conf.int[1], high=r$conf.int[2]) }
  if (k=="adjust") for (m in c("holm","bonferroni","BH")) { p <- p.adjust(a, m); for (i in seq_along(p)) o[[paste0("R|", tolower(m), i-1)]] <- p[i] }
  if (k=="shape") { r <- shapiro.test(a); put_("shape", w=r$statistic, p=r$p.value); s <- qnorm(ppoints(length(a), 3/8)); for (i in seq_len(min(60, length(a)))) o[[paste0("R|score", i-1)]] <- s[i] }
  if (k=="change") { h <- n1(c$counts); if (h[1]+h[2] > 0) { lib <- "exact2x2"; r <- exact2x2::exact2x2(matrix(c(h[3]-h[1]-h[2], h[2], h[1], 0), 2), alternative=t, paired=TRUE, conf.int=FALSE); put_("change", p=r$p.value) }
    if (t=="two.sided" && h[1]+h[2] > 0) { lib <- "PropCIs (search)"; go("tango", { r <- PropCIs::scoreci.mp(h[1], h[2], h[3], lv)$conf.int; put_("change", low=-r[2], high=-r[1]) }) } }
  if (k=="several") { v <- n1(c$groups); g <- factor(rep(seq_along(c$groups), lengths(c$groups))); lib <- "car"; r <- car::leveneTest(v, g, center=median); put_("levene", stat=r[1,2], p=r[1,3], df=r[1,1], df2=r[2,1]) }
  if (k=="power") { n <- c$name; al <- 1-lv; one <- if (t=="two.sided") "two.sided" else "one.sided"; d <- abs(q[1]); pw <- function(l, v) o[[paste0(l, "|power ", n)]] <<- as.numeric(v)
    if (n=="means") { pw("pwr", pwr::pwr.t2n.test(q[2], q[3], q[1], al, alternative=t)$power); if (q[2]==q[3]) pw("R", power.t.test(q[2], d, 1, al, type="two.sample", alternative=one, strict=TRUE)$power) }
    if (n=="mean") pw("R", power.t.test(q[2], d, 1, al, type="one.sample", alternative=one, strict=TRUE)$power)
    if (n=="groups") pw("R", power.anova.test(length(q)-2, q[2], var(q[-(1:2)]), q[1]^2, al)$power)
    if (n=="props") pw("R", power.prop.test(q[3], q[1], q[2], al, alternative=one, strict=TRUE)$power)
    if (n=="corr") pw("pwr (other approximation)", pwr::pwr.r.test(q[2], q[1], al, alternative=t)$power) }
  if (k=="waits") { library(survival); W <- lapply(c$groups, n1); E <- lapply(c$counts, n1); least <- min(sapply(W, max)); inf <- function(x) if (is.na(x)) Inf else x
    for (g in seq_along(W)) { w <- W[[g]]; e <- E[[g]]; f <- survfit(Surv(w, e) ~ 1); B <- NULL; go("bpcp", B <- bpcp::bpcp(w, e, alpha=1-lv, midp=TRUE)); lib <- "R"
      for (i in 0:3) { at <- q[i+1]*max(w); put_(paste0("km", g-1, ".", i), value=summary(f, times=at, extend=TRUE)$surv); j <- if (is.null(B)) integer() else tail(which(B$L <= at*(1+1e-9)), 1); lib <- "bpcp (search)"; if (length(j)) put_(paste0("km", g-1, ".", i), low=B$lower[j], high=B$upper[j]); lib <- "R" }
      for (i in 4:5) put_(paste0("wait", g-1, ".", i), value=inf(quantile(f, q[i+1], conf.int=FALSE)))
      m <- summary(f, rmean=0.9*max(w))$table; h <- qnorm((1+lv)/2)*m[["se(rmean)"]]; if (isTRUE(h > 0)) put_(paste0("mean", g-1), value=m[["rmean"]], se=m[["se(rmean)"]], low=m[["rmean"]]-h, high=m[["rmean"]]+h) }
    go("logrank", { r <- survdiff(Surv(unlist(W), unlist(E)) ~ rep(seq_along(W), lengths(W))); for (g in seq_along(W)) o[[paste0("R|expected", g-1)]] <- r$exp[g]; put_("logrank", stat=r$chisq, p=r$pvalue, df=sum(r$exp > 0)-1) }) }
  if (k=="strata") { library(survival); W <- lapply(c$groups, n1); E <- lapply(c$counts, n1); g <- length(W); r <- survdiff(Surv(unlist(W), unlist(E[1:g])) ~ rep(1:g, lengths(W)) + strata(unlist(E[g+1:g]))); x <- r$exp; if (is.matrix(x)) x <- rowSums(x); for (i in 1:g) o[[paste0("R|expected", i-1)]] <- x[i]; put_("logrank", stat=r$chisq, p=r$pvalue, df=sum(x > 0)-1) }
  if (k=="curve") { at <- list(c(.1,.5,.9), c(.05,.35,.65,.95), c(.05,.275,.5,.725,.95), c(.05,.23,.41,.59,.77,.95), c(.025,.1833,.3417,.5,.6583,.8167,.975))[[n1(c$counts[[1]])-2]]; w <- unique(as.numeric(quantile(b, at))); e <- length(w); if (length(unique(b)) >= e && e > 2) {
    for (i in seq_len(e)) o[[paste0("R|curve.knot", i-1)]] <- w[i]; ns_ <- function(x) splines::ns(x, knots=w[-c(1,e)], Boundary.knots=w[c(1,e)]); m <- lm(a ~ ns_(b), tol=1e-12); z <- anova(lm(a ~ b), m); s <- summary(m); put(curve.r2=s$r.squared); put_("curve.bends", stat=z$F[2], p=z$`Pr(>F)`[2], df=e-2, df2=m$df.residual)
    B <- cbind(1, ns_(q)); v <- B[2,]-B[1,]; se <- sqrt(sum(v*(vcov(m)%*%v))); d <- sum(v*coef(m)); h <- qt(if (t=="two.sided") (1+lv)/2 else lv, m$df.residual)*se; put_("curve.step", value=d, se=se, stat=d/se, p=switch(t, two.sided=2*pt(-abs(d/se), m$df.residual), less=pt(d/se, m$df.residual), greater=pt(d/se, m$df.residual, lower.tail=FALSE)), low=if (t=="less") -Inf else d-h, high=if (t=="greater") Inf else d+h)
    for (i in 1:3) { f <- predict(m, data.frame(b=q[i]), interval="confidence", level=lv); put_(paste0("curve.at", i-1), value=f[1], low=f[2], high=f[3]) } } }
  if (k=="same") { g <- lapply(c$groups, n1); d <- c$against; two <- 1-2*(1-lv); same <- function(name, f, at=0) { r <- f(at, "two.sided", two); put_(paste0("same.", name), p=max(f(at-d, "greater", lv)$p.value, f(at+d, "less", lv)$p.value), low=r$conf.int[1], high=r$conf.int[2]) }
    same("welch", function(mu, w, l) t.test(g[[1]], g[[2]], mu=mu, alternative=w, conf.level=l)); same("pooled", function(mu, w, l) t.test(g[[1]], g[[2]], var.equal=TRUE, mu=mu, alternative=w, conf.level=l)); same("paired", function(mu, w, l) t.test(g[[3]], g[[1]], paired=TRUE, mu=mu, alternative=w, conf.level=l)); same("t", function(mu, w, l) t.test(g[[1]], mu=mu, alternative=w, conf.level=l), .25)
    if (max(lengths(g)) >= 50) lib <- "R (search)"; rank_ <- function(f) function(mu, w, l) f(mu, w, l); r <- function(name, f) { p <- max(f(-d, "greater", lv)$p.value, f(d, "less", lv)$p.value); i <- f(0, "two.sided", two)$conf.int; keep <- lib; lib <<- "R"; put_(paste0("same.", name), p=p); lib <<- keep; put_(paste0("same.", name), low=i[1], high=i[2]) }
    r("mw", function(mu, w, l) wilcox.test(g[[1]], g[[2]], mu=mu, alternative=w, conf.int=TRUE, conf.level=l)); r("signed", function(mu, w, l) wilcox.test(g[[3]]-g[[1]], mu=mu, alternative=w, conf.int=TRUE, conf.level=l)) }
  if (k=="density") put(density.width=bw.nrd0(a))
  if (k=="hazards" && length(X[[c$id]])) { library(survival); x <- sapply(c$groups, n1); p <- ncol(x); colnames(x) <- paste0("x", seq_len(p)); d <- data.frame(w=a, e=n1(c$counts[[1]]), x); fine <- coxph.control(eps=1e-13, toler.chol=1e-14, iter.max=100)
    layers <- length(c$counts) > 1; if (layers) d$s <- n1(c$counts[[2]]); fit <- function(v) coxph(reformulate(c(v, if (layers) "strata(s)"), "Surv(w, e)"), d, control=fine); all <- paste0("x", seq_len(p)); m <- fit(all); l <- m$loglik; less <- function(v) if (length(v)) fit(v)$loglik[2] else l[1]
    put(cox.log=l[2], cox.concordance=m$concordance["concordance"]); u <- 2*(l[2]-l[1]); put_("cox.all", stat=u, df=p, p=pchisq(u, p, lower.tail=FALSE)); if (p > 1) { u <- 2*(l[2]-less(all[seq_len(p-2)])); put_("cox.some", stat=u, df=2, p=pchisq(u, 2, lower.tail=FALSE)) }
    for (j in seq_len(p)) { b <- coef(m)[[j]]; z <- sign(b)*sqrt(max(0, 2*(l[2]-less(all[-j])))); put_(paste0("cox.x", j-1), log=b, value=exp(b), stat=z, p=switch(t, two.sided=2*pnorm(-abs(z)), less=pnorm(z), greater=pnorm(z, lower.tail=FALSE))) }
    go("zph", { z <- cox.zph(m, terms=FALSE)$table; for (j in seq_len(p)) put_(paste0("cox.steady", j-1), stat=z[j,1], p=z[j,3]); put_("cox.steadyall", stat=z[nrow(z),1], p=z[nrow(z),3]) })
    go("at", { s <- summary(survfit(m, cbind(setNames(data.frame(t(q)), all), s=0), conf.type="log-log", conf.int=lv), times=c$against); put_("cox.at", value=s$surv, low=s$lower, high=s$upper) }) }
  # BayesFactor and asht integrate until about 5 digits are right.
  if (k=="beliefs") { z <- X[[c$id]]; two <- length(b) > 0
    if (q[1] > 0 && !is.null(z$belief.factor)) { lib <- "BayesFactor (search)"; go("bf", { t <- if (two) t.test(a, b, mu=c$against, var.equal=TRUE)$statistic else t.test(a, mu=c$against)$statistic
      put_("belief", factor=BayesFactor::ttest.tstat(t, length(a), if (two) length(b) else 0, rscale=q[1])[["bf"]]/log(10)) }) }
    if (q[1] == 0 && two) { lib <- "asht (search)"; go("bf", { r <- asht::bfTest(a, b, mu=c$against, conf.level=lv); put_("belief", low=r$conf.int[1], high=r$conf.int[2]) }) }
    if (q[1] == 0 && !two) { r <- t.test(a, mu=c$against, conf.level=lv); put_("belief", median=r$estimate, low=r$conf.int[1], high=r$conf.int[2], below=pt(r$statistic, r$parameter, lower.tail=FALSE), above=pt(r$statistic, r$parameter)) } }
  if (k=="relations") { lib <- "BayesFactor (search)"; go("bf", { put_("belief", factor=BayesFactor::correlationBF(a, b, rscale=q[1], progress=FALSE)@bayesFactor$bf/log(10)) }) }
  if (k=="slopes") { if (q[1] > 0 && c$against == 0) { lib <- "BayesFactor (search)"; go("bf", { put_("belief", factor=BayesFactor::linearReg.R2stat(length(a), 1, cor(a, b)^2, rscale=q[1])[["bf"]]/log(10)) }) }
    if (q[1] == 0) { lib <- "R"; e <- coef(summary(lm(b ~ a)))[2, ]; d <- length(a) - 2; w <- qt((1-lv)/2, d, lower.tail=FALSE)*e[2]; g <- (e[1]-c$against)/e[2]; put_("belief", median=e[1], low=e[1]-w, high=e[1]+w, below=pt(g, d, lower.tail=FALSE), above=pt(g, d)) } }
  if (k=="rates") { e <- n1(c$counts); a1 <- q[1]+e[1]; b1 <- q[2]+a[1]; lib <- "R"
    if (length(e) == 1) put_("belief", median=qgamma(.5, a1, b1), low=qgamma((1-lv)/2, a1, b1), high=qgamma((1-lv)/2, a1, b1, lower.tail=FALSE), below=pgamma(c$against, a1, b1), above=pgamma(c$against, a1, b1, lower.tail=FALSE))
    else { a2 <- q[1]+e[2]; b2 <- q[2]+a[2]; u <- (a1/b1)/(a2/b2); f <- function(p, lower=TRUE) u*qf(p, 2*a1, 2*a2, lower.tail=lower); put_("belief", median=f(.5), low=f((1-lv)/2), high=f((1-lv)/2, FALSE), below=pf(1/u, 2*a1, 2*a2), above=pf(1/u, 2*a1, 2*a2, lower.tail=FALSE)) } }
  if (k=="parts") { h <- n1(c$counts); a1 <- q[1]+h[1]; b1 <- q[2]+h[2]-h[1]
    if (length(h) == 2) put_("belief", median=qbeta(.5, a1, b1), low=qbeta((1-lv)/2, a1, b1), high=qbeta((1-lv)/2, a1, b1, lower.tail=FALSE), below=pbeta(c$against, a1, b1), above=pbeta(c$against, a1, b1, lower.tail=FALSE))
    if (length(h) == 4 && q[1] == 1 && q[2] == 1) { lib <- "BayesFactor"; go("table", { m <- rbind(c(h[1], h[2]-h[1]), c(h[3], h[4]-h[3])); put_("belief", factor=suppressMessages(BayesFactor::contingencyTableBF(m, sampleType="indepMulti", fixedMargin="rows", priorConcentration=1))@bayesFactor$bf/log(10)) }) } }
  if (k=="fitted") { n <- length(a); fit <- function(name, l, gap, ...) { v <- list(...); do.call(put_, c(list(name), v)); put_(name, likely=as.numeric(l), gap=suppressWarnings(gap)$statistic) }
    f <- MASS::fitdistr(a, "normal"); e <- f$estimate; fit("normal", f$loglik, ks.test(a, "pnorm", e[1], e[2]), mean=e[1], sd=e[2])
    f <- MASS::fitdistr(a, "lognormal"); e <- f$estimate; fit("lnorm", f$loglik, ks.test(a, "plnorm", e[1], e[2]), mean=e[1], sd=e[2]); f <- MASS::fitdistr(a, "exponential"); e <- f$estimate; fit("exp", f$loglik, ks.test(a, "pexp", e[1]), mean=1/e[1])
    go("gamma", { g <- glm(a ~ 1, Gamma("log")); h <- MASS::gamma.shape(g, it.lim=200, eps.max=1e-13)$alpha; fit("gamma", sum(dgamma(a, h, h/mean(a), log=TRUE)), ks.test(a, "pgamma", h, h/mean(a)), shape=h, scale=mean(a)/h) })
    go("weibull", { w <- survival::survreg(survival::Surv(a) ~ 1, dist="weibull", control=survival::survreg.control(maxiter=300, rel.tolerance=1e-15)); h <- 1/w$scale; u <- exp(coef(w)); fit("weibull", w$loglik[1], ks.test(a, "pweibull", h, u), shape=h, scale=u) }) }
  if (k=="tally") { y <- n1(c$counts[[1]]); m <- mean(y); n <- length(y); ks <- 0:max(y); F <- ecdf(y)(ks); put_("poisson", mean=m, likely=sum(dpois(y, m, log=TRUE)), gap=max(abs(F-ppois(ks, m)))); p <- MASS::fitdistr(y, "geometric"); e <- p$estimate; put_("geom", p=e, likely=p$loglik, gap=max(abs(F-pgeom(ks, e))))
    if (var(y)*(n-1)/n > m) go("nbinom", { h <- as.numeric(MASS::theta.ml(y, rep(m, n), n, limit=500, eps=1e-13)); up <- function(l) sum(dnbinom(y, exp(l), mu=m, log=TRUE)); l <- optimize(up, c(-15, 15), maximum=TRUE, tol=1e-6)
      # Its steps can run off to a far less likely size. Then this looks for the root of the slope around the best of all sizes.
      if (up(log(h)) < l$objective - 1e-6) h <- exp(uniroot(function(l) { h <- exp(l); sum(digamma(h+y) - digamma(h) + log(h/(h+m)) + 1 - (h+y)/(h+m)) }, l$maximum + c(-.01, .01), extendInt="yes", tol=1e-15)$root)
      if (is.null(attr(h, "warn"))) put_("nbinom", successes=h, likely=sum(dnbinom(y, h, mu=m, log=TRUE)), gap=max(abs(F-pnbinom(ks, h, mu=m)))) }) }
  if (k=="dist") { n <- c$name; p <- a[1]; x <- X[[c$id]]; at <- as.numeric(if (is.null(x$quantile)) x$k else x$quantile)
    f <- switch(n, normal="norm", t="t", chi2="chisq", f="f", beta="beta", gamma="gamma", nct="t", ncf="f", binom="binom", poisson="pois", hyper="hyper", unif="unif", exp="exp", weibull="weibull", lnorm="lnorm", geom="geom", nbinom="nbinom"); ar <- as.list(if (n=="gamma") c(q[1], 1/q[2]) else if (n=="exp") 1/q else q)
    cl <- function(l, x, ...) do.call(paste0(l, f), c(list(x), ar, list(...))); put(pdf=cl("d", at), cdf=cl("p", at), sf=cl("p", at, lower.tail=FALSE)); put(quantile=cl("q", p)) }
  o }
R <- mclapply(C, function(c) tryCatch(run(c), error=function(e) setNames(list(0), paste("error| whole", c$kind, conditionMessage(e)))), mc.cores=14)
names(R) <- sapply(C, `[[`, "id"); write(toJSON(R, auto_unbox=TRUE, digits=I(17), na="null"), "/v/r.json")
