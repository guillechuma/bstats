# Real data sets that come with R, as cases.
suppressMessages(library(jsonlite)); C <- list()
add <- function(id, kind, ...) C[[length(C)+1]] <<- c(list(id=id, kind=kind), list(...))
f <- function(x) as.list(as.numeric(x)); ff <- function(l) lapply(unname(l), f)
sp <- function(v, g) { ok <- !is.na(v) & !is.na(g); Filter(length, split(v[ok], droplevels(factor(g[ok])))) }
two <- function(id, l) for (t in c("two_sided","less","greater")) add(paste0(id,"/",t), "two", a=f(l[[1]]), b=f(l[[2]]), tail=t, level=if (t=="less") .9 else .95)
two("sleep", sp(sleep$extra, sleep$group)); two("ToothGrowth supp", sp(ToothGrowth$len, ToothGrowth$supp)); two("mtcars mpg am", sp(mtcars$mpg, mtcars$am)); two("mtcars hp vs", sp(mtcars$hp, mtcars$vs))
sev <- function(id, l) add(id, "several", groups=ff(l))
crossed <- function(id, v, x, y) { x <- factor(x); y <- factor(y); g <- unlist(lapply(levels(x), function(i) lapply(levels(y), function(j) v[x==i & y==j])), recursive=FALSE); k <- length(g); for (t in c("two_sided","less","greater")) add(paste0(id,"/",t), "crossed", groups=ff(g), b=f(c(1,rep(0,k-2),-1)), q=f(c(nlevels(x),nlevels(y))), tail=t) }
with(ToothGrowth, crossed("ToothGrowth", len, supp, dose)); with(warpbreaks, crossed("warpbreaks", breaks, wool, tension)); with(esoph, crossed("esoph", ncontrols, agegp %in% c("25-34","35-44","45-54"), alcgp)); with(CO2, crossed("CO2", uptake, Type, Treatment)); with(subset(mtcars, cyl < 8), crossed("mtcars", mpg, cyl, am)); with(diamonds <- ggplot2::diamonds, crossed("diamonds", price[1:4000], cut[1:4000], color[1:4000]))
logit <- function(id, y, x, some=c()) for (t in c("two_sided","less","greater")) add(paste0(id,"/",t), "logit", a=f(y), groups=unname(lapply(x, f)), q=f(sapply(x, mean)), b=as.list(some), tail=t)
bw <- MASS::birthwt; logit("birthwt", bw$low, list(bw$age, bw$lwt, bw$race==2, bw$race==3, bw$smoke, bw$ptl, bw$ht, bw$ui), c(2,3)); logit("infert", infert$case, list(infert$spontaneous, infert$induced, infert$age), c(0,1)); logit("mtcars am", mtcars$am, list(mtcars$wt)); logit("faithful", faithful$waiting > 70, list(faithful$eruptions)); u <- as.data.frame(Titanic); u <- u[rep(seq_len(nrow(u)), u$Freq),]; logit("Titanic", u$Survived=="Yes", list(u$Class=="1st", u$Class=="2nd", u$Class=="3rd", u$Sex=="Male", u$Age=="Child"), c(0,1,2))
for (v in names(iris)[1:4]) { sev(paste("iris", v), sp(iris[[v]], iris$Species)); two(paste("iris", v), sp(iris[[v]], iris$Species)[2:3]) }
sev("PlantGrowth", sp(PlantGrowth$weight, PlantGrowth$group)); sev("InsectSprays", sp(InsectSprays$count, InsectSprays$spray)); sev("chickwts", sp(chickwts$weight, chickwts$feed))
sev("airquality Ozone", sp(airquality$Ozone, airquality$Month)); sev("mtcars cyl", sp(mtcars$mpg, mtcars$cyl)); sev("ToothGrowth dose", sp(ToothGrowth$len, ToothGrowth$dose)); sev("warpbreaks", sp(warpbreaks$breaks, warpbreaks$tension)); sev("esoph", sp(esoph$ncases, esoph$agegp))
pr <- function(id, x, y, at) for (t in c("two_sided","less","greater")) { ok <- !is.na(x)&!is.na(y); add(paste0(id,"/",t), "pairs", a=f(x[ok]), b=f(y[ok]), tail=t, level=if (t=="less") .9 else .95, q=list(at)) }
pr("sleep pairs", sleep$extra[1:10], sleep$extra[11:20], 1); pr("cars", cars$speed, cars$dist, 21); pr("faithful", faithful$eruptions, faithful$waiting, 3); pr("women", women$height, women$weight, 70); pr("mtcars wt mpg", mtcars$wt, mtcars$mpg, 3)
pr("airquality", airquality$Temp, airquality$Ozone, 80); for (i in 1:4) pr(paste("anscombe", i), anscombe[[i]], anscombe[[i+4]], 9.5); pr("iris petals", iris$Petal.Length, iris$Petal.Width, 4)
for (n in c("speed","dist")) add(paste("cars", n), "describe", a=f(cars[[n]]), q=list(0,.05,.25,.5,.9,1)); add("rivers","describe",a=f(rivers),q=list(.1,.33)); add("precip","describe",a=f(precip),q=list(.1,.33)); add("islands","describe",a=f(islands),q=list(.1,.33)); add("Nile","describe",a=f(Nile),q=list(.1,.33)); add("lynx","describe",a=f(lynx),q=list(.1,.33))
for (m in c(100, 120)) add(paste("mean precip", m), "one", a=f(precip), against=m/3); add("mean Nile","one",a=f(Nile),against=900,tail="greater")
tab <- function(id, m) add(id, "table", counts=unname(lapply(seq_len(nrow(m)), function(i) as.list(as.integer(m[i,])))))
tab("HairEye", apply(HairEyeColor, 1:2, sum)); tab("Titanic class", apply(Titanic, c(1,4), sum)); tab("Titanic sex", apply(Titanic, c(2,4), sum)); tab("UCB", apply(UCBAdmissions, 1:2, sum)); tab("UCB dept", apply(UCBAdmissions, c(3,1), sum)); tab("mtcars", table(mtcars$cyl, mtcars$gear))
fi <- function(id, m) for (t in c("two_sided","less","greater")) add(paste0(id,"/",t), "fisher", counts=unname(lapply(1:2, function(i) as.list(as.integer(m[i,])))), tail=t, level=if (t=="less") .9 else .95)
fi("tea", matrix(c(3,1,1,3),2)); fi("Titanic sex", apply(Titanic, c(2,4), sum)); fi("UCB sex", apply(UCBAdmissions, 2:1, sum)); fi("mtcars am vs", table(mtcars$am, mtcars$vs)); for (d in 1:6) fi(paste("UCB", d), t(UCBAdmissions[,,d]))
tm <- function(id, l) add(id, "times", groups=ff(l))
w <- reshape(as.data.frame(ChickWeight)[,1:3], idvar="Chick", timevar="Time", direction="wide"); w <- w[complete.cases(w),-1]; tm("ChickWeight", w); tm("ChickWeight 4", w[,1:4])
tm("Indometh", split(Indometh$conc, Indometh$time)); tm("Orange", split(Orange$circumference, Orange$age)); o <- reshape(as.data.frame(OrchardSprays)[,c("decrease","rowpos","treatment")], idvar="rowpos", timevar="treatment", direction="wide"); tm("OrchardSprays", o[,-1]); tm("iris as times", iris[1:50,1:4]); tm("attitude", attitude); tm("sleep", split(sleep$extra, sleep$group))
write(toJSON(C, auto_unbox=TRUE, digits=I(17)), "/v/real.json")
# And as files, for the program itself.
dir.create("/v/csv", showWarnings=FALSE); out <- function(d, f) write.csv(d, paste0("/v/csv/", f, ".csv"), row.names=FALSE)
out(ToothGrowth, "tooth"); out(airquality, "air"); out(as.data.frame(ChickWeight)[,1:3], "chick"); out(cbind(car=rownames(mtcars), mtcars), "cars")
