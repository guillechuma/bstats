"""What SciPy, statsmodels, pingouin, pandas and NumPy answer. Only their own functions, no formulas of ours."""
import json, math, warnings, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm, pingouin as pg
from statsmodels.stats import proportion as smp, multitest, oneway, power as smw
from statsmodels.stats.contingency_tables import Table, mcnemar
warnings.filterwarnings("ignore"); pg.options["round"]=None
COUNTED=("binom","poisson","hyper","geom","nbinom")
A={"two_sided":"two-sided","less":"less","greater":"greater"}; S={"two_sided":"two-sided","less":"smaller","greater":"larger"}
def run(c):
    o={}; k=c["kind"]; t=A[c["tail"]]; lv=c["level"]; a,b=np.array(c["a"]),np.array(c["b"]); q=c["q"]
    def put(lib,**kw):
        for n,v in kw.items(): o[f"{lib}|{n.replace('__','.')}"]=float(v)
    def go(f):
        try: f()
        except Exception as e: o[f"error|{f.__name__} {type(e).__name__} {str(e)[:60]}"]=0
    if k=="describe":
        def d():
            put("numpy",mean=a.mean(),var=a.var(ddof=1),sd=a.std(ddof=1),iqr=np.subtract(*np.percentile(a,[75,25])),**{f"q{i}":np.quantile(a,p) for i,p in enumerate(q)})
            put("scipy",se=stats.sem(a),mad=stats.median_abs_deviation(a),skew=stats.skew(a,bias=False),kurt=stats.kurtosis(a,bias=False),**{f"rank{i}":v for i,v in enumerate(stats.rankdata(a)[:60])})
            if a.min()>0: put("scipy",geo__value=stats.gmean(a),geo__sd=stats.gstd(a))
            s=pd.Series(a); put("pandas",skew=s.skew(),kurt=s.kurt())
            for i,p in enumerate(q):
                ci=stats.quantile_test(a,p=p).confidence_interval(lv)
                if np.isfinite([ci.low,ci.high]).all(): put("scipy",**{f"sim__low{i}":ci.low,f"sim__high{i}":ci.high})
        go(d)
    elif k=="one":
        def d():
            r=stats.ttest_1samp(a,c["against"],alternative=t); ci=r.confidence_interval(lv); put("scipy",t__value=a.mean(),t__p=r.pvalue,t__stat=r.statistic,t__df=r.df,t__low=ci.low,t__high=ci.high)
        go(d)
    elif k=="two":
        def ttests():
            for n,e in (("welch",False),("pooled",True)):
                r=stats.ttest_ind(a,b,equal_var=e,alternative=t); ci=r.confidence_interval(lv); put("scipy",**{n+"__p":r.pvalue,n+"__stat":r.statistic,n+"__df":r.df,n+"__low":ci.low,n+"__high":ci.high})
            m=sm.stats.CompareMeans(sm.stats.DescrStatsW(a),sm.stats.DescrStatsW(b))
            for n,e in (("welch","unequal"),("pooled","pooled")):
                ci=m.tconfint_diff(1-lv,alternative=S[c["tail"]],usevar=e); r=m.ttest_ind(alternative=S[c["tail"]],usevar=e); put("statsmodels",**{n+"__low":ci[0],n+"__high":ci[1],n+"__p":r[1],n+"__df":r[2]})
        go(ttests)
        def mw():
            ties=len(set(c["a"]+c["b"]))<len(a)+len(b); ex=not ties and len(a)<50 and len(b)<50
            r=stats.mannwhitneyu(a,b,alternative=t,method="exact" if ex else "asymptotic"); put("scipy",mw__p=r.pvalue,mw__stat=r.statistic); put("pingouin",mw__effect=pg.compute_effsize(a,b,eftype="CLES"))
        go(mw)
    elif k=="pairs":
        def paired():
            r=stats.ttest_rel(b,a,alternative=t); ci=r.confidence_interval(lv); put("scipy",paired__p=r.pvalue,paired__stat=r.statistic,paired__df=r.df,paired__low=ci.low,paired__high=ci.high)
        go(paired)
        def signed():
            d=np.round(b-a,14-math.ceil(math.log10(max(1,*abs(a),*abs(b))))); z=d[d!=0]; ex=len(z)==len(d)<50 and len(set(abs(z)))==len(z)
            r=stats.wilcoxon(z,alternative=t,method="exact" if ex else "approx",correction=not ex); g=stats.wilcoxon(z,alternative="greater",method="approx"); put("scipy",signed__p=r.pvalue,signed__stat=g.statistic)
        go(signed)
        def corr():
            r=stats.pearsonr(a,b,alternative=t); ci=r.confidence_interval(lv); put("scipy",pearson__value=r.statistic,pearson__p=r.pvalue,pearson__low=ci.low,pearson__high=ci.high)
            r=stats.spearmanr(a,b,alternative=t); put("scipy",spearman__value=r.statistic,**({"spearman__p":r.pvalue} if len(a)>12 else {}))
        go(corr)
        def line():
            r=stats.linregress(a,b,alternative=t); put("scipy",slope__value=r.slope,slope__p=r.pvalue,slope__se=r.stderr,line__intercept=r.intercept,line__r2=r.rvalue**2)
            m=sm.OLS(b,sm.add_constant(a)).fit(); put("statsmodels",slope__value=m.params[1],slope__se=m.bse[1],slope__stat=m.tvalues[1],line__intercept=m.params[0],line__sd=math.sqrt(m.mse_resid),line__r2=m.rsquared)
            if t=="two-sided": ci=m.conf_int(1-lv)[1]; put("statsmodels",slope__p=m.pvalues[1],slope__low=ci[0],slope__high=ci[1])
            f=m.get_prediction([[1,q[0]]]).summary_frame(1-lv).iloc[0]; put("statsmodels",at__value=f["mean"],at__low=f.mean_ci_lower,at__high=f.mean_ci_upper,next__low=f.obs_ci_lower,next__high=f.obs_ci_upper)
        go(line)
    elif k=="prop":
        def d():
            h,n=c["counts"][0]; r=stats.binomtest(h,n,c["against"],alternative=t); ci=r.proportion_ci(lv,method="wilson"); put("scipy",prop__value=r.statistic,prop__p=r.pvalue,prop__low=ci.low,prop__high=ci.high)
            put("statsmodels",prop__p=smp.binom_test(h,n,c["against"],alternative=S[c["tail"]]))
            if t=="two-sided": lo,hi=smp.proportion_confint(h,n,1-lv,"wilson"); put("statsmodels",prop__low=lo,prop__high=hi)
        go(d)
    elif k=="props":
        def d():
            (h,n),(g,m)=c["counts"]; z,p=smp.proportions_ztest([h,g],[n,m],alternative=S[c["tail"]]); put("statsmodels",props__p=p,props__stat=z)
            if t=="two-sided": lo,hi=smp.confint_proportions_2indep(h,n,g,m,method="newcomb",compare="diff",alpha=1-lv); put("statsmodels",props__low=lo,props__high=hi)
            if g:
                # A one-sided interval leaves out twice as much on two sides, and one of those.
                lo,hi=smp.confint_proportions_2indep(h,n,g,m,method="score",compare="ratio",correction=False,alpha=(1-lv)*(1 if t=="two-sided" else 2)); put("statsmodels",times__value=h/n/(g/m),times__p=p,times__stat=z)
                # Its search can stop at a wrong place, such as 0.64 for an end at 0.12.
                if t!="less": put("statsmodels (search)",times__low=lo)
                if t!="greater": put("statsmodels (search)",times__high=hi)
        go(d)
    elif k=="logit" and mine[c["id"]]:
        def lg():
            X=np.array(c["groups"]).T; M=X.mean(0); S=X.std(0); f=sm.Logit(a,sm.add_constant((X-M)/S)).fit(disp=0,method="newton",tol=1e-14,maxiter=200); p=X.shape[1]; w=f.params[1:]/S
            put("statsmodels",log__log=f.llf,log__r2=f.prsquared,log__all__stat=f.llr,log__all__p=f.llr_pvalue,log__intercept=f.params[0]-(w*M).sum(),log__at__value=f.predict([[1,*((np.array(q)-M)/S)]])[0],**{f"log__x{i}__log":w[i] for i in range(p)})
        go(lg)
    elif k=="counts" and c["name"]=="clumped" and mine[c["id"]]:
        def nb():
            X=np.array(c["groups"]).T; M=X.mean(0); S=X.std(0); y=np.array(c["counts"][0]); per=np.array(c["a"] or [1.0]*len(y)); D=sm.add_constant((X-M)/S); start=sm.GLM(y,D,family=sm.families.Poisson(),exposure=per).fit().params
            f=sm.NegativeBinomial(y,D,exposure=per).fit(start_params=[*start,max(mine[c["id"]].get("cnt.clumping",1),1e-3)],method="newton",maxiter=300,disp=0); w=f.params[1:-1]/S
            if f.mle_retvals["converged"] and f.params[-1]>0: put("statsmodels (search)",cnt__intercept=f.params[0]-(w*M).sum(),cnt__log=f.llf,cnt__clumping=f.params[-1],**{f"cnt__x{i}__log":v for i,v in enumerate(w)})
        go(nb)
    elif k=="counts" and mine[c["id"]]:
        def gl():
            X=np.array(c["groups"]).T; M=X.mean(0); S=X.std(0); y=np.array(c["counts"][0]); measured=c["name"]!="poisson"
            f=sm.GLM(y,sm.add_constant((X-M)/S),family=sm.families.Poisson(),exposure=c["a"] or None).fit(tol=1e-14,scale="X2" if measured else None); w=f.params[1:]/S
            put("statsmodels",cnt__intercept=f.params[0]-(w*M).sum(),cnt__r2=1-f.deviance/f.null_deviance,cnt__log=sm.families.Poisson().loglike(y,f.mu),cnt__dispersion=f.pearson_chi2/f.df_resid,cnt__at__value=f.predict([[1,*((np.array(q)-M)/S)]],exposure=[1.0])[0],**{f"cnt__x{i}__log":v for i,v in enumerate(w)})
        go(gl)
    elif k=="trials" and mine[c["id"]]:
        def tr():
            X=np.array(c["groups"]).T; M=X.mean(0); S=X.std(0); h,n=(np.array(v) for v in c["counts"]); f=sm.GLM(np.column_stack([h,n-h]),sm.add_constant((X-M)/S),family=sm.families.Binomial()).fit(tol=1e-15,scale="X2" if c["name"]!="binomial" else None); w=f.params[1:]/S
            put("statsmodels",tri__intercept=f.params[0]-(w*M).sum(),tri__r2=1-f.deviance/f.null_deviance,tri__log=stats.binom.logpmf(h,n,f.mu).sum(),tri__dispersion=f.pearson_chi2/f.df_resid,tri__at__value=f.predict([[1,*((np.array(q)-M)/S)]])[0],**{f"tri__x{i}__log":v for i,v in enumerate(w)})
        go(tr)
    elif k=="amounts" and mine[c["id"]]:
        def am():
            X=np.array(c["groups"]).T; M=X.mean(0); S=X.std(0); y=a/np.mean(a); D=sm.add_constant((X-M)/S)
            f=sm.GLM(y,D,family=sm.families.Gamma(sm.families.links.Log())).fit(start_params=np.zeros(D.shape[1]),tol=1e-15,maxiter=500,scale="X2"); w=f.params[1:]/S
            put("statsmodels",amt__intercept=f.params[0]+math.log(np.mean(a))-(w*M).sum(),amt__r2=1-f.deviance/f.null_deviance,amt__variation=math.sqrt(f.scale),amt__at__value=f.predict([[1,*((np.array(q)-M)/S)]])[0]*np.mean(a),**{f"amt__x{i}__log":v for i,v in enumerate(w)})
        go(am)
    elif k=="regress":
        def d():
            X=np.array(c["groups"]).T; f=sm.OLS(a,sm.add_constant(X)).fit(); p=X.shape[1]
            put("statsmodels",reg__intercept=f.params[0],reg__r2=f.rsquared,reg__adjusted=f.rsquared_adj,reg__sd=math.sqrt(f.scale),**{f"reg__value{i}":f.params[i+1] for i in range(p)})
            put("statsmodels",reg__all__stat=f.fvalue,reg__all__p=f.f_pvalue,**{f"reg__x{i}__se":f.bse[i+1] for i in range(p)})
            if t=="two-sided": put("statsmodels",**{f"reg__x{i}__{n}":v[i+1] for i in range(p) for n,v in (("p",f.pvalues),("low",f.conf_int(1-lv)[:,0]),("high",f.conf_int(1-lv)[:,1]))})
            u=f.get_prediction([[1,*q]]).summary_frame(alpha=1-lv).iloc[0]; put("statsmodels",reg__at__low=u["mean_ci_lower"],reg__at__high=u["mean_ci_upper"],reg__next__low=u["obs_ci_lower"],reg__next__high=u["obs_ci_upper"])
            if len(b):
                R=np.zeros((len(b),p+1)); R[range(len(b)),[int(x)+1 for x in b]]=1; z=f.f_test(R); put("statsmodels",reg__some__stat=z.fvalue,reg__some__p=z.pvalue)
        go(d)
    elif k=="several":
        g=[np.array(x) for x in c["groups"]]
        def an():
            for n,e in (("welch",False),("pooled",True)):
                if n=="welch" and min(x.var() for x in g)==0: continue
                r=stats.f_oneway(*g,equal_var=e); put("scipy",**{n+"__stat":r.statistic,n+"__p":r.pvalue})
                s=oneway.anova_oneway(g,use_var="equal" if e else "unequal",welch_correction=True); put("statsmodels",**{n+"__stat":s.statistic,n+"__p":s.pvalue,n+"__df":s.df[0],n+"__df2":s.df[1]})
            put("statsmodels",pooled__effect=max(0,pooled_omega(g)))
        go(an)
        def kw(): r=stats.kruskal(*g); put("scipy",kw__stat=r.statistic,kw__p=r.pvalue)
        go(kw)
        def lev(): r=stats.levene(*g,center="median"); put("scipy",levene__stat=r.statistic,levene__p=r.pvalue)
        go(lev)
    elif k=="shape":
        def d(): r=stats.shapiro(a); put("scipy (single precision)",shape__w=r.statistic,shape__p=r.pvalue)
        go(d)
    elif k=="change":
        def d():
            x,y,n=c["counts"][0]
            half=stats.binom.pmf(x,x+y,.5)/2
            if t=="two-sided" and x!=y: put("statsmodels",change__p=mcnemar([[n-x-y,x],[y,0]],exact=True).pvalue-2*half)
            if t!="two-sided" and x+y: put("scipy",change__p=stats.binomtest(x,x+y,alternative=t).pvalue-half)
        go(d)
    elif k=="times":
        g=np.array(c["groups"])
        def rm():
            d=pd.DataFrame([(i,j,g[j,i]) for i in range(g.shape[1]) for j in range(g.shape[0])],columns=["s","t","x"]); r=pg.rm_anova(d,dv="x",within="t",subject="s",correction=True,detailed=True,effsize="np2").iloc[0]
            pc=[x for x in r.index if "GG" in x.upper()][0]; put("pingouin",rm__stat=r["F"],rm__p=r[pc],rm__effect=r["np2"],rm__df=(len(g)-1)*r["eps"])
        go(rm)
        def fr():
            r=stats.friedmanchisquare(*g); put("scipy",friedman__stat=r.statistic,friedman__p=r.pvalue)
            d=pd.DataFrame([(i,j,g[j,i]) for i in range(g.shape[1]) for j in range(g.shape[0])],columns=["s","t","x"]); w=pg.friedman(d,dv="x",within="t",subject="s").iloc[0]; put("pingouin",friedman__effect=w["W"])
        go(fr)
    elif k=="table":
        def d():
            m=np.array(c["counts"]); r=stats.chi2_contingency(m,correction=False); T=Table(m,shift_zeros=False).standardized_resids; put("scipy",chi__stat=r.statistic,chi__p=r.pvalue,chi__df=r.dof,chi__effect=stats.contingency.association(m,"cramer"))
            for i in range(m.shape[0]):
                for j in range(m.shape[1]): o[f"scipy|expected{i}{j}"]=float(r.expected_freq[i,j]); o[f"statsmodels|residual{i}{j}"]=float(T[i,j])
        go(d)
    elif k=="known":
        def d():
            n=np.array(c["counts"][0]); e=n.sum()*a/math.fsum(a); r=stats.chisquare(n,e); put("scipy",fit__stat=r.statistic,fit__p=r.pvalue,**{f"expected{i}":v for i,v in enumerate(e)})
            put("statsmodels",fit__effect=sm.stats.gof.chisquare_effectsize(a/math.fsum(a),n/n.sum(),correction=None))
        go(d)
    elif k=="apart":
        def d():
            (h,n),(g,m)=c["counts"]
            # Not its test: score_test_proportions_2indep (0.15.0) has a count where the paper has a group size, and its proportions are not the likeliest. gsDesign has it right.
            if t=="two-sided": lo,hi=smp.confint_proportions_2indep(h,n,g,m,method="newcomb",compare="diff",alpha=1-lv); put("statsmodels",apart__low=lo,apart__high=hi)
        go(d)
    elif k=="fisher":
        def d():
            m=c["counts"]; put("scipy",fisher__p=stats.fisher_exact(m,alternative=t).pvalue); r=stats.contingency.odds_ratio(m); ci=r.confidence_interval(lv,alternative=t); put("scipy (search)",fisher__value=r.statistic,fisher__low=ci.low,fisher__high=ci.high)
        go(d)
    elif k=="adjust":
        for n,m in (("holm","holm"),("bonferroni","bonferroni"),("bh","fdr_bh")):
            for i,v in enumerate(multitest.multipletests(a,method=m)[1]): o[f"statsmodels|{n}{i}"]=float(v)
    elif k=="power":
        def d():
            n=c["name"]; s=S[c["tail"]]; al=1-lv
            v={"means":lambda:smw.TTestIndPower().power(q[0],q[1],al,q[2]/q[1],alternative=s),"mean":lambda:smw.TTestPower().power(q[0],q[1],al,alternative=s),
               "groups":lambda:smw.FTestAnovaPower().power(np.std(q[2:])/q[0],q[1]*len(q[2:]),al,len(q[2:])),
               "props":lambda:smp.power_proportions_2indep(q[0]-q[1],q[1],q[2],q[3]/q[2],al,alternative=s,return_results=False),
               "hazards":lambda:smw.NormalIndPower(ddof=0).power(math.log(q[0]),q[1]*q[2]*(1-q[2]),al,ratio=0,alternative=s),
               "corr":lambda:smw.NormalIndPower(ddof=3).power(math.atanh(q[0]),q[1],al,ratio=0,alternative=s)}[n](); o["statsmodels|power "+n]=float(v)
        go(d)
    elif k=="same":
        a,b,more=[np.array(g) for g in c["groups"]]; d=c["against"]
        def tost():
            put("statsmodels",same__welch__p=sm.stats.ttost_ind(a,b,-d,d,usevar="unequal")[0],same__pooled__p=sm.stats.ttost_ind(a,b,-d,d)[0],same__paired__p=sm.stats.ttost_paired(more,a,-d,d)[0],same__t__p=sm.stats.DescrStatsW(a).ttost_mean(.25-d,.25+d)[0])
        go(tost)
    elif k=="density":
        def kde():
            h=c["q"][3]/a.std(ddof=1); f=stats.gaussian_kde(a,bw_method=h); put("scipy",**{f"density__own{j}":f(u)[0] for j,u in enumerate(c["q"][:3])})
        go(kde)
    elif k=="fitted":
        def d():
            for name,D,fixed,names in (("normal",stats.norm,{},(None,"mean","sd")),("exp",stats.expon,{"floc":0},(None,"mean")),("lnorm",stats.lognorm,{"floc":0},("sd",None,"mean")),("gamma",stats.gamma,{"floc":0},("shape",None,"scale")),("weibull",stats.weibull_min,{"floc":0},("shape",None,"scale"))):
                f=D.fit(a,**fixed); lib="scipy (search)" if name in("gamma","weibull") else "scipy"; names=("mean","sd") if name=="normal" else (None,"mean") if name=="exp" else names
                put(lib,**{f"{name}__{w}":math.log(v) if name=="lnorm" and w=="mean" else v for w,v in zip(names,f) if w},**{f"{name}__likely":D.logpdf(a,*f).sum(),f"{name}__gap":stats.kstest(a,D(*f).cdf).statistic})
        go(d)
    elif k=="dist":
        def d():
            n=c["name"]; p=a[0]
            D={"normal":lambda:stats.norm(*q),"t":lambda:stats.t(*q),"chi2":lambda:stats.chi2(*q),"f":lambda:stats.f(*q),"beta":lambda:stats.beta(*q),"gamma":lambda:stats.gamma(q[0],scale=q[1]),"nct":lambda:stats.nct(*q),"ncf":lambda:stats.ncf(*q),"binom":lambda:stats.binom(int(q[0]),q[1]),"poisson":lambda:stats.poisson(*q),"hyper":lambda:stats.hypergeom(int(q[0]+q[1]),int(q[0]),int(q[2])),
               "unif":lambda:stats.uniform(q[0],q[1]-q[0]),"exp":lambda:stats.expon(scale=q[0]),"weibull":lambda:stats.weibull_min(q[0],scale=q[1]),"lnorm":lambda:stats.lognorm(q[1],scale=math.exp(q[0])),"geom":lambda:stats.geom(q[0],loc=-1),"nbinom":lambda:stats.nbinom(q[0],q[1])}[n]()
            if n in COUNTED: put("scipy",mean=D.mean(),var=D.var(),quantile=D.ppf(p))
            elif math.isfinite(D.mean()) and math.isfinite(D.var()): put("scipy (search)" if n in("nct","ncf") else "scipy",mean=D.mean(),var=D.var())
            if n in COUNTED: x=int(mine[c["id"]]["k"]); put("scipy",k=x,pdf=D.pmf(x),cdf=D.cdf(x),sf=D.sf(x))
            else: x=mine[c["id"]]["quantile"]; put("scipy",quantile=D.ppf(p),pdf=D.pdf(x),cdf=D.cdf(x),sf=D.sf(x))
        go(d)
    return c["id"],o
def pooled_omega(g):
    from statsmodels.formula.api import ols
    d=pd.DataFrame([(i,v) for i,x in enumerate(g) for v in x],columns=["g","x"]); t=sm.stats.anova_lm(ols("x~C(g)",d).fit()); ms=t["mean_sq"].iloc[1]; ss=t["sum_sq"]
    return (ss.iloc[0]-t["df"].iloc[0]*ms)/(ss.sum()+ms)
CASES=json.load(open("cases.json")); mine={r["id"]:dict(zip(r["keys"],[math.nan if v is None else v for v in r["values"]])) for r in json.load(open("bstats.json"))}
if __name__=="__main__":
    with ProcessPoolExecutor(12) as p: json.dump(dict(p.map(run,CASES,chunksize=20)),open("python.json","w"))
