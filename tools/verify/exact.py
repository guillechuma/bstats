"""The exact answer for the cases where libraries lose digits: fractions, and integrals with 30 digits or more."""
# Many processes with one thread each, and not many with many.
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import json, collections, math, zlib
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
import mpmath as m, numpy as np, sys, os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
from likelihood import Trials, binomial, clumped, gamma, logistic, poisson
from differences import differences, spread_out
import survival, bayes
from mixture import mixture
import mixed as levels
from alike import solved
from categories import categories, separated
from settle import is_end
from assumptions import shapiro, levene, change, koopman, apart
from scipy.optimize import linprog
from scipy import stats
m.mp.dps=50
answers=json.load(open("bstats.json")); B={r["id"]:dict(zip(r["keys"],r["values"])) for r in answers}; flat={r["id"] for r in answers if not r["keys"] and any(e.endswith(" too_flat") for e in r["errors"])}; C={c["id"]:c for c in json.load(open("cases.json"))}
out={i:{} for i in C}
def logit(c):
    # Whether some direction tells yes from no without a mistake is a question for linear programming.
    X=np.array(c["groups"]).T; X=np.hstack([np.ones((len(X),1)),(X-X.mean(0))/X.std(0)])*np.where(np.array(c["a"])>0,1,-1)[:,None]
    split=linprog(-X.sum(0),A_ub=np.vstack([-X,X]),b_ub=np.r_[np.zeros(len(X)),np.ones(len(X))],bounds=(None,None)).fun<-1e-6
    return split,{} if split else logistic(c["groups"],c["a"],c["level"],c["tail"],c["q"],[int(x) for x in c["b"]])
def counted(c):
    # Without an end when some direction leaves every row with events alone, and only lowers rows without any.
    y=np.array(c["counts"][0]); X=np.array(c["groups"]).T; X=np.hstack([np.ones((len(X),1)),(X-X.mean(0))/X.std(0)]); none,some=X[y==0],X[y>0]; per=c["a"] or [1.0]*len(y); k=len(c["groups"])
    split=len(none)>0 and linprog(none.sum(0),A_ub=np.vstack([none,-none]),b_ub=np.r_[np.zeros(len(none)),np.ones(len(none))],A_eq=some,b_eq=np.zeros(len(some)),bounds=(None,None)).fun<-1e-6
    return split,{} if split else (lambda *v:clumped(*v[:3],*v[4:]) if c["name"]=="clumped" else poisson(*v))(c["groups"],c["counts"][0],per,c["name"]!="poisson",c["level"],c["tail"],c["q"],[k-2,k-1] if k>1 else [],c["b"])
def mixed(c):
    # The top that bstats found has to be one. When a far wider search finds a higher one, bstats has missed it, which is only fine when that is a few
    # values that lie close together by accident, or when fewer or more groups describe the values better anyway.
    o,b,n,same={},B[c["id"]],len(c["a"]),c["name"]=="same"; x=sorted(c["a"]); cost=lambda k,ln:(2*k if same else 3*k-1)*math.log(n)-2*ln; best=min(b[f"mix.{k}.bic"] for k in range(1,5) if f"mix.{k}.bic" in b)
    for k in range(1,5):
        mine=[[b[f"mix.{k}.{p}{j}"] for j in range(k)] for p in ("share","mean","sd")] if f"mix.{k}.ln" in b else None
        far=mixture(c["a"],k,same); found=mine and mixture(c["a"],k,same,mine,starts=0)
        if far and (not found or far[0]>found[0]+1e-7): assert cost(k,far[0])>best or min(far[3])<.15*max(far[3]),f"{c['id']}: missed {k} groups {far}"
        if not found: assert not mine,f"{c['id']}: {k} groups are no top"; continue
        ln,share,mean,sd=found; u=(c["q"][0]-mean)/sd; p=share/sd*np.exp(-u*u/2); below=np.array([float(np.dot(share,stats.norm.cdf((v-mean.astype(float))/sd.astype(float)))) for v in x])
        o|={f"{k}.ln":ln,f"{k}.bic":cost(k,ln),f"{k}.gap":max(max(sum(w<=v for w in x)/n-f,f-sum(w<v for w in x)/n) for v,f in zip(x,below))}
        for j in range(k): o|={f"{k}.share{j}":float(share[j]),f"{k}.mean{j}":float(mean[j]),f"{k}.sd{j}":float(sd[j]),f"{k}.at{j}":float(p[j]/p.sum())}
    return o
def tried(c):
    # Without an end when some direction leaves every row with both hits and misses alone, and suits all the others.
    h,n=(np.array(v) for v in c["counts"]); X=np.array(c["groups"]).T; X=np.hstack([np.ones((len(X),1)),(X-X.mean(0))/X.std(0)]); k=len(c["groups"]); mixed=(h>0)&(h<n); Z=(X*np.where(h>0,1,-1)[:,None])[~mixed]
    split=len(Z)>0 and linprog(-Z.sum(0),A_ub=np.vstack([-Z,Z]),b_ub=np.r_[np.zeros(len(Z)),np.ones(len(Z))],A_eq=X[mixed] if mixed.any() else None,b_eq=np.zeros(mixed.sum()) if mixed.any() else None,bounds=(None,None)).fun<-1e-6
    return split,{} if split else binomial(c["groups"],*c["counts"],c["name"]!="binomial",c["level"],c["tail"],c["q"],[k-2,k-1] if k>1 else [],c["b"])
def shared(c):
    # Rows of the same subjects, on all rows at once. The search starts at up to 200 places, and where bstats ended: whichever top is higher counts.
    b=B[c["id"]]; near=None if c["name"] else [b["lme.sd"],*(b[f"lme.s{j}.sd"] for j in range(len(c["counts"])))]
    k=len(c["groups"])
    try: o=levels.mixed(c["groups"],c["a"],[(g,[int(v) for v in c["name"]] if j==0 else []) for j,g in enumerate(c["counts"])],c["level"],c["tail"],c["b"],[k-2,k-1] if k>1 else [],c["q"],near=near)
    except ArithmeticError as e: raise ArithmeticError(f"{c['id']}: bstats has an answer, and there is none: {e}")
    se=lambda n:n[:-5]+"se" if n.endswith(".error") else n; return {se(n):v for n,v in o.items() if k>1 or not n.startswith("all.")}
def refused(c):
    # Why bstats gave no mixed model: every row its own subject, nothing left inside them, two kinds that say the same, variances that can't be told apart,
    # or data that is as likely with nothing left inside subjects.
    of=[[[g,[int(v) for v in c["name"]] if j==0 else []] for j,g in enumerate(c["counts"])]][0]; n=len(c["a"]); own=[len(set(g))*(1+len(v)) for g,v in of]
    if max(own)>=n or len({tuple({s:i for i,s in reversed(list(enumerate(g)))}[s] for s in g) for g,_ in of})<len(of): return True
    M=levels.Model(c["groups"],c["a"],of)
    try:
        v=M.fit()
        # Less than lib/mixed.blood goes on with.
        if v[0]<(1.01e-7 if max(len(v) for _,v in of) else 1e-10): return True
        levels.mixed(c["groups"],c["a"],of,at=c["q"],variances=v)
    except ArithmeticError: return True
    return M.nothing_left(v)
def vague(c,said):
    # Every test that bstats refused for having too few subjects has less than half a degree of freedom, an F below 0, or an error that is the root of a number below 0.
    o=shared(c); return all(o[f"{k}.df2" if k in("all","some") else f"{k}.df"]<.5 or not o[f"{k}.firm"] or k in("all","some") and o[f"{k}.stat"]<0 for k in (e[4:].split()[0] for e in said))
def together(c):
    # Rows of the same subjects with outcomes that aren't averages, with 18 digits and far more places for the base of each.
    who,y=c["counts"][:2]; events=c["name"] in("counts","poisson"); per=c["a"] or [1.0]*len(y); rows=[(v,np.log(np.longdouble(t))) for v,t in zip(y,per)] if events else [(v,(c["counts"][2][j] if len(c["counts"])>2 else 1)-v) for j,v in enumerate(y)]
    o=solved(c["groups"],rows,who,events,c["name"] in("counts","trials"),c["level"],c["name"]=="yes"); out={"alk.sd":o["sd"],"alk.intercept":o["intercept"],"alk.dispersion":o["dispersion"],"alk.all.p":o["overall"][0],"alk.all.stat":o["overall"][1],**({"alk.ln":o["log_likelihood"]} if "log_likelihood" in o else {})}
    for j,t in enumerate(o["tests"]): out.update({f"alk.x{j}.log":o["coefficients"][j],f"alk.x{j}.df":o["df"][levels_inside(c["groups"][j],who)],**{f"alk.x{j}.{k}":v for k,v in zip(("value","low","high","p","stat"),t)}})
    out["alk.average"]=o["average"]; out.update({f"alk.differ{j}":v for j,v in enumerate(o["differ"])}); out.update({f"alk.at.{k}":v for k,v in zip(("value","low","high"),o["middle"])}); return out
def picked(c):
    y,pair=c["counts"]; k=len(c["groups"]); ordered=c["name"]=="ordered"; split=separated(c["groups"],y,ordered)
    return split,{} if split else categories(c["groups"],y,ordered,c["level"],c["tail"],c["q"],[k-2,k-1] if k>1 else [],c["b"],pair)
GAPS={"logit":"log.gap","trials":"tri.gap"}
def gap_of(c): return GAPS.get(c["kind"]) or ("ord.gap" if c["name"]=="ordered" else "cat.gap")
def gaps(c):
    # Averages of chances can have several ends. When this and bstats differ, it looks again from many more places, and the furthest end counts.
    name=gap_of(c); mine={k[len(name):]:v for k,v in B[c["id"]].items() if k.startswith(name)}; y=[int(v>.5) for v in c["a"]] if c["kind"]=="logit" else Trials(*c["counts"],c["name"]!="binomial") if c["kind"]=="trials" else c["counts"][0]
    # Some ends are where 1 of 200 starts leads. Those that bstats has further out than this get the longest look.
    for starts in (None,60,300 if c["kind"]=="picks" else 2000):
        # An end where the average is all but flat only has ordinary digits.
        found={k.replace(".rough",""):mine[k[:-6]] if k.endswith(".rough") and abs(mine[k[:-6]]-v)<1e-6 else v for k,v in differences(c["groups"],y,*spread_out(c["groups"]),c["level"],c["name"]=="ordered" if c["kind"]=="picks" else None,starts).items()}
        if all(abs(mine[k]-v)<=max(1e-13,1e-9*abs(v)) for k,v in found.items()): break
        if starts and not any((v-mine[k])*(1 if k.endswith(".low") else -1)>1e-13 for k,v in found.items() if k.endswith((".low",".high"))): break
    return {name+k:v for k,v in found.items()}
def levels_inside(x,who): return int(len(set(zip(who,x)))>len(set(who)))
def apart_already(c):
    # The bases make no difference to whether some direction leaves every row with one outcome only.
    d=dict(c,b=[1.0]*len(c["groups"]),q=[0.0]*len(c["groups"]))
    return (logit(dict(d,a=[float(v) for v in c["counts"][1]])) if c["name"]=="yes" else counted(dict(d,name="poisson",counts=[c["counts"][1]])) if c["name"] in("counts","poisson") else tried(dict(d,name="binomial",counts=c["counts"][1:])))[0]
def amounts(c): k=len(c["groups"]); return gamma(c["groups"],c["a"],c["level"],c["tail"],c["q"],[k-2,k-1] if k>1 else [],c["b"])
def assumed(c):
    # The SmLs files have 13 digits and equal distances, which are only equal as written. bstats takes them as equal too.
    if c["kind"]=="shape": return dict(zip(("shape.w","shape.p"),shapiro(c["a"])))
    if c["kind"]=="several": f=levene(c["groups"],*[lambda v:F(repr(v))]*("NIST SmLs" in c["id"])); p=welch(c["groups"]); return {**(dict(zip(("levene.stat","levene.p","levene.effect"),f)) if f else {}),**({"welch.p":p} if p is not None else {})}
    if c["kind"]=="props": (h,n),(g,k)=c["counts"]; return {"times."+e:v for e,v in koopman(h,n,g,k,c["tail"],c["level"]).items()} if g else {}
    if c["kind"]=="apart": (h,n),(g,k)=c["counts"]; return dict(zip(("apart.stat","apart.p"),apart(h,n,g,k,c["against"],c["tail"])))
    return {"change."+k:v for k,v in change(*c["counts"][0],c["tail"],c["level"]).items()}
def welch(groups):
    # For the numbers as they are stored. On NIST's hardest sets the libraries have no digit of it.
    G=[[F(v) for v in g] for g in groups]; k=len(G); n=[len(g) for g in G]; a=[sum(g)/len(g) for g in G]; s=[sum((v-q)**2 for v in g)/(len(g)-1) if len(g)>1 else 0 for g,q in zip(G,a)]
    if not all(s): return None
    w=[p/q for p,q in zip(n,s)]; W=sum(w); mid=sum(p*q for p,q in zip(w,a))/W; lost=sum((1-p/W)**2/(q-1) for p,q in zip(w,n)); f=sum(p*(q-mid)**2 for p,q in zip(w,a))/(k-1)/(1+F(2*(k-2),k*k-1)*lost); df=(k*k-1)/(3*lost)
    real=lambda v:m.mpf(v.numerator)/v.denominator; return float(m.betainc(real(df)/2,m.mpf(k-1)/2,0,real(df/(df+(k-1)*f)),regularized=True))
def belief(c):
    v={k[7:]:x for k,x in B[c["id"]].items() if k.startswith("belief.")}; q,lv=c["q"],c["level"]
    if not v: return {}
    if c["kind"]=="relations":
        a,b=c["a"],c["b"]; ln,tails,r=bayes.correlation(a,b,q[0],float); return {**bayes.looked(v,tails,lv,0.0,q[1],max(1-abs(r),1e-9)/math.sqrt(len(a))*1e-3),"factor":ln/math.log(10)}
    if c["kind"] in("slopes","rates"):
        case=dict(a=c["a"],b=c["b"],prior=q,against=c["against"],events=[x[0] for x in c["counts"]],exposure=c["a"]); ln,tails,_,step,_=bayes.known(c["kind"],case); base=c["against"] if c["kind"]=="slopes" and q[0] else 0.0
        near={k:x-base if k in("median","low","high") else x for k,x in v.items()}; o=bayes.looked(near,tails,lv,c["against"]-base,q[1] if c["kind"]=="slopes" else None,min(step,near["low"] if c["kind"]=="rates" else step)*1e-3,1e-6 if c["kind"]=="rates" else 0)
        return {**{k:x+base if k in("median","low","high") else x for k,x in o.items()},**({"factor":ln/math.log(10)} if ln is not None else {})}
    if c["kind"]=="beliefs":
        a,b,at=c["a"],c["b"] or None,c["against"]; d=bayes.distance(a,b,at); se=float(m.sqrt(d[2]/d[3]/d[1]))
        if q[0]==0: tails=bayes.fast_flat(a,b) if b else (lambda t: lambda x:tuple(map(float,t(x))))(bayes.flat(a)); return bayes.looked(v,tails,lv,at,q[1],se*1e-3,number=float if b else m.mpf)
        # Counted from what it is tested against, as the reference does.
        near={k:x-at if k in("median","low","high") else x for k,x in v.items()}; ln,tails=bayes.cauchy(d,q[0]); o=bayes.looked(near,tails,lv,0.0,q[1],se*1e-3)
        return {**{k:x+at if k in("median","low","high") else x for k,x in o.items()},"factor":ln/math.log(10)}
    (h,n),*two=c["counts"]; a,b=q[0]+h,q[1]+n-h; sd=math.sqrt(a*b/(a+b+1))/(a+b)
    if two:
        (g,k),=two; r,s=q[0]+g,q[1]+k-g; at,ln=0.0,bayes.shares(h,n,g,k,q[0],q[1]); tails=lambda x:(bayes.fast_apart(r,s,a,b,-x),bayes.fast_apart(a,b,r,s,x))
    else: at=c["against"]; ln=bayes.share(h,n,q[0],q[1],at); tails=bayes.beta_sides(a,b)
    return {**bayes.looked(v,tails,lv,at,q[2],sd*1e-3*(1 if two else min(1,v["median"]/sd))),"factor":float(ln)/math.log(10)}
def waited(c):
    o,q,lv={},c["q"],c["level"]; groups=list(zip(c["groups"],c["counts"])); root_=lambda v:float(survival.real(v)) if isinstance(v,F) else float(v)
    def put(k,names,vs): o.update({f"{k}.{n}":root_(v) for n,v in zip(names,vs) if v is not None})
    for g,(w,e) in enumerate(groups):
        for i in range(4): put(f"km{g}.{i}",("value","low","high"),survival.waiting(w,e,q[i]*max(w),lv))
        for i in (4,5): put(f"wait{g}.{i}",("value","low","high"),survival.quantile(w,e,q[i],lv))
        v=survival.average(w,e,.9*max(w),lv)
        if v[1]: put(f"mean{g}",("value","se","low","high"),v)
    until=min(max(w) for w,_ in groups); (one,u,*_),(two,v,*_)=[survival.average(w,e,until,lv) for w,e in groups[:2]]; s=m.sqrt(u*u+v*v)
    if s:
        z=(one-two)/s; t=c["tail"]; h=m.sqrt(2)*m.erfinv(1-2*((1-m.mpf(lv))/(2 if t=="two_sided" else 1)))*s
        put("meandiff",("value","stat","p","low","high"),(one-two,z,{"two_sided":m.erfc(abs(z)/m.sqrt(2)),"less":m.ncdf(z),"greater":m.ncdf(-z)}[t],-m.inf if t=="less" else one-two-h,m.inf if t=="greater" else one-two+h))
    E,f=survival.log_rank(groups); o.update({f"expected{g}":root_(v) for g,v in enumerate(E)})
    if f: put("logrank",("stat","df","p","effect"),f)
    return o
def ordered(c):
    # Without an end when some direction puts everyone who has the event at least as high as all who were waiting then.
    w,e=np.array(c["a"]),np.array(c["counts"][0],bool); X=np.array(c["groups"]).T; X=(X-X.mean(0))/X.std(0); P=c["counts"][1] if len(c["counts"])>1 else None; D=[X[i]-X[j] for i in np.where(e)[0] for j in np.where(w>=w[i])[0] if (P is None or P[i]==P[j]) and (X[i]!=X[j]).any()]
    # Whoever was only seen before the first event was compared with nobody. bstats asks for 2 more rows than columns of the others.
    if sum(any(e[i] and w[j]>=w[i] and (P is None or P[i]==P[j]) for i in range(len(w))) for j in range(len(w)))<X.shape[1]+2: return True,{}
    # A column that is the same for everyone who is compared, or follows from the others there.
    if not D or np.linalg.matrix_rank(np.array(D))<X.shape[1]: return True,{}
    split=linprog(-np.sum(D,0),A_ub=np.vstack([-np.array(D),D]),b_ub=np.r_[np.zeros(len(D)),np.ones(len(D))],bounds=(None,None)).fun<-1e-6; k=X.shape[1]
    return split,{} if split else survival.cox(c["groups"],c["a"],c["counts"][0],c["level"],c["tail"],c["q"],[k-2,k-1] if k>1 else [],c["b"],c["against"],**({} if P is None else {"within":P}))
def stratified(c):
    k=len(c["groups"]); parts=[[([w for w,p in zip(c["groups"][g],c["counts"][k+g]) if p==s],[e for e,p in zip(c["counts"][g],c["counts"][k+g]) if p==s]) for g in range(k)] for s in range(4)]
    E,f=survival.log_rank(*parts); return {**{f"expected{g}":float(v) for g,v in enumerate(E)},**(dict(zip(("logrank.stat","logrank.df","logrank.p","logrank.effect"),map(float,f))) if f else {})}
def smooth(c):
    # Silverman's rule and the sum, with 50 digits.
    x=[m.mpf(v) for v in c["a"]]; n=len(x); a=sum(x)/n; sd=m.sqrt(sum((v-a)**2 for v in x)/(n-1)); s=sorted(x); at=lambda p:(lambda h:s[int(h)]+(h-int(h))*(s[min(int(h)+1,n-1)]-s[int(h)]))(m.mpf(p)*(n-1)); i=(at(.75)-at(.25))/m.mpf("1.34"); w=m.mpf("0.9")*(min(sd,i) if i>0 else sd)*m.mpf(n)**m.mpf("-0.2")
    f=lambda u,h:sum(m.exp(-((u-v)/h)**2/2) for v in x)/(n*h*m.sqrt(2*m.pi)); return {"density.width":float(w),**{f"density.at{j}":float(f(m.mpf(u),w)) for j,u in enumerate(c["q"][:3])},**{f"density.own{j}":float(f(m.mpf(u),m.mpf(c["q"][3]))) for j,u in enumerate(c["q"][:3])}}
# The slowest first, so that the others fill the gaps.
errors={r["id"]:r["errors"] for r in answers}; pool=ProcessPoolExecutor(8); same_ones=[c for c in C.values() if c["kind"]=="alike" and B[c["id"]]]; bases=pool.map(together,same_ones); set_apart=[c for c in C.values() if c["kind"]=="alike" and "alike separated" in errors[c["id"]]]; set_apart_why=pool.map(apart_already,set_apart)
sorted_out=[c for c in C.values() if c["kind"]=="picks"]; sorts=pool.map(picked,sorted_out)
several=[c for c in C.values() if c["kind"]=="logit"]; found=pool.map(logit,several,chunksize=4)
events=[c for c in C.values() if c["kind"]=="counts"]; rates=pool.map(counted,events,chunksize=4)
costs=[c for c in C.values() if c["kind"]=="amounts" and B[c["id"]]]; sizes=pool.map(amounts,costs,chunksize=4)
blended=[c for c in C.values() if c["kind"]=="mixture"]; mixtures=pool.map(mixed,blended)
grouped=[c for c in C.values() if c["kind"]=="mixed" and B[c["id"]]]; leveled=pool.map(shared,grouped)
no_model=[c for c in C.values() if c["kind"]=="mixed" and "mixed inseparable" in errors[c["id"]]]; no_model_why=pool.map(refused,no_model); unsure=[c for c in C.values() if c["kind"]=="mixed" and any(e.startswith("lme.") and e.endswith(" few_subjects") for e in errors[c["id"]])]; unsure_why=pool.map(vague,unsure,[errors[c["id"]] for c in unsure])
drawn=[c for c in C.values() if c["kind"]=="trials"]; parted=pool.map(tried,drawn,chunksize=4)
# A search with several categories takes up to a minute, so a third of those, always the same ones.
moved=[c for c in C.values() if c["kind"] in("logit","trials","picks") and any(k.startswith(gap_of(c)) for k in B[c["id"]]) and (c["kind"]!="picks" or zlib.crc32(c["id"].encode())%3==0)]; moves=pool.map(gaps,moved)
watched=[c for c in C.values() if c["kind"]=="waits"]; curves=pool.map(waited,watched,chunksize=2); hazards=[c for c in C.values() if c["kind"]=="hazards"]; orders=pool.map(ordered,hazards,chunksize=2)
layers=[c for c in C.values() if c["kind"]=="strata"]; inside=pool.map(stratified,layers,chunksize=4); shapes=[c for c in C.values() if c["kind"]=="density"]; smoothed=pool.map(smooth,shapes,chunksize=4)
believed=[c for c in C.values() if c["kind"] in("beliefs","parts","relations","slopes","rates")]; posteriors=pool.map(belief,believed,chunksize=2)
others=[c for c in C.values() if c["kind"] in("shape","several","change","props","apart")]; assumptions=pool.map(assumed,others,chunksize=4)
def judge(i,k,truth): out[i]["exact|"+k]=float(m.mpf(truth.numerator)/truth.denominator if isinstance(truth,F) else truth)
root=lambda f: m.sqrt(m.mpf(f.numerator)/f.denominator)
over_root=lambda v,f: float(m.mpf(v.numerator)/v.denominator/root(f))
def mom(x): n=len(x); a=sum(x)/n; return a,sum((v-a)**2 for v in x)
def ends(i,name,value,square,df,c):
    # Student's t around a value whose error has this square. Values around 100,000 leave the other libraries about 9 digits of an end.
    real=lambda f:m.mpf(f.numerator)/f.denominator; df,at,se,way=real(F(df)),real(value),root(square),c["tail"]; both=lambda t:m.betainc(df/2,.5,0,df/(df+t*t),regularized=True)
    lost=(1-m.mpf(c["level"]))*(1 if way=="two_sided" else 2); T=m.findroot(lambda t:both(t)-lost,abs(float(stats.t.ppf(float(lost)/2,float(df))))); half=both(at/se)
    judge(i,name+".p",half if way=="two_sided" else half/2 if (at<0)==(way=="less") else 1-half/2)
    if way!="less": judge(i,name+".low",at-T*se)
    if way!="greater": judge(i,name+".high",at+T*se)
# noncentral t and F by integration / series
def ncts(df,d,x):
    dens=lambda s: 2*m.exp(df/m.mpf(2)*m.log(df/m.mpf(2))-m.loggamma(df/m.mpf(2))+(df-1)*m.log(s)-df*s*s/2)
    w=1/m.sqrt(2*df); pts=[0]+[p for p in [1-12*w,1-6*w,1-2*w,1,1+2*w,1+6*w,1+12*w,1+30*w] if p>0]
    g=lambda h: m.quad(lambda s: dens(s)*h(s) if s else m.mpf(0),pts)
    return g(lambda s:m.ncdf(x*s-d)),g(lambda s:m.ncdf(d-x*s)),g(lambda s:s*m.npdf(x*s-d))
m.mp.dps=30
for i,c in C.items():
    if c["kind"]=="dist" and c["name"] in("nct","ncf"):
        x=m.mpf(B[i]["quantile"]); q=c["q"]
        if c["name"]=="nct": lo,up,pd=ncts(m.mpf(q[0]),m.mpf(q[1]),x)
        else:
            a,b,h=m.mpf(q[0]),m.mpf(q[1]),m.mpf(q[2])/2; y=a*x/(a*x+b); lo=up=pd=m.mpf(0)
            for j in range(200):
                wt=m.exp(-h)*h**j/m.factorial(j); A=a/2+j; lo+=wt*m.betainc(A,b/2,0,y,regularized=True); up+=wt*m.betainc(A,b/2,y,1,regularized=True); pd+=wt*y**(A-1)*(1-y)**(b/2-1)/m.beta(A,b/2)*a*b/(a*x+b)**2
        for k,t in (("cdf",lo),("sf",up),("pdf",pd)): judge(i,k,t)
        # A step of Newton's method from bstats's answer: tiny when that is right, and large when it isn't.
        judge(i,"quantile",x-(lo-m.mpf(c["a"][0]))/pd)
m.mp.dps=50
for i,c in C.items():
    if c["kind"]=="fitted" and "weibull.shape" in B[i]:
        # R and SciPy search for these, and stop early now and then.
        x=[m.mpf(v) for v in c["a"]]; n=len(x); logs=[m.log(v) for v in x]; mid=sum(logs)/n; top=max(logs)
        def lean(k): w=[m.exp(k*(l-top)) for l in logs]; return sum(p*l for p,l in zip(w,logs))/sum(w)-mid-1/k
        k=m.findroot(lean,B[i]["weibull.shape"]); s=(sum(v**k for v in x)/n)**(1/k); below=lambda v:1-m.exp(-(v/s)**k)
        judge(i,"weibull.shape",k); judge(i,"weibull.scale",s); judge(i,"weibull.likely",sum(m.log(k/s)+(k-1)*m.log(v/s)-(v/s)**k for v in x))
        judge(i,"weibull.gap",max(max(below(v)-m.mpf(sum(w<v for w in x))/n,m.mpf(sum(w<=v for w in x))/n-below(v)) for v in x))
    if c["kind"]=="pairs":
        x,y=[F(v) for v in c["a"]],[F(v) for v in c["b"]]; n=len(x); (mx,sx),(my,sy)=mom(x),mom(y); sxy=sum((p-mx)*(q-my) for p,q in zip(x,y)); s=sxy/sx; rss=sy-s*sxy
        judge(i,"slope.value",s); judge(i,"line.intercept",my-s*mx)
        # Points on one line leave nothing to judge it by.
        judge(i,"line.sd",root(rss/(n-2)))
        # Exactly on a line there is no end to how surprising that is, and others divide by what rounding leaves.
        if not rss: judge(i,"line.r2",F(1)); judge(i,"pearson.stat",math.inf if sxy>0 else -math.inf)
        else:
            se=root(rss/(n-2)/sx); judge(i,"slope.stat",m.mpf(s.numerator)/s.denominator/se); judge(i,"line.r2",sxy*sxy/sx/sy)
            q=F(c["q"][0]); at=my+s*(q-mx); av=m.mpf(at.numerator)/at.denominator; T=m.findroot(lambda t:m.betainc((n-2)/m.mpf(2),.5,0,(n-2)/(n-2+t*t),regularized=True)-(1-m.mpf(c["level"])),B[i]["at.high"] and abs((B[i]["at.high"]-B[i]["at.value"]))/float(root(rss/(n-2)*(F(1,n)+(q-mx)**2/sx))))
            for nm,e in (("at",F(1,n)+(q-mx)**2/sx),("next",1+F(1,n)+(q-mx)**2/sx)): h=T*root(rss/(n-2)*e); judge(i,nm+".low",av-h); judge(i,nm+".high",av+h)
    if c["kind"]=="describe":
        e=[B[i][k] for k in B[i] if k.startswith("edge")]
        for j in range(len(e)-1): judge(i,f"bin{j}",sum(e[j]<=v<e[j+1] for v in c["a"]))
    if c["kind"]=="pairs":
        n=len(c["a"]); rank=lambda x:[2*sum(w<v for w in x)+sum(w==v for w in x)-1 for v in x]; a,b=rank(c["a"]),rank(c["b"]); seen=sum(v*w for v,w in zip(a,b)); share=None
        if n<=12:
            top=sum(v*w for v,w in zip(sorted(a),sorted(b)))+1; at={0:np.eye(1,top,dtype=np.int64)[0]}
            for v in a:
                new={}
                for used,ways in at.items():
                    for j,w in enumerate(b):
                        if used>>j&1: continue
                        to=new.setdefault(used|1<<j,np.zeros(top,dtype=np.int64)); to[v*w:]+=ways[:top-v*w]
                at=new
            ways=at[(1<<n)-1]; total=int(ways.sum()); share=F(int(ways[:seen+1].sum()),total),F(int(ways[seen:].sum()),total)
        elif len(set(a))==len(set(b))==n and (a==b or a==[2*n-2-v for v in b]): share=(F(1),F(1,int(m.factorial(n))))[::1 if a==b else -1]
        if share: below,above=share; judge(i,"spearman.p",{"less":below,"greater":above,"two_sided":min(2*min(below,above),F(1))}[c["tail"]])
    if c["kind"]=="crossed":
        g=[[F(x) for x in v] for v in c["groups"]]; n=[len(v) for v in g]; mu=[sum(v)/len(v) for v in g]; V=[sum((x-k)**2 for x in v)/(len(v)-1) for v,k in zip(g,mu)]
        rows,wide=int(c["q"][0]),int(c["q"][1]); k=rows*wide; N=sum(n); pooled=sum(v*(x-1) for v,x in zip(V,n))/(N-k); w=[F(x) for x in c["b"]]; value=sum(x*y for x,y in zip(w,mu))
        for name,e in (("contrast",[v/x for v,x in zip(V,n)]),("pooledcontrast",[pooled/x for x in n])):
            if any(e): judge(i,name+".value",float(value)); judge(i,name+".stat",over_root(value,sum(x*x*y for x,y in zip(w,e))))
            if any(e) and i.endswith(" far"):
                u=[x*x*y for x,y in zip(w,e)]; ends(i,name,value,sum(u),N-k if name[0]=="p" else sum(u)**2/sum(x*x/(y-1) for x,y in zip(u,n)),c)
        side=lambda at,j:(at==j)-(at==0)
        A=[[side(x//wide,j) for x in range(k)] for j in range(1,rows)]; D=[[side(x%wide,j) for x in range(k)] for j in range(1,wide)]
        for name,M in (("first",A),("second",D),("both",[[x*y for x,y in zip(p,q)] for p in A for q in D])):
            q=len(M); cm=[sum(x*y for x,y in zip(row,mu)) for row in M]
            for way,e in (("welch",[v/x for v,x in zip(V,n)]),("pooled",[pooled/x for x in n])):
                if not all(e): continue
                T=[[sum(x*y*z for x,y,z in zip(p,o,e)) for o in M]+[cm[j]]+M[j] for j,p in enumerate(M)]
                for a in range(q):
                    p=next(b for b in range(a,q) if T[b][a]); T[a],T[p]=T[p],T[a]; T[a]=[x/T[a][a] for x in T[a]]
                    for b in range(q):
                        if b!=a and T[b][a]: T[b]=[x-T[b][a]*y for x,y in zip(T[b],T[a])]
                f=sum(cm[j]*T[j][q] for j in range(q)); u=sum((e[x]*sum(M[j][x]*T[j][q+1+x] for j in range(q)))**2/(n[x]-1) for x in range(k)) if way=="welch" else 0
                f/=q+2*u-6*u/(q+2); more=q*(f-1); judge(i,f"{way}.{name}.stat",float(f)); judge(i,f"{way}.{name}.effect",max(float(more/(more+N)),0.0))
    if c["kind"]=="tally" and "nbinom.successes" in B[c["id"]]:
        # Where the slope is 0, next to what bstats says. There is one such size.
        y=collections.Counter(int(v) for v in c["counts"][0]); n=sum(y.values()); u=m.mpf(sum(v*w for v,w in y.items()))/n
        size=m.findroot(lambda h:sum(w*(m.digamma(h+v)-m.digamma(h)) for v,w in y.items())+n*m.log(h/(h+u)),m.mpf(B[c["id"]]["nbinom.successes"])); judge(c["id"],"nbinom.successes",size)
        # R stops its search for the size a little early, which shows in how far the fit is from the values.
        one,below,seen,gap=(size/(size+u))**size,m.mpf(0),0,m.mpf(0)
        for v in range(max(y)+1): below+=one; seen+=y[v]; gap=max(gap,abs(m.mpf(seen)/n-below)); one*=(size+v)/(v+1)*u/(size+u)
        judge(c["id"],"nbinom.gap",gap)
    if i.endswith(" far") and c["kind"] in ("two","pairs"):
        x,y=[F(v) for v in c["a"]],[F(v) for v in c["b"]]; (xm,xs),(ym,ys)=mom(x),mom(y); n,k=len(x),len(y)
        if c["kind"]=="two" and xs and ys:
            u,v=xs/(n*(n-1)),ys/(k*(k-1)); ends(i,"welch",xm-ym,u+v,(u+v)**2/(u*u/(n-1)+v*v/(k-1)),c); ends(i,"pooled",xm-ym,(xs+ys)/(n+k-2)*(F(1,n)+F(1,k)),n+k-2,c)
        if c["kind"]=="pairs" and n>2 and xs:
            slope=sum((p-xm)*(q-ym) for p,q in zip(x,y))/xs; left=ys-slope*slope*xs
            if left>0: ends(i,"slope",slope,left/(n-2)/xs,n-2,c)
    if c["kind"]=="regress":
        X=[[F(v) for v in x] for x in c["groups"]]; y=[F(v) for v in c["a"]]; n,p=len(y),len(X); g=[F(v) for v in c["q"]]
        mx=[sum(x)/n for x in X]; my=sum(y)/n; Z=[[v-u for v in x] for x,u in zip(X,mx)]; w=[v-my for v in y]; dot=lambda a,b:sum(s*t for s,t in zip(a,b))
        A=[[dot(a,b) for b in Z]+[dot(a,w)]+[F(i==j) for j in range(p)] for i,a in enumerate(Z)]
        for i in range(p):
            j=next(j for j in range(i,p) if A[j][i]); A[i],A[j]=A[j],A[i]; e=A[i][i]; A[i]=[v/e for v in A[i]]
            for j in range(p):
                if j!=i and A[j][i]: e=A[j][i]; A[j]=[u-e*v for u,v in zip(A[j],A[i])]
        co=[A[i][p] for i in range(p)]; V=[A[i][p+1:] for i in range(p)]; left=[v-dot(co,row) for v,row in zip(w,zip(*Z))]; rss=dot(left,left); yy=dot(w,w); df=n-p-1; s2=rss/df
        judge(i:=c["id"],"reg.intercept",my-dot(co,mx)); judge(i,"reg.r2",1-rss/yy); judge(i,"reg.all.effect",1-rss/yy); judge(i,"reg.adjusted",1-s2/(yy/(n-1))); judge(i,"reg.sd",root(s2) if rss>F(1,10**20)*yy else F(0))
        for j in range(p): judge(i,f"reg.value{j}",co[j])
        if rss:
            judge(i,"reg.all.stat",(yy-rss)/p/s2); at=my+dot(co,[a-b for a,b in zip(g,mx)]); judge(i,"reg.at.value",at)
            for j in range(p): se=root(s2*V[j][j]); judge(i,f"reg.x{j}.value",co[j]); judge(i,f"reg.x{j}.se",se); q2=co[j]**2/(s2*V[j][j]); judge(i,f"reg.x{j}.effect",q2/(q2+df)); judge(i,f"reg.x{j}.stat",m.mpf(co[j].numerator)/co[j].denominator/se); judge(i,f"reg.wider{j}",root(V[j][j]*dot(Z[j],Z[j])))
            if "NIST" in i or i.endswith(" far"):
                real=lambda f:m.mpf(f.numerator)/f.denominator; both=lambda t:m.betainc(m.mpf(df)/2,.5,0,df/(df+t*t),regularized=True); reach=lambda q:m.findroot(lambda t:both(t)-q,abs(float(stats.t.ppf(float(q)/2,df)))); lost=1-m.mpf(c["level"]); way=c["tail"]
                d=[a-b for a,b in zip(g,mx)]; e=F(1,n)+sum(d[j]*V[j][k]*d[k] for j in range(p) for k in range(p)); T=reach(lost)
                for nm,u in (("at",e),("next",1+e)): h=T*root(s2*u); judge(i,f"reg.{nm}.low",real(at)-h); judge(i,f"reg.{nm}.high",real(at)+h)
                T=T if way=="two_sided" else reach(2*lost); a=real((yy-rss)/p/s2); judge(i,"reg.all.p",m.betainc(m.mpf(df)/2,m.mpf(p)/2,0,df/(df+p*a),regularized=True))
                for j in range(p):
                    b=real(co[j]); se=root(s2*V[j][j]); u=b/se; q2=both(u); judge(i,f"reg.x{j}.p",q2 if way=="two_sided" else q2/2 if (u<0)==(way=="less") else 1-q2/2)
                    if way!="less": judge(i,f"reg.x{j}.low",b-T*se)
                    if way!="greater": judge(i,f"reg.x{j}.high",b+T*se)
                # Two coefficients tested together.
                if p>1:
                    y0,y1=[int(v) for v in c["b"]] or (0,1); (a,b_),(_,d_)=[[V[x][z] for z in (y0,y1)] for x in (y0,y1)]; det=a*d_-b_*b_; f=(co[y0]**2*d_-2*co[y0]*co[y1]*b_+co[y1]**2*a)/det/2/s2; x=dot(Z[y0],Z[y0])*dot(Z[y1],Z[y1])-dot(Z[y0],Z[y1])**2
                    judge(i,"reg.some.stat",f); judge(i,"reg.some.effect",2*f/(2*f+df)); judge(i,"reg.some.p",m.betainc(m.mpf(df)/2,1,0,df/(df+2*real(f)),regularized=True)); judge(i,"reg.somewider",m.sqrt(root(det*x)))
    if c["kind"]=="two":
        x,y=[F(v) for v in c["a"]],[F(v) for v in c["b"]]; (a,p),(b,q)=mom(x),mom(y); n,k=len(x),len(y); d=a-b; dv=m.mpf(d.numerator)/d.denominator
        judge(i,"welch.value",d); judge(i,"pooled.value",d); judge(i,"pooled.effect",dv/root((p+q)/(n+k-2))*m.gamma(m.mpf(n+k-2)/2)/m.gamma(m.mpf(n+k-3)/2)/m.sqrt(m.mpf(n+k-2)/2)); v1,v2=p/(n-1),q/(k-1); h=(n-1)*(k-1)*(v1+v2)**2/((k-1)*v1**2+(n-1)*v2**2); h=m.mpf(h.numerator)/h.denominator; judge(i,"welch.effect",dv/root((v1+v2)/2)*m.gammaprod([h/2],[(h-1)/2])/m.sqrt(h/2)); judge(i,"welch.stat",dv/root(p/(n-1)/n+q/(k-1)/k)); judge(i,"pooled.stat",dv/root((p+q)/(n+k-2)*(F(1,n)+F(1,k))))
    if c["kind"]=="several":
        g=[[F(v) for v in z] for z in c["groups"]]; k=len(g); N=sum(map(len,g)); ms=[mom(z) for z in g]; gm=sum(map(sum,g))/N; sb=sum(len(z)*(u-gm)**2 for z,(u,_) in zip(g,ms)); sw=sum(s for _,s in ms); f=sb/(k-1)/(sw/(N-k))
        judge(i,"pooled.stat",f); judge(i,"pooled.effect",max(F(0),(sb-(k-1)*sw/(N-k))/(sb+sw+sw/(N-k))))
        if all(s for _,s in ms):
            w=[len(z)*(len(z)-1)/s for z,(_,s) in zip(g,ms)]; W=sum(w); mm=sum(a*u for a,(u,_) in zip(w,ms))/W; L=sum((1-a/W)**2/(len(z)-1) for a,z in zip(w,g)); judge(i,"welch.stat",sum(a*(u-mm)**2 for a,(u,_) in zip(w,ms))/(k-1)/(1+F(2*(k-2),k*k-1)*L))
        F1=m.mpf(f.numerator)/f.denominator; d1,d2=k-1,N-k; judge(i,"pooled.p",m.betainc(m.mpf(d2)/2,m.mpf(d1)/2,0,d2/(d2+d1*F1),regularized=True))
    if c["kind"]=="times" and len(c["groups"])>2:
        g=[[F(v) for v in z] for z in c["groups"]]; k,n=len(g),len(g[0]); cm=[sum(z)/n for z in g]; rm_=[sum(z[s] for z in g)/k for s in range(n)]; gm=sum(cm)/k; sb=n*sum((u-gm)**2 for u in cm); E=[[g[j][s]-cm[j]-rm_[s]+gm for s in range(n)] for j in range(k)]; sw=sum(v*v for z in E for v in z); S=[[sum(p*q for p,q in zip(a,b)) for b in E] for a in E]; ep=sum(S[j][j] for j in range(k))**2/((k-1)*sum(v*v for z in S for v in z)); f=sb/sw*(n-1); judge(i,"rm.stat",f); judge(i,"rm.df",(k-1)*ep); judge(i,"rm.df2",(k-1)*(n-1)*ep)
        F1,d1,d2=[m.mpf(v.numerator)/v.denominator for v in (f,(k-1)*ep,(k-1)*(n-1)*ep)]; judge(i,"rm.p",m.betainc(d2/2,d1/2,0,d2/(d2+d1*F1),regularized=True))
for c,v in zip(moved,moves):
    for k,x in v.items(): judge(c["id"],k,x)
libs=["bstats","scipy","statsmodels","pingouin","R","afex/car"]
for c,(split,v),name in [(c,v,"log.") for c,v in zip(several,found)]+[(c,v,"cnt.") for c,v in zip(events,rates)]+[(c,v,"cox.") for c,v in zip(hazards,orders)]+[(c,v,"tri.") for c,v in zip(drawn,parted)]+[(c,v,"ord." if c["name"]=="ordered" else "cat.") for c,v in zip(sorted_out,sorts)]:
    i=c["id"]
    # Refused because rounding hides the answer, which is no claim about a split.
    if i in flat: assert not split,f"{i}: bstats says too_flat, and it is split"; continue
    assert split==(not B[i]),f"{i}: bstats {'has an answer' if B[i] else 'has none'}, and linear programming disagrees"
    for k,x in v.items():
        if name=="cnt." and k.endswith((".low",".high")) and k[0] in "xs":
            # An end that bstats sees elsewhere is worked out a third way, which decides.
            # One that bstats refuses is for compare.py to report.
            if name+k not in B[i]: continue
            mine=B[i][name+k]; upper=k.endswith("high"); far=lambda u:u is None or not math.isfinite(u)
            if far(mine)!=far(x) or not far(x) and abs(mine-x)>1e-9*max(mine,x):
                w=c["b"] if k[0]=="s" else [float(j==int(k[1:k.index(".")])) for j in range(len(c["groups"]))]
                if is_end(c["groups"],c["counts"][0],c["a"],c["name"]!="poisson",w,(1-m.mpf(c["level"]))/(2 if c["tail"]=="two_sided" else 1),upper,None if far(mine) else mine): x=mine
        judge(i,name+k,x if x is not None else math.inf)
for c,v in [*zip(others,assumptions),*zip(watched,curves),*zip(layers,inside),*zip(shapes,smoothed)]:
    for k,x in v.items(): judge(c["id"],k,x)
for c,v in zip(costs,sizes):
    for k,x in v.items(): judge(c["id"],"amt."+k,x)
for c,v in zip(believed,posteriors): out[c["id"]].update({"exact|belief."+k:x for k,x in v.items()})
for c,v in zip(same_ones,bases):
    for k,x in v.items(): judge(c["id"],k,x)
for c,ok in zip(set_apart,set_apart_why): assert ok,f"{c['id']}: bstats says separated, and it isn't"
for c,v in zip(grouped,leveled):
    if v.pop("steep"): out[c["id"]]["steep|"]=1
    for k,x in v.items(): judge(c["id"],"lme."+k,x)
for c,ok in [*zip(no_model,no_model_why),*zip(unsure,unsure_why)]: assert ok,f"{c['id']}: bstats says {errors[c['id']]}, and there is an answer"
for c,v in zip(blended,mixtures):
    for k,x in v.items(): judge(c["id"],"mix."+k,x)
json.dump(out,open("exact.json","w"))
