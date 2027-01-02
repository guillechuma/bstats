"""Every case: real data, NIST's certified data sets, and random data with ties, tiny groups and large values."""
import json, random, math, re, pathlib, sys
# Far apart, so that no two seeds share cases. 0 gives the ones that every run compares.
SEED = 1_000_000 * int(sys.argv[1])
from fractions import Fraction
r=random.Random(20261224+SEED); C=json.load(open("real.json")); T=["two_sided","less","greater"]; L=[.95,.9,.99,.8]
def add(id,kind,**k): C.append(dict(id=id,kind=kind,**k))
def draw(n,shape,at=0,s=1):
    g={"normal":lambda:r.gauss(0,1),"skewed":lambda:r.expovariate(1),"heavy":lambda:r.gauss(0,1)/max(.05,abs(r.gauss(0,1))),"whole":lambda:float(r.randint(0,6)),"far":lambda:1e5+r.gauss(0,1)}[shape]
    return [at+s*g() for _ in range(n)]
SH=["normal","skewed","heavy","whole","far"]
for i in range(120):
    sh=SH[i%5]; n,m=r.choice([3,5,8,12,30,49,50,80,200]),r.choice([3,6,9,20,45,51,120]); s=2.0 if sh=="whole" else r.choice([.5,1,3])
    add(f"rand two {i} {sh}","two",a=draw(n,sh),b=draw(m,sh,at=r.choice([0,1,2]),s=1 if sh=="far" else s),tail=T[i%3],level=L[i%4])
    a=draw(max(n,5),sh); b=[x*r.choice([.5,1])+r.gauss(.3,1) if sh!="whole" else x+r.randint(-2,3) for x in a]
    add(f"rand pairs {i} {sh}","pairs",a=a,b=b,tail=T[i%3],level=L[i%4],q=[a[0]+.5])
    add(f"rand describe {i} {sh}","describe",a=a,q=[r.random() for _ in range(4)])
    add(f"rand one {i} {sh}","one",a=a,against=r.choice([0,.5,1.0])+(1e5 if sh=="far" else 0),tail=T[i%3],level=L[i%4])
    k=r.randint(2,7); add(f"rand several {i} {sh}","several",groups=[draw(r.choice([3,5,9,20,60]),sh,at=r.choice([0,0,1])) for _ in range(k)])
    before=r.getstate(); q=random.Random(7000+i+SEED); r.seed(9000+i+SEED); x,y=q.randint(2,4),q.randint(2,5); w=[q.choice([-2,-1,0,1,1.5]) for _ in range(x*y-1)]; w=[1,-1]+[0]*(x*y-2) if not any(w) else w+[-sum(w)]
    even=q.random()<.3; add(f"rand crossed {i} {sh}","crossed",groups=[draw(9 if even else q.choice([4,6,9,20,60]),sh,at=q.choice([0,0,1])) for _ in range(x*y)],b=w,q=[x,y],tail=T[i%3],level=L[i%4]); r.setstate(before)
    n=r.choice([4,8,15,40]); k=r.randint(3,7); own=[r.gauss(0,2) for _ in range(n)]
    add(f"rand times {i} {sh}","times",groups=[[o+x if sh!="whole" else x for o,x in zip(own,draw(n,sh,at=j*r.choice([0,.3])if sh!="whole" else 0))] for j in range(k)])
    n=r.choice([5,20,100,1000]); add(f"rand prop {i}","prop",counts=[[r.randint(0,n) if i%6 else 0,n]],against=r.choice([.1,.5,.37,.8]),tail=T[i%3],level=L[i%4])
    n,m=r.choice([10,40,300]),r.choice([12,50,500]); add(f"rand props {i}","props",counts=[[r.randint(1,n-1),n],[r.randint(0,m),m]],tail=T[i%3],level=L[i%4])
    R,K=r.randint(2,5),r.randint(2,5); hi=r.choice([8,40,3000]); add(f"rand table {i}","table",counts=[[r.randint(1,hi) for _ in range(K)] for _ in range(R)])
    hi=r.choice([6,30,400]); add(f"rand fisher {i}","fisher",counts=[[r.randint(0 if i%4==0 else 1,hi),r.randint(1,hi)],[r.randint(1,hi),r.randint(1,hi)]],tail=T[i%3],level=L[i%4])
    add(f"rand adjust {i}","adjust",a=[r.random()**r.choice([1,4,9]) for _ in range(r.choice([1,2,7,50]))]+([.03,.03] if i%3==0 else []))
    t=T[i%3]; sg=-1 if t=="less" else 1; lv=L[i%4]
    add(f"power means {i}","power",name="means",q=[sg*r.choice([.1,.2,.5,.8,1.5]),r.choice([3,10,30,200]),r.choice([4,10,50,200])],tail=t,level=lv)
    add(f"power mean {i}","power",name="mean",q=[sg*r.choice([.1,.2,.5,.8,1.5]),r.choice([3,10,30,200])],tail=t,level=lv)
    add(f"power groups {i}","power",name="groups",q=[r.choice([1,2,5]),r.choice([3,8,25,100])]+[r.choice([0,.5,1,2]) for _ in range(r.randint(2,6))]+[1.7],level=lv)
    p=r.choice([.1,.3,.5]); d=r.choice([.05,.15,.3]); n=r.choice([20,100,600]); add(f"power props {i}","power",name="props",q=([p,p+d] if sg<0 else [p+d,p])+[n,n],tail=t,level=lv)
    add(f"power corr {i}","power",name="corr",q=[sg*r.choice([.1,.3,.6]),r.choice([10,30,85,500])],tail=t,level=lv)
D={"normal":[(0,1),(3,.5)],"t":[(1,),(2.5,),(9,),(300,)],"chi2":[(1,),(4,),(55.5,),(1000,)],"f":[(1,5),(3,20),(12,7.5),(200,300)],"beta":[(.5,.5),(2,7),(80,30)],"gamma":[(.3,1),(5,2),(400,.1)],"nct":[(5,1),(30,3),(100,-2)],"ncf":[(2,20,5),(5,60,20)],
   "binom":[(10,.3),(500,.02),(1000,.5)],"poisson":[(.5,),(12,),(900,)],"hyper":[(10,7,8),(300,500,60)],
   "unif":[(0,1),(-3,5.5)],"exp":[(1,),(250,)],"weibull":[(.5,1),(1.7,30),(12,5),(300,2)],"lnorm":[(0,1),(3,.25),(-2,2)],"geom":[(.5,),(.03,)],"nbinom":[(.3,.1),(12.5,.2),(400,.75)]}
for name,ps in D.items():
    for q in ps:
        for p in (1e-10,1e-4,.03,.3,.5,.8,.999): add(f"dist {name} {q} {p}","dist",name=name,q=list(q),a=[p])
for i in range(100):
    # Predictors that overlap, a category as columns of 0 and 1, whole numbers, and values far from 0.
    sh=SH[i%5]; k=r.choice([1,2,3,5]); n=r.choice([k+2,k+3,12,30,90,200]) if i%7 else k+2; n=max(n,k+2); X=[draw(n,sh) for _ in range(k)]
    if k>2 and sh!="whole": X[1]=[a+r.choice([.02,.5])*r.gauss(0,1) for a in X[0]]
    some=[0,1] if k>1 else []
    if n>=30:
        g=[r.randint(0,2) for _ in range(n)]; X+=[[float(x==1) for x in g],[float(x==2) for x in g]]; some=[len(X)-2,len(X)-1]
    y=[1+r.gauss(0,1)+sum(x*(-1)**j*.4 for j,x in enumerate(row)) for row in zip(*X)]
    if len({tuple(x) for x in X})<len(X) or any(len(set(x))<2 for x in X): continue
    add(f"rand regress {i} {sh}","regress",groups=X,a=y,b=some,tail=T[i%3],level=L[i%4],q=[x[0]+.5 for x in X])
q=random.Random(78+SEED); state=r.getstate(); r.seed(79+SEED)
for i in range(110):
    sh=SH[i%5]; k=q.choice([1,2,3,5]); n=q.choice([8,12,30,60,200,800]) if k<3 else q.choice([20,40,90,200,800]); X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+q.choice([.1,.5])*q.gauss(0,1) for a in X[0]]; X[2]=[float(q.random()<.3) for _ in range(n)]
    mid=[sum(x)/n for x in X]; y=[float(q.random()<1/(1+math.exp(min(30,.5-sum((v-u)*(-1)**j*.7 for j,(v,u) in enumerate(zip(row,mid))))))) for row in zip(*X)]
    if any(len(set(x))<2 for x in X+[y]): continue
    add(f"rand logit {i} {sh}","logit",groups=X,a=y,b=[0,1] if k>1 else [],tail=T[i%3],level=L[i%4],q=[u+.5 for u in mid])
r.setstate(state)
q=random.Random(82+SEED); state=r.getstate(); r.seed(83+SEED)
def poisson(mean):
    if mean>500: return max(0,round(q.gauss(mean,mean**.5)))
    n,left=0,math.exp(-mean); at=q.random()
    while at>left: n+=1; at*=q.random()
    return n
for i in range(140):
    sh=SH[i%5]; k=q.choice([1,2,3,5]); n=q.choice([6,9,12,30,60,200,800]) if k<3 else q.choice([12,20,40,90,200,800]); X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+q.choice([.1,.5])*q.gauss(0,1) for a in X[0]]; X[2]=[float(q.random()<.3) for _ in range(n)]
    mid=[sum(x)/n for x in X]; rate=q.choice([.3,2,10,300]); clumps=q.choice([0,0,1,4]); per=[round(q.uniform(.5,20),2) for _ in range(n)] if i%2 else []
    y=[poisson(rate*(per[j] if per else 1)*(q.gammavariate(1/clumps,clumps) if clumps else 1)*math.exp(max(-4,min(4,sum((v-u)*(-1)**m*.4 for m,(v,u) in enumerate(zip(row,mid))))))) for j,row in enumerate(zip(*X))]
    if any(len(set(x))<2 for x in X) or not sum(y): continue
    add(f"rand counts {i} {sh}","counts",name="poisson" if i%3==0 else "measured",groups=X,counts=[y],a=per,b=[1.0]+[q.choice([-1,0,.5,3]) for _ in X[1:]],tail=T[(i//2)%3],level=L[i%4],q=[u+.5 for u in mid])
    if i%2: add(f"rand clumped counts {i} {sh}","counts",name="clumped",groups=X,counts=[y],a=per if i%4==1 else [],b=[1.0]+[1.5-j for j in range(1,k)],tail=T[(i//2)%3],level=L[i%4],q=[u+.5 for u in mid])
r.setstate(state)
state=r.getstate(); w=random.Random(20261230+SEED)
for i in range(100):
    sh=SH[i%5]; k=w.choice([1,2,3,5]); n=w.choice([5,9,12,30,60,200,800]) if k<3 else w.choice([12,20,40,90,200,800]); X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+w.choice([.1,.5])*w.gauss(0,1) for a in X[0]]; X[2]=[float(w.random()<.3) for _ in range(n)]
    mid=[sum(x)/n for x in X]; size=w.choice([1e-9,.3,40,1e7]); cv=w.choice([.001,.1,.5,1,2.5])
    y=[size*math.exp(max(-4,min(4,sum((v-u)*(-1)**m*.4*min(1,cv) for m,(v,u) in enumerate(zip(row,mid))))))*(w.gammavariate(1/cv**2,cv**2) if i%2 else math.exp(w.gauss(0,cv))) for row in zip(*X)]
    if any(len(set(x))<2 for x in X) or min(y)<=0: continue
    add(f"rand amounts {i} {sh}","amounts",a=y,groups=X,b=[1.0]+[w.choice([-1,0,.5,3]) for _ in X[1:]],tail=T[(i//2)%3],level=L[i%4],q=[u+.5 for u in mid])
r.setstate(state)
state=r.getstate(); w=random.Random(20261231+SEED)
for i in range(120):
    sh=SH[i%5]; k=w.choice([1,2,3,5]); n=w.choice([6,9,12,30,60,200,800]) if k<3 else w.choice([12,20,40,90,200,800]); X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+w.choice([.1,.5])*w.gauss(0,1) for a in X[0]]; X[2]=[float(w.random()<.3) for _ in range(n)]
    mid=[sum(x)/n for x in X]; most=w.choice([1,8,60,5000]); at=w.choice([-5,-1,0,2]); rho=w.choice([0,0,.05,.3]); N=[w.randint(1,most) for _ in range(n)]
    P=[1/(1+math.exp(-at-max(-4,min(4,sum((v-u)*(-1)**m*.4 for m,(v,u) in enumerate(zip(row,mid))))))) for row in zip(*X)]
    if rho: P=[w.betavariate(p*(1/rho-1),(1-p)*(1/rho-1)) for p in P]
    H=[sum(w.random()<p for _ in range(m)) for p,m in zip(P,N)]
    if any(len(set(x))<2 for x in X) or sum(H) in (0,sum(N)): continue
    add(f"rand trials {i} {sh}","trials",name="binomial" if i%3==0 else "measured",groups=X,counts=[H,N],b=[1.0]+[w.choice([-1,0,.5,3]) for _ in X[1:]],tail=T[(i//2)%3],level=L[i%4],q=[u+.5 for u in mid])
r.setstate(state)
q=random.Random(84+SEED)
for i in range(60):
    n=q.choice([4,9,20,60,300]); size=q.choice([.01,1,500]); v=q.choice([.4,1,2.5,20])
    xs=[[lambda:q.gammavariate(v,size),lambda:q.lognormvariate(0,min(v,2))*size,lambda:q.weibullvariate(size,v),lambda:size*(5+q.gauss(0,1)),lambda:float(1+int(q.expovariate(.2)))][i%5]() for _ in range(n)]
    if min(xs)>0 and len(set(xs))>1: add(f"rand fitted {i}","fitted",a=xs)
    m,clumps=q.choice([.4,3,40]),q.choice([.3,1,3]); ks=[poisson(m*q.gammavariate(1/clumps,clumps)) for _ in range(n)]
    if sum(ks): add(f"rand tally {i}","tally",counts=[ks])
q=random.Random(80+SEED); state=r.getstate(); r.seed(81+SEED)
for i in range(130):
    n=3+i%10 if i%2 else q.choice([20,50,120,600,2000,5000]); a=draw(n,SH[i//2%5])
    if len(set(a))>1: add(f"rand shape {i} {SH[i//2%5]}","shape",a=a)
    n=q.choice([1,6,20,80,1000,200000]); x=min(q.choice([0,1,5,n//3,n]),n); y=min(q.choice([0,2,9,n//4,n]),n-x); add(f"rand change {i}","change",counts=[[x,y,n]],tail=T[i%3],level=L[i%4])
r.setstate(state)
q=random.Random(86+SEED); state=r.getstate(); r.seed(87+SEED)
def waits(n,mean,open_,whole):
    # Until the event or until last seen, whichever is first.
    xs=[]
    for _ in range(n): t,c=q.weibullvariate(mean,q.choice([.7,1,2])),q.uniform(0,mean*open_) if open_ else 9e9; xs.append((min(t,c),float(t<=c)))
    return [float(math.ceil(t)) if whole else t for t,_ in xs],[int(e) for _,e in xs]
for i in range(110):
    whole=i%2; g=[waits(q.choice([1,2,5,12,30,90]) if j else q.choice([4,9,25,120]),q.choice([6,15,40]),q.choice([0,1,3,8]),whole) for j in range(q.choice([2,2,3,5]))]
    add(f"rand waits {i}","waits",groups=[a for a,_ in g],counts=[b for _,b in g],q=[0,q.random(),q.random(),1,.5,q.choice([.1,.25,.8])],tail=T[i%3],level=L[i%4])
for i in range(90):
    sh=SH[i%5]; k=q.choice([1,2,3,4]); n=q.choice([7,10,15,30,60]) if i%9 else 200; X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+q.choice([.1,.5])*q.gauss(0,1) for a in X[0]]; X[2]=[float(q.random()<.4) for _ in range(n)]
    mid=[sum(x)/n for x in X]; whole=q.random()<.6; open_=q.choice([0,2,5]); a,e=[],[]
    for row in zip(*X):
        (t,),(d,)=waits(1,10*math.exp(max(-3,min(3,sum((v-u)*(-1)**m*.5 for m,(v,u) in enumerate(zip(row,mid)))))),open_,whole); a.append(t); e.append(d)
    if any(len(set(x))<2 for x in X) or sum(e)<2: continue
    add(f"rand hazards {i} {sh}","hazards",groups=X,a=a,counts=[e],b=[1.0]+[q.choice([-1,0,.5,3]) for _ in X[1:]],q=[u+.5 for u in mid],against=sorted(t for t,d in zip(a,e) if d)[sum(e)//2],tail=T[i%3],level=L[i%4])
z=random.Random(88+SEED); r.seed(89+SEED)
for i in range(60):
    # Groups inside two to four places, where everything takes longer in one than in the next.
    k,s=z.choice([2,2,3]),z.choice([2,3,4]); whole=i%2; W,E,P=[[[] for _ in range(k)] for _ in range(3)]; q=z
    for _ in range(z.choice([12,30,80,150])):
        g,p=z.randrange(k),z.randrange(s); (t,),(e,)=waits(1,10*3**p*(1+.4*g),z.choice([0,2,5]),whole); W[g].append(t); E[g].append(e); P[g].append(p)
    if all(W): add(f"rand strata {i}","strata",groups=W,counts=E+P)
# Groups that were never waiting next to another one, and two pairs that never meet.
few=[[1.0,3.0,5.0,8.0],[2.0,6.0,7.0,9.0],[2.0,4.0,5.0],[1.5,4.0,6.0]]; had=[[1,1,0,1],[1,1,1,0],[1,1,0],[1,1,1]]
add("strata one group alone","strata",groups=few[:3],counts=had[:3]+[[0]*4,[0]*4,[1]*3]); add("strata two pairs","strata",groups=few,counts=had+[[0]*4,[0]*4,[1]*3,[1]*3])
for i in range(60):
    sh=SH[i%5]; k=z.choice([1,2,3]); n=z.choice([15,30,60,150]); X=[draw(n,sh) for _ in range(k)]; P=[z.randrange(3) for _ in range(n)]; mid=[sum(x)/n for x in X]; whole=z.random()<.5; a,e=[],[]
    if k>1: X[1]=[float(z.random()<.4) for _ in range(n)]; mid[1]=.4
    for row,p in zip(zip(*X),P):
        (t,),(d,)=waits(1,10*3**p*math.exp(max(-3,min(3,sum((v-u)*(-1)**m*.5 for m,(v,u) in enumerate(zip(row,mid)))))),z.choice([0,2,5]),whole); a.append(t); e.append(d)
    if any(len(set(x))<2 for x in X) or sum(d for d,p in zip(e,P) if not p)<2: continue
    first=sorted(t for t,d,p in zip(a,e,P) if d and not p)
    add(f"rand hazards within {i} {sh}","hazards",groups=X,a=a,counts=[e,P],b=[1.0]+[z.choice([-1,.5,3]) for _ in X[1:]],q=[u+.5 for u in mid],against=first[len(first)//2],tail=T[i%3],level=L[i%4])
for i in range(60):
    n=z.choice([12,25,60,200]); x=[[z.gauss(0,1),z.uniform(-5,5),z.lognormvariate(3,.6),float(z.randrange(12))][i%4] for _ in range(n)]; mx,sx=sum(x)/n,(sum((v-sum(x)/n)**2 for v in x)/n)**.5
    if len(set(x))>=8: add(f"rand curve {i}","curve",a=[math.sin((v-mx)/sx)*z.choice([.5,2])+z.gauss(0,.7) for v in x],b=x,counts=[[3+i%5]],q=[min(x),mx,max(x)+sx],tail=T[i%3],level=L[i%4])
for i in range(80):
    n,m=z.choice([5,12,30,80]),z.choice([4,12,45]); a,b=draw(n,"normal"),draw(m,"normal",at=z.choice([0,.3])); more=[v+z.gauss(.2,.6) for v in a]
    add(f"rand same {i}","same",groups=[a,b,more],against=z.choice([.2,.5,1,2]),level=[.95,.9,.99,.8][i%4])
for i in range(40):
    n=z.choice([2,5,20,100,500]); x=[[z.gauss(5,2),z.lognormvariate(0,1),float(z.randrange(6)),z.gauss(1e6,.01)][i%4] for _ in range(n)]
    if len(set(x))>1: add(f"rand density {i}","density",a=x,q=[z.choice(x),sum(x)/n,max(x)+.3*(max(x)-min(x)),z.choice([.1,1.5])])
for i in range(24): add(f"power hazards {i}","power",name="hazards",q=[z.choice([.3,.67,.9,1.2,2,4]),z.choice([5,30,66.5,300]),z.choice([.5,.25,.7])],tail=T[i%3],level=L[i%4])
r.setstate(state)
q=random.Random(90+SEED); state=r.getstate(); r.seed(91+SEED)
for i in range(120):
    sh=SH[i%5]; n,m=q.choice([2,3,5,9,30,120,600]),q.choice([2,4,8,25,300]); a=draw(n,sh); b=draw(m,sh,at=q.choice([0,.5,2,8]),s=1 if sh in("far","whole") else q.choice([.3,1,4])) if i%3 else []
    if len(set(a))<2 or b and len(set(b))<2: continue
    add(f"rand beliefs {i} {sh}","beliefs",a=a,b=b,q=[q.choice([0,.1,.35,.7071067811865476,.7071067811865476,1.4,20]),q.choice([.1,.5,2])],against=q.choice([0,0,.5,1])+(1e5 if sh=="far" and not b else 0),level=L[i%4])
    n,m=q.choice([1,7,30,400,20000]),q.choice([2,12,90,1000]); one=[[q.choice([0,1,n//2,n,r.randint(0,n)]),n]]; two=one+[[q.choice([0,m//3,m,r.randint(0,m)]),m]]; own=q.choice([[1,1],[1,1],[.5,.5],[2,8],[.1,3],[40,7.5]])
    add(f"rand parts {i}","parts",counts=two if i%3 else one,q=own+[q.choice([.01,.1])],against=0 if i%3 else q.choice([.1,.5,.93]),level=L[i%4])
r.setstate(state)
q=random.Random(92+SEED); state=r.getstate(); r.seed(93+SEED)
for i in range(60):
    n=q.choice([4,5,9,30,120,600]); a=draw(n,SH[i%5]); k=q.choice([0,.1,.5,2,30]); b=[k*q.choice([1,1,1,-1] if i%7==0 else [1])*(x-a[0])+z for x,z in zip(a,draw(n,SH[(i//5)%4]))]
    if len(set(a))<2 or len(set(b))<2: continue
    add(f"rand relations {i}","relations",a=a,b=b,q=[q.choice([1,1,1/3,.5,2,.05]),q.choice([.05,.3])],level=L[i%4])
    add(f"rand slopes {i}","slopes",a=a,b=b,q=[q.choice([0,.3535533905932738,.3535533905932738,.1,1,10]),q.choice([.1,1])],against=q.choice([0,0,.4]),level=L[i%4])
    t,s=q.choice([.02,1,7.5,365.25,8640]),q.choice([.5,1,90,9000]); own=q.choice([[1,0],[1,0],[.5,0],[2,100],[.3,.01],[40,7.5]]); e=[q.choice([0,1,4,25,300,20000]) for _ in range(1+(i%3>0))]
    add(f"rand rates {i}","rates",a=[t,s][:len(e)],counts=[[x] for x in e],q=own,against=1 if len(e)==2 else q.choice([.5,1,1.3])*(e[0]+.5)/t,level=L[i%4])
r.setstate(state)
for f in sorted(pathlib.Path("nist").glob("*.dat")):
    t=f.read_text().splitlines(); n=f.stem
    if n in("Longley","Filip","Pontius") or n.startswith("Wampler"):
        i=max(i for i,l in enumerate(t) if l.startswith("Data:")); rows=[l.split() for l in t[i+1:] if l.strip()]; k={"Filip":10,"Pontius":2}.get(n,5)
        X=[[float(w[j]) for w in rows] for j in range(1,7)] if n=="Longley" else [[float(Fraction(w[1])**p) for w in rows] for p in range(1,k+1)]
        add("NIST "+n,"regress",a=[float(w[0]) for w in rows],groups=X,q=[x[0] for x in X],b=[0,1])
    elif n=="Norris":
        i=max(i for i,l in enumerate(t) if l.startswith("Data:")); y,x=zip(*[map(float,l.split()) for l in t[i+1:] if l.strip()]); add("NIST Norris","pairs",a=list(x),b=list(y),q=[100.0])
    elif n in("AtmWtAg","SiRstv") or n.startswith("SmLs"):
        i=max(i for i,l in enumerate(t) if l.startswith("Data:")); g={}
        for l in t[i+1:]:
            if l.split(): k,v=l.split()[:2]; g.setdefault(k,[]).append(float(v))
        add("NIST "+n,"several",groups=list(g.values()))
    else:
        i=max(i for i,l in enumerate(t) if set(l.strip())=={"-"}); add("NIST "+n,"describe",a=[float(l) for l in t[i+1:] if l.strip()],q=[.5])
# Values from hidden groups, and some that have none.
w=random.Random(31+SEED)
for i in range(100):
    k=w.randint(1,4); g=[(w.choice([1,1,2,4]),w.uniform(-6,6),w.choice([.3,1,1,2])) for _ in range(k)]; n=w.choice([20,40,80,150,300]); unit=w.choice([1,1,.001,1e4]); at=w.choice([0,0,50])
    x=[(at+w.gauss(*g[w.choices(range(k),[v[0] for v in g])[0]][1:]))*unit for _ in range(n)]
    if i%5==4: x=[round(v/unit*2)/2*unit for v in x]
    add(f"rand mixture {i} {['same','own'][i%2]}","mixture",a=x,name=["same","own"][i%2],q=[w.choice(x)])
# Rows of the same subjects: one kind, two that are inside each other or cross, and slopes that vary.
w=random.Random(32+SEED)
for i in range(90):
    m=w.choice([3,5,8,12,25]); each=w.choice([2,3,4,8]); n=min(m*each,100); g=[j%m for j in range(n)] if i%2 else sorted(w.randrange(m) for _ in range(n)); unit=w.choice([1,1,1e-4,1e5]); k=w.choice([1,2,2,3]); sh=i%6
    own=[w.gauss(0,1) for _ in range(m)]; X=[[round(w.gauss(own[s]*(i%4==0),1),3) for s in g]]+[[float(w.random()<.4) for _ in g],[round(own[s],2) for s in g]][:k-1]
    h=[] if sh in(0,1,4) else [w.randrange(w.choice([2,4,6])) for _ in g] if sh==2 else [s//3 for s in g] if sh==3 else [w.randrange(3) for _ in g]; vary="0" if sh in(4,5) else "01" if sh==1 and i%4==1 and k>1 else ""
    a,b,c=(w.choice([0,.3,1,5]) for _ in range(3)); u,v,z=([w.gauss(0,1) for _ in range(m+6)] for _ in range(3)); y=[(a*u[s]+b*v[t]+c*z[s]*x+.5*x+w.gauss(0,1))*unit for s,t,x in zip(g,h or [0]*n,X[0])]
    if i%7==6: y=[round(v/unit)*unit for v in y]
    if len(set(g))<3 or len(set(g))==n or h and (len(set(h))<2 or len(set(zip(g,h)))==len(set(h))) or any(len(set(x))<2 for x in X): continue
    add(f"rand mixed {i} {vary or '-'}","mixed",name=vary,a=y,groups=X,counts=[g]+([h] if h else []),b=[1.0]+[w.choice([-1,.5,3]) for _ in X[1:]],tail=T[i%3],level=L[i%4],q=[sum(x)/n+.5 for x in X])
# Yes or no, counts and hits of the same subjects, few enough for the slow calculation in tools/alike.py.
w=random.Random(33+SEED)
def happen(mean):
    k,left=0,math.exp(-mean)/w.random()
    while left<1: left/=w.random(); k+=1
    return k
for i in range(15):
    kind=["yes","counts","trials","poisson","binomial"][i%5]; m=w.choice([6,8,10]) if kind!="yes" else 10; each=4; who=[s for s in range(m) for _ in range(each)] if i%2 else [s for s in range(m) for _ in range(each+[1,-1,0][s%3])]; n=len(who)
    X=[[float(j%each) for j in range(n)] if i%3 else [round(w.gauss(0,1),2) for _ in range(n)]]+([[float(s%2) for s in who]] if i%4<2 else []); base=[w.gauss(0,w.choice([.3,1])) for _ in range(m)]; e=[w.uniform(-.5,.5),w.choice([0,.7])]
    logs=[.3*(kind=="counts")+base[s]+sum(a*x[j] for a,x in zip(e,X))+w.gauss(0,.4*(kind in("counts","trials"))) for j,s in enumerate(who)]; odds=lambda v:1/(1+math.exp(-v)); per=[w.choice([.5,1.,2.5]) for _ in who] if kind in("counts","poisson") and i>7 else []
    of=[w.randint(2,20) for _ in who]; y=[int(w.random()<odds(v)) for v in logs] if kind=="yes" else [happen(math.exp(v)*(per[j] if per else 1)) for j,v in enumerate(logs)] if kind in("counts","poisson") else [sum(w.random()<odds(v) for _ in range(o)) for v,o in zip(logs,of)]
    add(f"rand alike {i} {kind}","alike",name=kind,a=per,groups=X,counts=[who,y]+([of] if kind in("trials","binomial") else []),level=L[i%4])
# One of several categories, with an order and without, on the same rows.
w=random.Random(34+SEED); state=r.getstate(); r.seed(35+SEED)
for i in range(60):
    sh=SH[i%5]; m=w.choice([2,2,3,4]); k=w.choice([1,2,3]); n=w.choice([15,30,60,200,500]) if m<4 else w.choice([60,200]); X=[draw(n,sh) for _ in range(k)]
    if k>2: X[1]=[a+w.choice([.1,.5])*w.gauss(0,1) for a in X[0]]; X[2]=[float(w.random()<.3) for _ in range(n)]
    mid=[sum(x)/n for x in X]; score=[sum((v-u)*(-1)**j*.7 for j,(v,u) in enumerate(zip(row,mid))) for row in zip(*X)]; cut=sorted(w.uniform(-2,2) for _ in range(m))
    if i%2: y=[sum(max(-30,min(30,s))+math.log(1/w.uniform(1e-9,1)-1+1e-12)>c for c in cut) for s in score]
    else: tilt=[w.uniform(-1,1.5) for _ in range(m)]; y=[w.choices(range(m+1),[1]+[math.exp(c/2+t*max(-20,min(20,s))) for c,t in zip(cut,tilt)])[0] for s in score]
    y=[sorted(set(y)).index(v) for v in y]
    if max(y)<2 or any(len(set(x))<2 for x in X): continue
    pair=w.sample(range(max(y)+1),2)
    for name in ("ordered","kinds"): add(f"rand {name} {i} {sh}","picks",name=name,groups=X,counts=[y,pair],b=[1.0]+[w.choice([-1,.5,3]) for _ in X[1:]],tail=T[i%3],level=L[i%4],q=[u+.5*(sum((v-u)**2 for v in x)/n)**.5 for x,u in zip(X,mid)])
r.setstate(state)
q=random.Random(77+SEED)
for i in range(60):
    n=4+i%9; a=[q.gauss(0,1) for _ in range(n)] if i%2 else [float(q.randint(0,5)) for _ in range(n-1)]+[7.]
    y=[x**3+x for x in a] if i%7==0 else [x+q.gauss(0,q.choice([.3,2])) if i%4 else float(round(x+q.gauss(0,1))) for x in a]
    if len(set(y))>1: add(f"few pairs {i}","pairs",a=a,b=y,tail=T[i%3],level=L[i%4],q=[a[0]+.5])
w=random.Random(20270102+SEED)
for i in range(120):
    n,k=w.choice([10,40,300,5000]),w.choice([12,50,500]); add(f"rand apart {i}","apart",counts=[[w.randint(0,n),n],[w.randint(0,k),k]],against=w.choice([-1,1])*w.choice([.001,.03,.1,.25,.6]),tail=T[i%3],level=L[i%4])
    K=w.randint(2,7); parts=[w.choice([.05,.1,.25,.3,1,3,9]) for _ in range(K)]; n=w.choice([8,60,900,40000]); at=[p*w.choice([1,1,1,1.4]) for p in parts]; seen=w.choices(range(K),at,k=n)
    add(f"rand known {i}","known",counts=[[seen.count(j) for j in range(K)]],a=parts)
for c in C:
    for k,v in dict(name="",a=[],b=[],groups=[],counts=[],tail="two_sided",level=.95,against=0.0,q=[]).items(): c.setdefault(k,v)
    for k in ("a","b","q"): c[k]=[float(x) for x in c[k]]
    c["groups"]=[[float(x) for x in g] for g in c["groups"]]; c["against"]=float(c["against"])
assert len({c["id"]+c["kind"] for c in C})==len(C)
for c in C: c["id"]=c["kind"]+": "+c["id"]
json.dump(C,open("cases.json","w")); 
