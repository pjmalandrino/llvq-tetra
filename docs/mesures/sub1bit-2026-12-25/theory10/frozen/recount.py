# Independent recount from the raw arrays, written AFTER the readout. "post hoc" rows are not sealed lines.
import numpy as np
z={k:np.load(k+".npz") for k in("s1","s2","s3")}; ids=[str(i) for i in z["s1"]["ids"]]; k7=np.array([not i.startswith("q07") for i in ids]); al=np.ones(12,bool)
def P(k):
    o=z[k]["O"].mean(axis=(1,3))*1e3; return dict(GN=o[...,0],NL=o[...,1],orig=o[...,3],tr=o[...,2]-o[...,3],di=o[...,1]-o[...,2],ot=o[...,2])
R,M=P("s1"),P("s2"); g=np.random.default_rng(11); ix=g.integers(0,16,(4000,16)); ix8=g.integers(0,8,(4000,8))
rms=lambda x:np.sqrt((x**2).mean(0)); r1=lambda p,x:1-((p-x)**2).sum(0)/(x**2).sum(0)
def b(f,*a,ix=ix):
    out=[]
    for s in(al,k7):
        v=f(*[x.mean(1)[s] for x in a]); d=f(*[x[:,ix].mean(-1)[s] for x in a]); out.append("%+.3f [%+.3f, %+.3f]"%(v,*np.percentile(d,[2.5,97.5])))
    return " | no q07 ".join(out)
print("shapes",{k:v["O"].shape for k,v in z.items()})
print("RECOUNT b1",b(lambda a,c:(abs(a)>abs(c)).sum(0),R["tr"]+R["di"],R["orig"]))
print("RECOUNT m7 R1",b(r1,M["di"],R["di"])); print("RECOUNT m7 sign",b(lambda a,c:(np.sign(a)==np.sign(c)).sum(0),M["di"],R["di"]))
print("RECOUNT x1",b(r1,R["di"],R["NL"]))
for n,D in(("real",R),("map",M)):
    print("POST HOC",n,"rms of orig+transport",b(rms,D["ot"]),"; rms direct",b(rms,D["di"]))
    print("POST HOC",n,"panels |direct| > |orig+transport|",b(lambda a,c:(abs(a)>abs(c)).sum(0),D["di"],D["ot"]))
    for i,p in enumerate(ids): print("   ",p,"orig+transport %+.2f (SE %.2f) direct %+.2f share of direct %.2f"%(D["ot"].mean(1)[i],D["ot"][i][ix].mean(-1).std(),D["di"].mean(1)[i],abs(D["di"].mean(1)[i])/(abs(D["di"].mean(1)[i])+abs(D["ot"].mean(1)[i]))))
print("POST HOC map orig+transport against real, R1",b(r1,M["ot"],R["ot"]))
print("POST HOC map direct against real NL, R1",b(r1,M["di"],R["NL"])); print("beside: map NL against real NL, R1",b(r1,M["NL"],R["NL"]))
print("POST HOC panels whose real direct is over 2 window SE from 0:",[p for i,p in enumerate(ids) if abs(R["di"].mean(1)[i])>2*R["di"][i][ix].mean(-1).std()])
x=z["s3"]["O"].mean(axis=(1,3))*1e3; A,A0,OA,O=(x[...,j] for j in range(4)); out=(A+A0-OA-O)/2; cur=(A-A0+OA-O)/2
print("RECOUNT cross identity gap",abs(out+cur-(A-O)).max()); print("RECOUNT m8",b(lambda a,c:rms(a)/rms(c),cur,A-O,ix=ix8)); print("POST HOC rms curvature minus rms output",b(lambda a,c:rms(a)-rms(c),cur,out,ix=ix8))
print("POST HOC panels |curvature| > |output|",b(lambda a,c:(abs(a)>abs(c)).sum(0),cur,out,ix=ix8))
print("POST HOC R1 against real NL, <q_0-p,Z_A> minus <q_A-p,Z_0>",b(lambda a,c,n:r1(a,n)-r1(c,n),OA,A0,R["NL"][:,:8],ix=ix8))
