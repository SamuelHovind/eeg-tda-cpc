
import sys, numpy as np
sys.path.insert(0,"/home/claude/rd/repo/src")
from scipy.signal import lfilter
from ripser import ripser
from eegtda.topology import delay as D
FS,T=128,640; NS=12
names=["one_level","count_5_25","longest_log","longest_gap","total","entropy","n_robust"]
QS=(.05,.10,.15,.20,.25)
pos=np.random.default_rng(0).normal(size=(19,3)); pos/=np.linalg.norm(pos,axis=1,keepdims=True)
DIST=np.linalg.norm(pos[:,None]-pos[None],axis=2)
def cloud(seg,tau,dim=7,n=300):
    m=seg.shape[1]-(dim-1)*tau
    x=np.concatenate([seg[:,i*tau:i*tau+m] for i in range(dim)]).T
    s=(x**2).sum(1); d2=np.maximum(s[:,None]+s-2*x@x.T,0)
    if m>n:
        pick,near=[0],d2[0].copy()
        for _ in range(n-1):
            j=int(near.argmax()); pick.append(j); np.minimum(near,d2[j],out=near)
        d2=d2[np.ix_(pick,pick)]
    d=np.sqrt(d2); d=np.maximum(d,d.T); np.fill_diagonal(d,0); return d
def summ(d):
    v=d[np.triu_indices(len(d),1)]; med=np.median(v); cut=np.quantile(v,QS)
    b=ripser(d,maxdim=1,distance_matrix=True)["dgms"][1]
    if not len(b): return np.zeros(7)
    c=[((b[:,0]<=e)&(b[:,1]>e)).sum() for e in cut]
    L=(b[:,1]-b[:,0])/med; r=np.log(b[:,1]/b[:,0]); p=L/L.sum()
    return np.array([c[1],np.mean(c),r.max(),L.max(),L.sum(),-(p*np.log(p+1e-300)).sum(),(r>np.log(1.25)).sum()])
def patient(seed):
    """two halves x NS segments of a simulated patient; stationary traits shared by the halves"""
    g=np.random.default_rng([7,seed]); n=NS*T
    smooth=np.exp(-DIST/g.uniform(.4,1.6)); mix=np.linalg.cholesky(smooth+1e-6*np.eye(19))
    a=g.uniform(.80,.985); f=[g.uniform(1.5,11),g.uniform(3,18)]; w=[g.gamma(1.,.7),g.gamma(.5,.5)]; q=[g.uniform(.95,.997) for _ in f]
    topo=[np.exp(-DIST[g.integers(19)]/.8) for _ in f]; lag=[g.uniform(0,.8,19)*g.integers(0,2) for _ in f]
    bs=g.random()<.2; sup=g.uniform(.2,.45); pd=g.random()<.15; rate=g.uniform(.7,2)
    out=[]
    for h in range(2):
        x=mix@lfilter([1],[1,-a],g.standard_normal((19,n+200)),axis=1)[:,200:]; x/=x.std()
        for k in range(2):
            z=lfilter([1],[1,-2*q[k]*np.cos(2*np.pi*f[k]/FS),q[k]**2],g.standard_normal(n+400)+0j)[400:]
            z2=np.fft.ifft(np.fft.fft(z.real)*np.r_[1,2*np.ones(n//2-1),1,np.zeros(n//2-1)]); z2/=z2.real.std()
            x+=w[k]*topo[k][:,None]*(z2[None]*np.exp(-1j*lag[k][:,None])).real
        if pd:
            t=np.cumsum(g.normal(FS/rate,FS/rate*.08,int(n/FS*rate)+2)).astype(int); t=t[t<n-20]; s=np.zeros(n); s[t]=1
            s=np.convolve(s,np.diff(np.hanning(16)),"same"); x+=4*s/np.abs(s).max()*topo[0][:,None]
        if bs:
            m=np.zeros(n); i=0
            while i<n:
                on=int(g.uniform(1,3)*FS); off=int(on*sup/(1-sup)*g.uniform(.6,1.4)); m[i:i+on]=1; i+=on+off
            x*=np.convolve(m,np.hanning(33)/np.hanning(33).sum(),"same")+.05
        x+=.05*g.standard_normal(x.shape); out.append(x.reshape(19,NS,T).transpose(1,0,2))
    return out,g
def classical(s):
    S=np.abs(np.fft.rfft(s*np.hanning(T),axis=2))**2; fr=np.fft.rfftfreq(T,1/FS); k=(fr>=.5)&(fr<=45); P=S[:,:,k]; fr=fr[k]; P=P/P.sum(2,keepdims=True)
    bands=[(.5,2),(2,4),(4,8),(8,13),(13,30),(30,45)]; o=[]
    for lo,hi in bands:
        b=np.log(P[:,:,(fr>=lo)&(fr<hi)].sum(2)+1e-9); o+=[b.mean(),b.mean(0).std()]
    e=-(P*np.log(P+1e-300)).sum(2); o+=[e.mean(),e.mean(0).std(),np.log(P.max(2)).mean()]
    r=np.sqrt((s**2).mean(2)); o+=[np.log(r).mean(0).std(),(np.log(r).std(0)).mean()]
    y=s.transpose(1,0,2).reshape(19,-1); c=np.corrcoef(y); ev=np.linalg.eigvalsh(c)[::-1]/19; o+=[np.abs(c[np.triu_indices(19,1)]).mean(),*ev[:3],-(ev*np.log(ev+1e-12)).sum()]
    d=np.diff(s,axis=2); mob=d.std(2)/s.std(2); o+=[mob.mean(),(np.diff(d,axis=2).std(2)/d.std(2)/mob).mean()]
    a=np.abs(y).reshape(19,-1,64).mean(2); o+=[np.mean(a<.25*np.median(a,1,keepdims=True)), (a.std(1)/a.mean(1)).mean()]
    sk=((y-y.mean(1,keepdims=True))**4).mean(1)/y.var(1)**2; o+=[np.log(sk).mean()]
    return np.array(o)
def run(seed):
    hs,g=patient(seed); res,cl,sur,bad=[],[],[],[]
    for s in hs:
        z=D.standardise(s); tau=D.embedding_delay(z)
        res.append(np.mean([summ(cloud(w,tau)) for w in z],0)); cl.append(classical(s))
        sur.append(np.mean([summ(cloud(D.surrogate(w,g),tau)) for w in z[::2]],0))
    s=hs[0].copy(); s[:,9]+=1.0*g.standard_normal(s[:,9].shape)*s.std(); z=D.standardise(s)
    bad=np.mean([summ(cloud(w,D.embedding_delay(z))) for w in z],0)
    return np.array(res),np.array(cl),np.array(sur),bad
