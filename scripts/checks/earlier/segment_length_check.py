
import sys,os,time
os.environ["OMP_NUM_THREADS"]="1"
sys.path[:0]=["/home/claude/rd/repo/src","/root/claude-science-work/claude-042486f3/.cache"]
import numpy as np
from multiprocessing import Pool
src=open("/root/claude-science-work/claude-042486f3/.cache/vrsim.py").read().split("def run(seed)")[0]
exec(src)
def meas(d):
    b=D.bars(d); med=np.median(d[np.triu_indices(len(d),1)]); x=(b[:,1]-b[:,0])/med; p=x/x.sum()
    return [x.max(),x.sum(),-(p*np.log(p)).sum(),np.log(b[:,1]/b[:,0]).max()]

def dist(seg,t,n,sw):
    m=seg.shape[1]-6*t
    X=np.stack([seg[:,i*t:i*t+m] for i in range(7)])          # (7,C,m)
    if sw:
        X=X-X.mean(0,keepdims=True); X=X/(np.sqrt((X**2).sum((0,1),keepdims=True))+1e-12)
    x=X.reshape(-1,m).T; q=(x**2).sum(1); d2=np.maximum(q[:,None]+q-2*x@x.T,0)
    if m>n:
        pick,near=[0],d2[0].copy()
        for _ in range(n-1):
            j=int(near.argmax()); pick.append(j); np.minimum(near,d2[j],out=near)
        d2=d2[np.ix_(pick,pick)]
    d=np.sqrt(d2); d=np.maximum(d,d.T); np.fill_diagonal(d,0); return d
N=["5 s, 300","10 s, 300","10 s, 600","5 s, 300, norm.","10 s, 300, norm."]
def m2(d,sw):
    v=meas(d)
    if sw: v[0]*=np.median(d[np.triu_indices(len(d),1)])/3**.5   # Perea-Harer: unnormalised bar / sqrt 3
    return v
def one(seed):
    hs,g=patient(seed); out=[]; tr=[]
    for h in hs:
        z=D.standardise(h); t=D.embedding_delay(z); five=z[:8]; ten=five.transpose(1,0,2).reshape(19,4,2*T).transpose(1,0,2)
        out.append([np.mean([m2(dist(q,t,n,sw),sw) for q in w],0) for w,n,sw in ((five,300,0),(ten,300,0),(ten,600,0),(five,300,1),(ten,300,1))])
        P=(np.abs(np.fft.rfft(ten*np.hanning(2*T),axis=2))**2).mean((0,1)); f=np.fft.rfftfreq(2*T,1/FS); P/=P[(f>=.3)&(f<45)].sum()
        S=np.convolve(P,np.ones(5),"same"); tr.append([S[(f>=1.5)&(f<30)].max(), P[(f>=.3)&(f<1.5)].sum(), t])
    return out,tr
if __name__=="__main__":
    with Pool(2) as p: R=p.map(one,range(100,144),chunksize=1)
    np.save("/root/claude-science-work/claude-042486f3/.cache/s2.npy",np.array([r[0] for r in R])); np.save("/root/claude-science-work/claude-042486f3/.cache/s2t.npy",np.array([r[1] for r in R]))
