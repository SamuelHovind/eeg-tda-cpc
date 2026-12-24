
import sys,os,time
os.environ["OMP_NUM_THREADS"]="1"
sys.path[:0]=["/home/claude/rd/repo/src","/root/claude-science-work/claude-042486f3/.cache"]
import numpy as np
from multiprocessing import Pool
src=open("/root/claude-science-work/claude-042486f3/.cache/vrsim.py").read().split("def run(seed)")[0]
exec(src)
V={"default":{}, "all points":{"n":9999}, "150 points":{"n":150}, "5 delays":{"dim":5}, "9 delays":{"dim":9},
   "delay up to 0.4 s":{"cap":52,"dim":7}, "same delay for all (12)":{"tau":12}, "delay x 0.7":{"k":.7}, "10 s segments":{"long":1}}
def meas(d):
    b=D.bars(d); med=np.median(d[np.triu_indices(len(d),1)]); x=(b[:,1]-b[:,0])/med; p=x/x.sum()
    return [x.max(),x.sum(),-(p*np.log(p)).sum(),np.log(b[:,1]/b[:,0]).max()]
def one(seed):
    hs,g=patient(seed); out={}; info=[]
    for h,s in enumerate(hs):
        z=D.standardise(s); t0=D.embedding_delay(z); info.append([t0,D.embedding_delay(z,3,200)])
        for name,o in V.items():
            t=o.get("tau",max(3,int(round(t0*o.get("k",1))))) if "cap" not in o else D.embedding_delay(z,3,o["cap"])
            w=z[:4] if "long" not in o else z[:8].transpose(1,0,2).reshape(19,4,2*T).transpose(1,0,2)
            out.setdefault(name,[]).append(np.mean([meas(D.distances(q,t,o.get("dim",7),o.get("n",300))) for q in w],0))
    return out,info
if __name__=="__main__":
    t=time.time()
    with Pool(2) as p: R=p.map(one,range(60),chunksize=2)
    np.save("/root/claude-science-work/claude-042486f3/.cache/sens.npy",np.array([[r[0][k] for k in V] for r in R]))
    np.save("/root/claude-science-work/claude-042486f3/.cache/sens_tau.npy",np.array([r[1] for r in R]))
    print(round(time.time()-t),"s")
