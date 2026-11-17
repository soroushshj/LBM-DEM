import sys, json, os, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, make_grains_v29c as C, make_matrix_v29d as Mx, make_packed_v29 as P
tag=sys.argv[1]; n=int(sys.argv[2]); r0,r1=float(sys.argv[3]),float(sys.argv[4]); asp=(float(sys.argv[5]),float(sys.argv[6])); seed=int(sys.argv[7])
phi=float(sys.argv[8]); mr=(float(sys.argv[9]),float(sys.argv[10])); ntry=int(sys.argv[11])
C.GAP=float(os.environ.get("GAP","4.5")); t0=time.time()
st,_=P.pack(n,r0,r1,asp,C.GAP,seed); st,s0=C.grow(st,np.zeros((n,n),bool),0.6,step=1.002)
lab=P.raster(P.grains_of(st)); fw=P.keep_connected(lab==0); print(tag,"framework",round(float(fw.mean()),4),"core_ok",Mx.core_ok(fw),flush=True)
np.save(f"{os.environ.get("OUT",".")}/full_{tag}{os.environ.get("SUF","")}_fw.npy",fw.astype(np.uint8))
_,inf,order=P.close_throats(lab,0.0,seed+1,allow_nodes=True,gclose=99.0,check_metric=False)
seen=set(); order=[p for p in order if not (p in seen or seen.add(p))]
best=None
for k in range(len(order),-1,-max(1,len(order)//6)):
    st_k,s_k,closed,pore,rc=C.realize(st,order,k)
    ok=Mx.core_ok(pore); print(tag,"contacts",k,"phi",round(float(pore.mean()),4),"core_ok",ok,flush=True)
    if ok: best=(k,pore); break
if best is None: raise SystemExit("no contact state with core_ok")
k,pore=best; np.save(f"{os.environ.get("OUT",".")}/full_{tag}{os.environ.get("SUF","")}_ct.npy",pore.astype(np.uint8))
if pore.mean()>phi:
    pore,nm,tries=Mx.add_matrix(pore,phi,mr[0],mr[1],seed+5,max_try=ntry,log=True)
else: nm,tries=0,0
g=pore.astype(np.uint8)
info={"tag":tag,"framework_grains":n,"r":[r0,r1],"aspect":list(asp),"seed":seed,"framework_porosity":round(float(fw.mean()),4),"contacts":int(k),
      "matrix_grains":nm,"matrix_r":list(mr),"porosity":round(float(g.mean()),4),"narrowest":round(P.narrowest(g),2),"core_ok":Mx.core_ok(pore),
      "isolated":int(pore.sum()-P.keep_connected(pore).sum()),"minutes":round((time.time()-t0)/60,1)}
print(json.dumps(info),flush=True); np.save(f"{os.environ.get("OUT",".")}/full_{tag}{os.environ.get("SUF","")}.npy",g); json.dump(info,open(f"{os.environ.get("OUT",".")}/full_{tag}{os.environ.get("SUF","")}.json","w"))
