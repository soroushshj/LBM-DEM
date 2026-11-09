import sys, numpy as np, time
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
import LBM_DEM_HCZ_v28_gpu as m
rock=sys.argv[1]; shape=sys.argv[2]
geom=m.generate_rock_geometry(rock,seed=m.geometry_seed_for(rock,0),grain_shape=shape).astype(np.int32)
nx,ny=geom.shape; be=m.get_backend(np,use_kernels=False,verbose=False)
g=np.zeros((nx,ny,9)); z=np.zeros((nx,ny)); buf=np.empty_like(g)
fluid0=(geom==1)
# number of wall faces (axis neighbours that are rock) of each fluid cell
nwall=sum(np.roll(np.roll((geom==0),-a,0),-b,1).astype(int) for a,b in [(1,0),(-1,0),(0,1),(0,-1)])*fluid0
def converge(delta,maxsteps,tol=1e-6):
    global g,buf
    ds=m.deposit_solid_fraction(np,geom,delta); fg=(ds<0.5).astype(np.int32); uo=np.zeros((nx,ny)); Q=0
    for st in range(maxsteps):
        gp,u,v,p,sh=be.collide(g,delta,fg,z,z,1.5e-4,1.0,1.0,0.0)
        g=be.stream_ibb(gp,ds,buf); buf=np.empty_like(g)
        if st%100==99:
            err=np.abs(u-uo).max(); uo=u.copy()
            if err<tol and st>300: break
    return float(np.where(fg==1,u,0).sum()), st, err
t0=time.time()
Q0,st,err=converge(np.zeros((nx,ny)),30000)
print(f"{rock}/{shape}: K0 flux Q0={Q0:.4f} (steps {st}, err {err:.1e}, {time.time()-t0:.0f}s)",flush=True)
for t in [0.01,0.02,0.05,0.1,0.2]:
    delta=np.minimum(t*nwall,0.99)
    Q,st,err=converge(delta,8000)
    PPR=100*delta.sum()/fluid0.sum(); FDI=100*(1-Q/Q0)
    print(f" film t={t:5.2f} cells: PPR={PPR:6.3f}%  FDI={FDI:6.2f}%  FDI/PPR={FDI/PPR:5.2f}  (steps {st}, err {err:.1e})",flush=True)
print("DONE")
