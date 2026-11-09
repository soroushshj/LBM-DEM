import sys, numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
import LBM_DEM_HCZ_v28_gpu as m
be=m.get_backend(np,use_kernels=False,verbose=False)
def run(mode,thick):
    nx,H=12,10; geom=np.ones((nx,H+2),dtype=np.int32); geom[:,0]=0; geom[:,-1]=0
    geom[5:5+thick,:]=0
    g=np.zeros((nx,H+2,9)); z=np.zeros(geom.shape); d=np.zeros(geom.shape); buf=np.empty_like(g)
    ds=m.deposit_solid_fraction(np,geom,d); fg=(ds<0.5).astype(np.int32)
    for t in range(6000):
        gp,u,v,p,sh=be.collide(g,d,fg if mode=='ibb' else geom,z,z,1e-5,1.0,1.0,0.0)
        g=be.stream_ibb(gp,ds,buf) if mode=='ibb' else be.stream(gp,geom); buf=np.empty_like(g)
    return np.where(geom==1,u,0).sum(), np.abs(u[geom==1]).max()
for th in (1,2):
    for mode in ('old','ibb'): print('plug thickness',th,mode,'Q,umax=',run(mode,th))
