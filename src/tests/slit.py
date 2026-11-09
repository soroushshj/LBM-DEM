import sys, numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
import LBM_DEM_HCZ_v28_gpu as m
xp=np
be=m.get_backend(np,use_kernels=False,verbose=False)
def run(geom, delta, F=1e-6, tau=1.0, steps=6000):
    nx,ny=geom.shape; g=np.zeros((nx,ny,9)); z=np.zeros((nx,ny)); buf=np.empty_like(g)
    ds=m.deposit_solid_fraction(np,geom,delta); fg=(ds<0.5).astype(np.int32)
    # initialise at rest equilibrium
    for t in range(steps):
        gp,u,v,p,sh=be.collide(g,delta,fg,z,z,F,tau,1.0,0.0)
        g=be.stream_ibb(gp,ds,buf); buf=np.empty_like(g)
    u=np.where(fg==1,u,0.0)
    return u.sum()
H=int(sys.argv[1]); tau=float(sys.argv[2]); nx=6
geom=np.ones((nx,H+2),dtype=np.int32); geom[:,0]=0; geom[:,-1]=0
steps=int(30*H*H/((tau-0.5)/3))
Q0=run(geom,np.zeros(geom.shape),tau=tau,steps=steps)
print(f"H={H} tau={tau} Q0/analytic={Q0/(1e-6*H**3/(12*(tau-0.5)/3)*nx):.4f}")
for d in [0.05,0.2,0.4,0.7,1.2]:
    delta=np.zeros(geom.shape,dtype=float)
    full=int(d); frac=d-full
    for r in range(full): delta[:,1+r]=1.0; delta[:,-2-r]=1.0
    if frac>0: delta[:,1+full]=frac; delta[:,-2-full]=frac
    gg=geom.copy(); 
    for r in range(full): gg[:,1+r]=0; gg[:,-2-r]=0   # fully filled rows are rock (as the real run does)
    Q=run(gg,delta,tau=tau,steps=steps)
    exact=((H-2*d)/H)**3
    PPR=2*d/H; FDI=1-Q/Q0
    print(f" d={d:4.2f}  Q/Q0={Q/Q0:.4f} exact={exact:.4f}  FDI/PPR={FDI/PPR:.3f} exact={(1-exact)/PPR:.3f}  err_Q={100*(Q/Q0/exact-1):+.2f}%",flush=True)
