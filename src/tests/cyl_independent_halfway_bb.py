import numpy as np, sys
e=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]]); w=np.array([4/9]+[1/9]*4+[1/36]*4); opp=[0,3,4,1,2,7,8,5,6]
def run(L,R,tau=1.0,F=1e-5,steps=20000):
    x=np.arange(L)+0.5; X,Y=np.meshgrid(x,x,indexing='ij'); sol=((X-L/2)**2+(Y-L/2)**2)<=R*R
    f=np.tile(w[:,None,None],(1,L,L)).astype(float); nu=(tau-0.5)/3
    for t in range(steps):
        rho=f.sum(0); ux=(f*e[:,0,None,None]).sum(0)/rho+F/2/rho; uy=(f*e[:,1,None,None]).sum(0)/rho
        eu=e[:,0,None,None]*ux+e[:,1,None,None]*uy
        feq=w[:,None,None]*rho*(1+3*eu+4.5*eu**2-1.5*(ux**2+uy**2))
        Fi=(1-0.5/tau)*w[:,None,None]*(3*(e[:,0,None,None]-ux)*F+9*eu*e[:,0,None,None]*F)
        fs=f-(f-feq)/tau+Fi
        new=np.empty_like(f)
        for i in range(9):
            new[i]=np.roll(np.roll(fs[i],e[i,0],0),e[i,1],1)
        # halfway BB: fluid node whose upstream (A-e_i) is solid receives fs[opp i] at A
        for i in range(9):
            up=np.roll(np.roll(sol,e[i,0],0),e[i,1],1)   # solid at A - e_i
            new[i]=np.where(up&~sol, fs[opp[i]], new[i])
        f=np.where(sol[None],f*0+1e-30,new)
        f=np.where(sol[None],0.0,f)
    rho=f.sum(0); ux=(f*e[:,0,None,None]).sum(0)/np.where(rho>0,rho,1)+F/2
    ux=np.where(sol,0,ux)
    Us=ux.sum()/(L*L); c=sol.mean()
    k=nu*Us/F; ch=-np.log(c)-1.476+2*c-1.774*c*c
    return c,k,L*L*ch/(4*np.pi)
for L,R in [(20,5),(30,7.5),(60,15)]:
    c,k,Kh=run(L,R); print(L,R,'c',round(c,3),'K',round(k,2),'Hasimoto',round(Kh,2),'ratio',round(k/Kh,3))
