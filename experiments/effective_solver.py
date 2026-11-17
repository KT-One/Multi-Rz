#!/usr/bin/env python3
from __future__ import annotations
import argparse, itertools, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def gate_word(n,k):
    r=(n-k)//2; s=(n-k)-r
    rr=list(range(k,k+r)); ss=list(range(k+r,n)); out=[]
    for anc in range(k):
        for j in range(max(r,s)):
            if j<r:
                out.append(('sh',anc,rr[j]))
                if j>0: out.append(('in',rr[j],rr[j-1]))
                if j<r-1: out.append(('in',rr[j],rr[j+1]))
            if j<s:
                out.append(('sh',anc,ss[j]))
                if j>0: out.append(('in',ss[j],ss[j-1]))
                if j<s-1: out.append(('in',ss[j],ss[j+1]))
    return out

def left_swap(p,a,b): return tuple(b if x==a else a if x==b else x for x in p)
def invperm(p):
    q=[0]*len(p)
    for i,j in enumerate(p): q[j]=i
    return tuple(q)
def comp(p,q): return tuple(p[q[i]] for i in range(len(p)))
def ppow(p,r):
    q=tuple(range(len(p)))
    for _ in range(r): q=comp(p,q)
    return q
def porder(p):
    ident=tuple(range(len(p))); z=ident
    for r in range(1,10000):
        z=comp(p,z)
        if z==ident:return r
    raise RuntimeError('period ceiling')

def residue_families(n,k):
    word=gate_word(n,k); p=tuple(range(n)); base={'sh':Counter(),'in':Counter()}
    for fam,a,b in word:
        qi=invperm(p); e=tuple(sorted((qi[a],qi[b]))); base[fam][e]+=1
        p=left_swap(p,a,b)
    q=porder(p); out=[]
    for r in range(q):
        qi=invperm(ppow(p,r)); fams={}
        for fam in ('sh','in'):
            c=Counter()
            for e,m in base[fam].items(): c[tuple(sorted((qi[e[0]],qi[e[1]])))]+=m
            fams[fam]=c
        out.append(fams)
    return out

def build_model(N,K):
    basis=list(itertools.combinations(range(N),K)); idx={s:i for i,s in enumerate(basis)}
    C=len(basis); occ=np.zeros((C,N),dtype=float)
    for i,s in enumerate(basis): occ[i,list(s)]=1.0
    def swap_matrix(a,b):
        M=np.zeros((C,C),dtype=np.complex128)
        for i,s in enumerate(basis):
            ss=tuple(sorted(b if x==a else a if x==b else x for x in s))
            M[idx[ss],i]=1.0
        return M
    edgeM={(a,b):swap_matrix(a,b) for a in range(N) for b in range(a+1,N)}
    residues=residue_families(N,K); Hsh=[]; Hin=[]
    for f in residues:
        A=sum((w*edgeM[e] for e,w in f['sh'].items()), np.zeros((C,C),complex))
        B=sum((w*edgeM[e] for e,w in f['in'].items()), np.zeros((C,C),complex))
        Hsh.append(A); Hin.append(B)
    psi0=np.zeros(C,complex); psi0[idx[tuple(range(K))]]=1
    return basis,occ,np.stack(Hsh),np.stack(Hin),psi0

def resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device=torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is false')
    return device

def device_label(device):
    if device.type == 'cuda':
        return torch.cuda.get_device_name(device)
    return str(device)

def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

def fidelity_from_params(model,rho,T,ctrl,term,device):
    basis,occ_np,Hsh_np,Hin_np,psi0_np=model
    cdtype=torch.complex128
    occ=torch.tensor(occ_np,dtype=torch.float64,device=device)
    Hsh=torch.tensor(Hsh_np,dtype=cdtype,device=device); Hin=torch.tensor(Hin_np,dtype=cdtype,device=device)
    psi=torch.tensor(psi0_np,dtype=cdtype,device=device)
    ctrl=torch.as_tensor(ctrl,dtype=torch.float64,device=device); term=torch.as_tensor(term,dtype=torch.float64,device=device)
    P=ctrl.shape[0]; q=Hsh.shape[0]; C=len(basis); dt=T/P
    with torch.no_grad():
        for p in range(P):
            Kmat=torch.zeros((C,C),dtype=cdtype,device=device)
            for r in range(q):
                theta=torch.cat([torch.zeros(1,device=device),ctrl[p,r]])
                ph=occ@theta
                fac=torch.exp(1j*(ph[None,:]-ph[:,None]))
                Kmat += (Hsh[r]+rho*Hin[r])*fac
            Kmat/=q
            psi=torch.matrix_exp((-1j*dt)*Kmat)@psi
        thetaT=torch.cat([torch.zeros(1,device=device),term]); phT=occ@thetaT
        amp=torch.sum(psi*torch.exp(1j*phT))/math.sqrt(C)
        return float((amp.abs()**2).real.detach().cpu().item())

def optimize_case(N,K,rho,T,P,seeds,epochs,lr,seed_tag,device):
    model=build_model(N,K)
    basis,occ_np,Hsh_np,Hin_np,psi0_np=model
    cdtype=torch.complex128; occ=torch.tensor(occ_np,dtype=torch.float64,device=device)
    Hsh=torch.tensor(Hsh_np,dtype=cdtype,device=device); Hin=torch.tensor(Hin_np,dtype=cdtype,device=device)
    psi0=torch.tensor(psi0_np,dtype=cdtype,device=device); q=Hsh.shape[0]; C=len(basis)
    gen=torch.Generator(device=device); gen.manual_seed(20260910+seed_tag)
    ctrl=(2*math.pi*torch.rand((seeds,P,q,N-1),generator=gen,device=device)-math.pi).requires_grad_()
    term=(2*math.pi*torch.rand((seeds,N-1),generator=gen,device=device)-math.pi).requires_grad_()
    opt=torch.optim.Adam([ctrl,term],lr=lr); dt=T/P
    best=np.full(seeds,-1.0); best_ctrl=[None]*seeds; best_term=[None]*seeds; best_ep=np.zeros(seeds,int)
    sync(device); t0=time.time()
    for ep in range(epochs):
        opt.zero_grad(); psi=psi0.expand(seeds,C).clone()
        for p in range(P):
            Ks=torch.zeros((seeds,C,C),dtype=cdtype,device=device)
            for r in range(q):
                theta=torch.cat([torch.zeros((seeds,1),device=device),ctrl[:,p,r,:]],dim=1)
                ph=occ@theta.T; fac=torch.exp(1j*(ph.T[:,None,:]-ph.T[:,:,None]))
                Ks+=(Hsh[r]+rho*Hin[r])[None,:,:]*fac
            Ks/=q
            U=torch.matrix_exp((-1j*dt)*Ks); psi=torch.einsum('bij,bj->bi',U,psi)
        thetaT=torch.cat([torch.zeros((seeds,1),device=device),term],dim=1); phT=occ@thetaT.T
        amp=(psi*torch.exp(1j*phT.T)).sum(dim=1)/math.sqrt(C); fid=(amp.abs()**2).real
        (-fid.sum()).backward(); opt.step(); fv=fid.detach().cpu().numpy()
        for s in range(seeds):
            if fv[s]>best[s]:
                best[s]=fv[s]; best_ep[s]=ep
                best_ctrl[s]=ctrl[s].detach().cpu().numpy().copy(); best_term[s]=term[s].detach().cpu().numpy().copy()
        if ep in (int(.65*epochs),int(.85*epochs)):
            for g in opt.param_groups:g['lr']*=.35
    sync(device); elapsed=time.time()-t0
    ib=int(np.argmax(best)); bc=best_ctrl[ib]; bt=best_term[ib]
    replay=fidelity_from_params(model,rho,T,bc,bt,device)
    return {'N':N,'K':K,'rho':rho,'T':T,'P':P,'q':q,'seeds':seeds,'epochs':epochs,
            'device':str(device),'device_name':device_label(device),
            'best_fidelity':float(best[ib]),'replay_fidelity':float(replay),
            'all_best':[float(x) for x in best],'best_epoch':int(best_ep[ib]),
            'seconds':elapsed}, {'ctrl':bc.tolist(),'term':bt.tolist()}

def ffast(N,K):
    if N-K==3: return 3/N
    if (N,K)==(7,3): return (5+2*math.sqrt(5))/35
    return (N-K)*(N-K-1)/(N*(N-1))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--N',type=int,required=True); ap.add_argument('--K',type=int,required=True)
    ap.add_argument('--rho',type=float,required=True); ap.add_argument('--T',type=float,required=True)
    ap.add_argument('--P',type=int,default=10); ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--epochs',type=int,default=180); ap.add_argument('--lr',type=float,default=.065)
    ap.add_argument('--seed-tag',type=int,default=0); ap.add_argument('--device',type=str,default='auto')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); device=resolve_device(a.device)
    row,w=optimize_case(a.N,a.K,a.rho,a.T,a.P,a.seeds,a.epochs,a.lr,a.seed_tag,device)
    F0=ffast(a.N,a.K); row['Ffast']=F0; row['gain_over_Ffast']=row['replay_fidelity']-F0
    row['gain_over_Ffast_per_rho']=None if a.rho==0 else (row['replay_fidelity']-F0)/a.rho
    row['zeta1_target']=F0+a.rho; row['zeta1_feasible']=row['replay_fidelity']>=row['zeta1_target']-1e-10
    result={'claim_ids':['V4-Q4-UFS-C001','V4-Q4-UFS-C002','V4-Q4-UFS-C004'],
            'evidence_grade':'N2 constructive pilot with deterministic replay; no optimum certification',
            'row':row,'witness':w}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(row))

if __name__=='__main__': main()
