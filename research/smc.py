"""Original sparse posterior integration, contact policy and state transition kernels.

Extracted from the December experiments with device selection and local imports.
The 2048-particle chains, tempering, likelihood and entropy table are unchanged.
"""
import os

import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss

DEVICE = os.getenv('PALPATION_DEVICE', 'cpu')
DRAWS = N = 2048
MODE = 'surface'
STEPS = (6, 12, 18, 24)
SEED = 12916031



def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def sparse_batch(rng, count, root, design):
    z = rng.standard_normal((count,216), dtype=np.float32) @ root.T
    lo, hi = design['log_contrast_bounds']
    contrast = rng.uniform(lo,hi,(count,1)).astype('f4')
    positive = z > design['cutoff']
    return positive * contrast, positive


def shift(z, root, config):
    lo,hi=config['log_contrast_bounds']
    return ((z[...,:216]@root)>config['cutoff'])*(lo+(hi-lo)*torch.special.ndtr(z[...,216:]))


def randn(shape, generator):
    return torch.randn(shape,generator=generator,device=DEVICE)


def uniform(shape, generator):
    return torch.rand(shape,generator=generator,device=DEVICE)


def take(x, idx):
    return x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))


def update(z, root, config, previous, current, generator, is_first):
    n = z.shape[0]
    old = previous.likelihood(shift(z,root,config))
    new = current.likelihood(shift(z,root,config))
    beta = torch.zeros(n,1,device=DEVICE)
    evidence = torch.zeros_like(beta)
    ancestor = torch.arange(N,device=DEVICE)[None].repeat(n,1)
    acc = torch.zeros(n,device=DEVICE)
    moves = torch.zeros_like(acc)
    levels = 0
    while bool((beta<1-1e-6).any()):
        levels += 1
        if levels>80:
            raise RuntimeError('SMC could not complete a contact prefix in 80 temperatures')
        active = beta[:,0]<1-1e-6
        r = new-old
        upper = 1-beta
        low = torch.zeros_like(beta)
        for _ in range(17):
            mid = (upper+low)/2
            prob = torch.softmax(mid*r,dim=1)
            good = prob.square().sum(1,keepdim=True)<=1/(.75*N)
            low,upper = torch.where(good,mid,low),torch.where(good,upper,mid)
        exact = torch.softmax((1-beta)*r,dim=1).square().sum(1,keepdim=True)<=1/(.75*N)
        delta = torch.where(exact,1-beta,low)
        w = delta*r
        evidence += torch.logsumexp(w,dim=1,keepdim=True)-np.log(N)
        cdf = torch.softmax(w,dim=1).cumsum(1)
        u = (torch.arange(N,device=DEVICE) + uniform((n,1),generator))/N
        ids = torch.searchsorted(cdf,u.contiguous()).clamp_max(N-1)
        ids = torch.where(active[:,None],ids,torch.arange(N,device=DEVICE)[None])
        z = take(z,ids)
        old,new,ancestor = old.gather(1,ids),new.gather(1,ids),ancestor.gather(1,ids)
        beta = torch.minimum(beta+delta,torch.ones_like(beta))
        for sweep in range(6):
            scale = (.07,.15,.27)[sweep % 3]
            trial = np.sqrt(1-scale**2)*z + scale*randn(z.shape,generator)
            dz = shift(trial,root,config)
            a = previous.likelihood(dz) if not is_first else old
            b = current.likelihood(dz)
            accepted = (uniform((n,N),generator).log()<(1-beta)*(a-old)+beta*(b-new)) & active[:,None]
            z = torch.where(accepted[...,None],trial,z)
            old,new = torch.where(accepted,a,old),torch.where(accepted,b,new)
            acc += accepted.sum(1)
            moves += active*N
    count = [int(len(torch.unique(row))) for row in ancestor]
    return z,evidence[:,0],count,(acc/moves.clamp_min(1)).cpu().numpy()


def device64(x):
    return torch.as_tensor(x,dtype=torch.float64,device=DEVICE)


class Law:
    """The sealed Gaussian likelihood in sufficient-statistic coordinates."""
    def __init__(self, engine, gram, rhs):
        self.components=[]
        for precision,const,prob in zip(engine.precision,engine.logdet,engine.study.jp):
            L=torch.linalg.cholesky(precision + gram)
            P=torch.cholesky_inverse(L)
            fitted=(P@rhs[...,None])[...,0]
            R=P@precision
            Q=gram-gram@P@gram
            b=(rhs-(gram@fitted[...,None])[...,0])[:,None]
            d=.5*(rhs*fitted).sum(1)-L.diagonal(dim1=-2,dim2=-1).log().sum(1)-.5*const+np.log(prob)
            chol=torch.linalg.cholesky((P+P.transpose(1,2))*.5)
            self.components.append(tuple(x.float() for x in ((Q+Q.transpose(1,2))*.5,b,d,R,fitted,chol.transpose(1,2))))
        self.null=torch.logsumexp(torch.stack([c[2] for c in self.components],dim=1),dim=1)

    def logits(self,s):
        return torch.stack([-.5*((s@Q)*s).sum(-1)+(s*b).sum(-1)+d[:,None] for Q,b,d,*_ in self.components],dim=-1)

    def likelihood(self,s):
        return torch.logsumexp(self.logits(s),dim=-1)


def fields(law, material, component, generator):
    eps=randn(material.shape,generator)
    out=torch.zeros_like(eps)
    for k,(*_,R,mean,L) in enumerate(law.components):
        out+=(material@R.transpose(1,2)+mean[:,None]+eps@L)*(component==k)[...,None]
    return out


def entropy_table():
    """I(B;Z) for Bernoulli B and an equal-variance two-location Gaussian Z."""
    grid=401
    p=np.clip(np.linspace(0,1,grid),1e-9,1-1e-9)[:,None,None]
    rho2=np.clip(np.linspace(0,1,grid),0,1-1e-7)[None,:,None]
    nodes,weights=hermgauss(16)
    snr=rho2/(p*(1-p)*(1-rho2))
    odds=np.log(p/(1-p))
    drift=nodes*np.sqrt(2*snr)
    positive=odds+.5*snr+drift
    negative=-odds+.5*snr+drift
    conditional=(p*np.logaddexp(0,-positive)+(1-p)*np.logaddexp(0,-negative))@weights/np.sqrt(np.pi)
    h=(-p*np.log(p)-(1-p)*np.log1p(-p))[...,0]
    lut=np.maximum(h-conditional,0)
    lut[0]=lut[-1]=0
    return tensor(lut)


def choose(engine, mode, x, masks, used, policy):
    b,n,_=x.shape
    x=x-x.mean(1,keepdim=True)
    var=x.transpose(1,2)@x/(n-1)
    if policy=='target_ig':
        freq=masks.mean(1)
        cross=(masks-freq[:,None]).transpose(1,2)@x/n
    scores=[]
    for action in engine.planning[mode].split(25):
        prediction=action[None]@var[:,None]@action.transpose(1,2)[None]
        chol=torch.linalg.cholesky(prediction+engine.eye)
        if policy=='field_ig':
            scores.append(chol.diagonal(dim1=-1,dim2=-2).log().sum(-1))
            continue
        covariance=action[None]@cross.transpose(1,2)[:,None]
        white=torch.linalg.solve_triangular(chol,covariance,upper=False)
        rho2=(white.square().sum(-2)/(freq*(1-freq)).clamp_min(1e-8)[:,None]).clamp(0,1)
        pi=(freq*400).round().long()[:,None].expand_as(rho2)
        ri=(rho2*400).round().long()
        scores.append(engine.lut[pi,ri].sum(-1))
    value=torch.cat(scores,dim=1).masked_fill(used,-torch.inf)
    return value.argmax(1),value.amax(1)


def sample_sparse(z,law,engine,evidence,generator,count):
    ids=torch.linspace(0,N-1,count,device=DEVICE).round().long() if count!=N else slice(None)
    slab=shift(z[:,ids],engine.root,engine.config)
    p=torch.sigmoid(evidence-law.null+np.log((1-engine.study.hp[0])/engine.study.hp[0]))
    sample=slab*(uniform((*slab.shape[:2],1),generator)<p[:,None,None])
    weights=torch.softmax(law.logits(sample),dim=-1).cumsum(-1)
    j=(uniform((*slab.shape[:2],1),generator)>weights).sum(-1).clamp_max(2)
    return fields(law,sample,j,generator),(sample>0).float()


def library_posterior(engine,law):
    s=engine.shifts[None].expand(len(law.null),-1,-1)
    w=torch.softmax((law.logits(s)+engine.log_hp[None,:,None]).flatten(1),dim=1)
    return w


def sample_library(engine,law,w,generator,count):
    u=(torch.arange(count,device=DEVICE)+uniform((len(w),1),generator))/count
    ix=torch.searchsorted(w.cumsum(1),u.contiguous()).clamp_max(w.shape[1]-1)
    component=ix%3
    h=ix//3
    return fields(law,engine.shifts[h],component,generator),engine.masks[h]


def record(samples,truth):
    y=tensor(truth)
    ordered=samples.sort(dim=1).values
    lo,hi=ordered[:,int(.05*DRAWS)],ordered[:,int(.95*DRAWS)]
    hit=(lo<=y)&(y<=hi)
    return (samples<y[:,None]).sum(1).cpu().numpy().astype('u2'),(samples==y[:,None]).sum(1).cpu().numpy().astype('u2'),hit.cpu().numpy()


def simulate(engine,stage,family,mode,policy,noise,truth,fraction,start):
    b=len(truth)
    y=device64(truth)
    gram=torch.zeros((b,216,216),dtype=torch.float64,device=DEVICE)
    rhs=torch.zeros((b,216),dtype=torch.float64,device=DEVICE)
    law=Law(engine,gram,rhs)
    infer=[torch.Generator(device=DEVICE).manual_seed(SEED+500_000*stage+1000*start+i) for i in range(2)]
    planner=torch.Generator(device=DEVICE).manual_seed(SEED+500_000*stage+1000*start+75)
    recorder=torch.Generator(device=DEVICE).manual_seed(SEED+500_000*stage+1000*start+95)
    if family=='sparse':
        zs=[randn((b,N,217),g) for g in infer]
        evidence=[torch.zeros(b,device=DEVICE) for _ in infer]
    else:
        w=library_posterior(engine,law)
    item=torch.arange(b,device=DEVICE)
    used=torch.zeros((b,150),dtype=torch.bool,device=DEVICE)
    random=torch.argsort(uniform((b,150),planner),dim=1)
    actions,scores=[],[]
    result={}
    for step in range(1,25):
        if policy=='random':
            action=random[:,step-1]
            score=torch.zeros(b,device=DEVICE)
        else:
            if family=='sparse':
                draws=[sample_sparse(z,law,engine,v,planner,128) for z,v in zip(zs,evidence)]
                x,masks=(torch.cat(a,dim=1) for a in zip(*draws))
            else:
                x,masks=sample_library(engine,law,w,planner,256)
            action,score=choose(engine,mode,x,masks,used,policy)
        used[item,action]=True
        actions.append(action.cpu().numpy())
        scores.append(score.cpu().numpy())
        increment=engine.gram[mode][action]
        gram=gram+increment
        rhs=rhs+(increment@y[...,None])[...,0]+noise[item,action]
        current=Law(engine,gram,rhs)
        if family=='sparse':
            for k,g in enumerate(infer):
                zs[k],added,_,_=update(zs[k],engine.root,engine.config,law,current,g,step==1)
                evidence[k]+=added
        else:
            w=library_posterior(engine,current)
        law=current
        if step not in STEPS:
            continue
        if family=='sparse':
            probability=torch.stack([(shift(z,engine.root,engine.config)>0).float().mean(1)*
                         torch.sigmoid(v-law.null+np.log((1-engine.study.hp[0])/engine.study.hp[0]))[:,None] for z,v in zip(zs,evidence)]).mean(0)
            if stage:
                sample=[sample_sparse(z,law,engine,v,recorder,N)[0] for z,v in zip(zs,evidence)]
        else:
            probability=w.reshape(b,-1,3).sum(2)@engine.masks
            if stage:
                sample=[sample_library(engine,law,w,recorder,DRAWS)[0]]
        result[f'p{step}']=probability.cpu().numpy()
        if stage:
            rank,tie,hit=(np.stack(r,axis=1) for r in zip(*(record(x,truth) for x in sample)))
            result.update({f'less{step}':rank,f'equal{step}':tie,f'hit{step}':hit})
    return result | dict(actions=np.stack(actions,axis=1),scores=np.stack(scores,axis=1))


class Belief:
    def __init__(self, engine, seed, library=False):
        self.engine=engine
        self.library=library
        self.G=torch.zeros((1,216,216),dtype=torch.float64,device=DEVICE)
        self.b=torch.zeros((1,216),dtype=torch.float64,device=DEVICE)
        self.law=Law(engine,self.G,self.b)
        self.planner=torch.Generator(device=DEVICE).manual_seed(seed+3)
        self.recorder=torch.Generator(device=DEVICE).manual_seed(seed+4)
        self.used=torch.zeros((1,150),dtype=torch.bool,device=DEVICE)
        if library:
            self.w=library_posterior(engine,self.law)
        else:
            self.g=[torch.Generator(device=DEVICE).manual_seed(seed+i) for i in range(2)]
            self.z=[randn((1,N,217),g) for g in self.g]
            self.evidence=[torch.zeros(1,device=DEVICE) for _ in self.g]

    def select(self, policy):
        p=self.engine
        if self.library:
            x,m=sample_library(p,self.law,self.w,self.planner,256)
        else:
            dm=[sample_sparse(z,self.law,p,s,self.planner,128) for z,s in zip(self.z,self.evidence)]
            x,m=[torch.cat(row,dim=1) for row in zip(*dm)]
        return int(choose(p,MODE,x,m,self.used,policy)[0].item())

    def advance(self,a,G,b):
        first=not bool(self.used.any())
        self.used[0,a]=True
        self.G=self.G+device64(G)
        self.b=self.b+device64(b)
        next_law=Law(self.engine,self.G,self.b)
        if self.library:
            self.w=library_posterior(self.engine,next_law)
        else:
            for k,g in enumerate(self.g):
                self.z[k],extra,_,_=update(self.z[k],self.engine.root,self.engine.config,self.law,next_law,g,first)
                self.evidence[k]+=extra
        self.law=next_law

    def snapshot(self, truth):
        p=self.engine
        if self.library:
            prob=self.w.reshape(1,-1,3).sum(2)@p.masks
            samples=[sample_library(p,self.law,self.w,self.recorder,DRAWS)[0]] if truth is not None else []
        else:
            prob=torch.stack([(shift(z,p.root,p.config)>0).float().mean(1)*torch.sigmoid(e-self.law.null+
                              np.log((1-p.study.hp[0])/p.study.hp[0]))[:,None] for z,e in zip(self.z,self.evidence)]).mean(0)
            samples=[sample_sparse(z,self.law,p,e,self.recorder,N)[0] for z,e in zip(self.z,self.evidence)] if truth is not None else []
        out={'probability':prob[0].cpu().numpy()}
        if samples:
            for key,arr in zip(('less','equal','hit'),zip(*(record(x,truth[None]) for x in samples))):
                out[key]=np.concatenate(arr,axis=0)
        return out


class SummaryBelief(Belief):
    def snapshot(self, truth):
        value = super().snapshot(truth)
        if truth is not None:
            # Draw from cloned recorder state; leave production samples and RNG untouched.
            saved = self._report_recorder
            samples = [sample_sparse(z,self.law,self.engine,e,saved,DRAWS)[0]
                       for z,e in zip(self.z,self.evidence)]
            value['mean'] = sum(x[0].mean(0).cpu().numpy() for x in samples)/len(samples)
        return value

    def __init__(self, *args, **kwargs):
        super().__init__(*args,**kwargs)
        self._report_recorder = self.recorder.clone_state()


class InstrumentedBelief(Belief):
    def __init__(self,p,seed):
        super().__init__(p,seed)
        self.alert = torch.Generator(device=DEVICE).manual_seed(seed+9)
        self.alert_noise = np.random.default_rng(seed+11)

    def forecast(self, system, action, H, residual, sensor):
        p = self.engine
        draws = [sample_sparse(z,self.law,p,e,self.alert,256)[0][0].cpu().numpy().astype(float)
                 for z,e in zip(self.z,self.evidence)]
        x = np.concatenate(draws,axis=0)
        F = system.shared[action]
        coupling = F@np.linalg.solve(system.A,system.B)
        means = x@(H-coupling).T+F@np.linalg.solve(system.A,system.h)
        conditional = system.independent+sensor+F@np.linalg.solve(system.A,F.T)
        conditional = (conditional+conditional.T)/2
        average = means.mean(0)
        innovation = residual-average
        covariance = conditional+np.cov(means,rowvar=False)
        white = float(innovation@np.linalg.solve(covariance,innovation)/len(innovation))
        noise = self.alert_noise.standard_normal((4096,len(average)))@np.linalg.cholesky(conditional).T
        pred = np.repeat(means,8,axis=0)+noise
        low,high = np.quantile(pred,[.05,.95],axis=0)
        outside = float(((residual<low)|(residual>high)).mean())
        return [white,outside]

    def width(self):
        # Use cloned recorder state so the samples exactly match production
        # snapshots, without consuming either its RNG or the policy's RNG.
        clone = self.recorder.clone_state()
        widths = []
        for z,e in zip(self.z,self.evidence):
            draws = sample_sparse(z,self.law,self.engine,e,clone,DRAWS)[0].sort(dim=1).values
            widths.append((draws[:,int(.95*DRAWS)]-draws[:,int(.05*DRAWS)]).mean().item())
        return float(np.mean(widths))


class FormalBelief(SummaryBelief,InstrumentedBelief):
    """The frozen mean recorder and independent forecast stream share one posterior."""
