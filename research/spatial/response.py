"""Tensor implementation of the response functions."""
import numpy as np
import torch
from .fit import DENOM
from .score import ARMS


class Response:
    """One response per particle, sharing the same precomputed schedule."""
    def __init__(self,H,params,arm,device):
        def tensor(v):
            return torch.as_tensor(v,dtype=torch.float64,device=device)
        self.H = tensor(H.T).contiguous()
        self.nonlinear = arm=='nonlinear'
        if arm == 'H':
            return
        if arm not in ARMS:
            raise ValueError('Unknown response law')
        G = params['G']
        centers = params['centers']
        self.coef = tensor(params[arm+'_coef'])
        self.H = self.H + tensor(G@centers.T/DENOM) @ self.coef
        if self.nonlinear:
            self.c = -np.log(4.)/.75
            self.U = tensor(G@(self.c*np.expm1(-centers)).T/DENOM)

    def __call__(self,s,t):
        s = s.double()
        end = 16*t
        value = s @ self.H[:,:end]
        if self.nonlinear:
            p = (self.c*torch.expm1(-s)) @ self.U
            value = value + (p+p.square()) @ self.coef[:,:end]
        return value
