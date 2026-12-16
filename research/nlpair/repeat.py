"""Exploratory repeat check. No model edits and no new simulator calls."""
import numpy as np
from scipy.special import ndtr
from . import metrics as nm


def adjusted(y,w,repeat_sq):
    assert abs(w.sum())<1e-10
    v=w@y
    return float(v@v-.5*(w@w)*repeat_sq)


def transfer(G,first,other,repeat):
    e=np.eye(len(G))
    a,b,r=e[[first,other,repeat]]
    u=a-b
    d=np.sqrt(nm.den(u@G@u))
    rep=np.sqrt(max(0.,(a-r)@G@(a-r)))
    margin=u@G@(r-.5*(a+b))/d
    return dict(d_repeat=rep,apparent=ndtr(rep/2),A_recall=ndtr(margin),
                A_margin=margin,A_in=ndtr(d/2))


def check(y,q,G):
    e=np.eye(len(y))
    rep=(y[7]-y[16])@(y[7]-y[16])
    k=np.log(18)/np.log(2)
    weights=dict(A2=e[6]-e[0],A6=e[7]-e[0],A18=e[8]-e[0],
                 locations=e[7]-e[9],depth=e[7]-e[12],withB=e[10]-e[9],
                 add=e[10]-e[7]-e[9]+e[0],curve=e[8]-2*e[7]+e[6],
                 extrapolate=e[8]-e[0]-k*(e[6]-e[0]))
    result=dict(repeat_sq=rep,**transfer(G,7,9,16))
    for name,w in weights.items():
        result[name+'_raw']=adjusted(y,w,0)
        result[name+'_null']=float(.5*(w@w)*rep)
        result[name+'_excess']=adjusted(y,w,rep)
    def gain(v,d):
        return v@d/nm.den(v@v)
    def alpha(j):
        return gain(q[j]-q[0],y[j]-y[0])
    for j,z in [(1,0),(6,10),(11,20)]:
        v=q[j+1]+q[j+3]-2*q[0]
        result['gain_change_'+str(z)]=alpha(j+2)-alpha(j)
        result['add_projection_'+str(z)]=gain(v,y[j+4]-y[j+1]-y[j+3]+y[0])
    result['first_delta']=alpha(7)-alpha(2)
    result['second_delta']=alpha(16)-alpha(2)
    result['repeat_gain_delta']=alpha(16)-alpha(7)
    return result
