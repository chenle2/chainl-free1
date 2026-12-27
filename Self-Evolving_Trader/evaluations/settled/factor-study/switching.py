from __future__ import annotations

import numpy as np
from numba import njit

from sim.adaptive import normalized
from sim.net_rate import factors, weights


@njit(cache=True)
def choose(scores, costs, origin, step, count, bonus, extra, confirm):
    n,m=scores.shape
    out=np.zeros((n,m),dtype=np.float64)
    before=np.zeros(m,np.bool_)
    rank=np.empty(m)
    for i in range(origin,n,step):
        for j in range(m):
            fee=extra*costs[i,j]
            rank[j]=scores[i,j]-bonus-fee if before[j] else scores[i,j]+fee
            if confirm and i>origin and not before[j]:
                rank[j]=max(rank[j],scores[i-step,j]+fee)
        before[:]=False
        for q in range(count):
            best=0
            value=np.inf
            for j in range(m):
                if rank[j]<value:
                    value=rank[j]
                    best=j
            before[best]=True
            rank[best]=np.inf
            out[i,best]=-1.0/count
    return out


def baseline(panel):
    data=factors(panel)
    left=normalized(data["skew",672])
    momentum=normalized(data["momentum_carry",336])
    volatility=normalized(data["risk",336])
    return left+.5*momentum,left+.5*volatility


def liquidity(view, spec):
    p=view.panel
    tick=p.ticks / p.close
    risk=np.maximum(.0001, np.log(p.high / p.low))
    impact=spec.slippage*(1+np.sqrt(2450./np.maximum(1.,np.nan_to_num(view.volume)*.001)))
    bps=(spec.commission+impact)*.0001+.5*np.maximum(spec.spread/10000.,tick)
    return np.clip(bps/risk,.01,.5)


RULES={
    "core":(.0,.0,False),
    "retain10":(.1,0.,False),
    "retain25":(.25,0.,False),
    "retain50":(.5,0.,False),
    "scale25":(0.,.25,False),
    "scale50":(0.,.5,False),
    "scale100":(0.,1.,False),
    "confirm":(0.,0.,True),
    "persist":(.1,.5,True),
}


def retention(base, costs, first, lag, rule):
    if rule=="core":
        return weights(base,1,"short",4)
    if base.shape!=costs.shape or not np.all(np.isfinite(costs)):
        raise ValueError("选币成本无效")
    z=normalized(base)
    signal=choose(z,costs,first-1-lag,6,4,*RULES[rule])
    return signal
