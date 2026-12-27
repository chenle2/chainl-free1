from pathlib import Path
from sim.strategy_replay import registry,PRICE,DIRECT,LIQUID
from sim.basket import utc,timestamp
from collections import Counter
import numpy as np
loc=Path("/home/cl/chainl-free/state/perp")
live=Path('evaluations/live')
models=registry(live,loc,loc/'synchronized')
from sim.strategy_replay import allocate,settle_rate,hours_market,hourly_targets,settle_hourly
from sim.market_state import recent_observations,signals
from sim.position_signals import load
from sim.validate_accounts import periods
from assemble import align,apply_patches,ARCHIVE,POOLS
CACHE={2023:Path("evaluations/prior-ml")}|{y:Path("evaluations/rate-ml") for y in range(2024,2027)}
def external(p):
 position=load(ARCHIVE,p).entries
 index=align(p,40*24)
 apply_patches(p,index)
 return recent_observations(index,position,p)
def hour():
 mo=hours_market(loc,timestamp("2026-01-01"),timestamp("2026-02-01"),external)
 for name,model in models.items():
  if model.group!=PRICE:continue
  tgt=hourly_targets(mo,model,model.lag())
  q=settle_hourly(mo,tgt,model,0,model.cost,model.delay)
  print(name,tgt.proposals.shape,q.hourly.sum(),q.orders,int(q.adverse),flush=True)
def month(start,end):
 mm={k:v.model for k,v in models.items() if v.group==LIQUID}
 mo=next(periods(POOLS,CACHE,mm,timestamp(start),timestamp(end),{}))
 p=mo.view.panel
 ex=external(p)
 context=signals(p,ex)
 watch=load(ARCHIVE,p).entries
 print('External',np.isfinite(ex[960:]).mean((0,1)))
 mo.models.update({k:v.model for k,v in models.items()if v.group==DIRECT})
 print(len(mo.models),flush=True)
 for name,model in models.items():
  if model.group==PRICE:continue
  tgt=allocate(mo,context,watch,model,model.lag())
  q=settle_rate(mo,tgt,model,0,model.cost)
  print(name,tgt.proposals.shape,q.hourly.sum(),q.orders,int(q.adverse),flush=True)
import sys
if sys.argv[1]=='h':hour()
else:month(sys.argv[1],sys.argv[2])
