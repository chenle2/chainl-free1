from __future__ import annotations

from collections import defaultdict
import hashlib
import os
import time

import httpx
import numpy as np

from assemble import ROOT, POOLS, align
from microstructure.watch import atomic_json
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges, sample


def missing_periods():
    data = defaultdict(dict)
    for left, right in month_edges(timestamp("2023-01-01"),timestamp("2026-12-25")):
        view, first = sample(POOLS[int(utc(left)[:4])], "20", left, right)
        panel = view.panel
        price = align(panel, first)
        for j,symbol in enumerate(panel.symbols):
            use = view.live[:,j] & ~np.isfinite(price[:,j])
            use[:first-192] = False
            if not use.any():
                continue
            for t in np.unique((panel.time[use] // 86400) * 86400):
                span = np.flatnonzero((panel.time >= t-3600) & (panel.time <= t+86400))
                entry = data[symbol,int(t)]
                entry.update({int(panel.time[i]):float(price[i,j]) if np.isfinite(price[i,j]) else None for i in span})
    return data


def backfill(client,symbol,day,available,root):
    times = sorted(available)
    selected = [t for t in times if day<=t<day+86400 and available[t] is None]
    query = dict(pair=symbol,interval="1h",startTime=times[0]*1000,endTime=(times[-1]+3600)*1000-1,limit=99)
    response = client.get("https://fapi.binance.com/fapi/v1/indexPriceKlines",params=query)
    response.raise_for_status()
    raw = response.json()
    name = f"{symbol}-1h-{utc(day)[:10]}.json"
    for row in raw:
        if (row[0] % 3600000 or row[6] != row[0]+3599999
            or row[0]//1000 not in available or not 0.0<float(row[4])<np.inf):
            raise ValueError("指数补充数据与时间范围不符合")
    prices = {r[0]//1000:float(r[4]) for r in raw}
    if len(prices)!=len(raw):
        raise ValueError("指数时刻重复")
    checks = {str(t):abs(prices[t]-v)/v for t,v in available.items() if v is not None and t in prices}
    absent = [t for t in selected if t not in prices]
    target = root / name
    target.write_bytes(response.content)
    print(name,len(selected),len(absent),max(checks.values(),default=None),flush=True)
    return dict(url=str(response.request.url),symbol=symbol,start=day,missing=selected,not_available=absent,
                sha256=hashlib.sha256(response.content).hexdigest(),neighbors=checks)


def main():
    root = ROOT / "patches"
    root.mkdir(exist_ok=True)
    review = {}
    with httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"),timeout=12,trust_env=False) as client:
        for (symbol,day),items in sorted(missing_periods().items()):
            name=f"{symbol}-1h-{utc(day)[:10]}.json"
            for i in range(3):
                try:
                    review[name] = backfill(client,symbol,day,items,root)
                    break
                except httpx.HTTPError as exc:
                    code = exc.response.status_code if isinstance(exc,httpx.HTTPStatusError) else 0
                    if code in (400,403,404) or i==2:
                        review[name] = dict(error=str(exc)[:180])
                        break
                    time.sleep(65 if code in (418,429) else 3)
            atomic_json(root / "receipts.json",review)
            time.sleep(.25)
    print("files",len(review),"errors",sum("error" in x for x in review.values()))


if __name__=="__main__":
    main()
