from __future__ import annotations
import os, sys, csv, time
from pathlib import Path
from collections import Counter
import httpx
from individual_store import raw_archive, INDIVIDUAL
from minute_table import OUT, DATA, month_table, frozen, read, digest
from check_minute_trades import SELECT


def plans():
    used = []
    for year in (2024, 2025):
        dates = set()
        with (OUT / f"compare-{year}.csv").open(encoding="utf-8-sig") as f:
            for r in list(csv.reader(f))[1:]:
                dates.add(r[0][:10])
        for day in sorted(dates):
            for s in sorted(month_table(day[:7]).markets, key=lambda s: (s != "BTCUSDT", s)):
                used.append([s, day])
    assert len(used) == 100
    for year in (2026, 2025, 2024):
        for s, t in SELECT[year]:
            used.append([s, t[:10]])
    assert len(set(map(tuple, used))) == len(used)
    return used


def main(cutoff):
    actions = plans()
    policy = dict(
        items=actions,
        conflicts={str(y): digest(OUT / f"compare-{y}.json") for y in (2024, 2025)},
        rule="所有出现矛盾的日期覆盖当月20个标的和另外10个原抽查对照日。仅以官方摘要验证、交易编号连续、时间范围正确的独立成交档案重建同日分钟与小时量价。缺号与异序分开报告。保持原始行情及原信号不可变。",
        variants=[
            "保留原信号，按核过的小时和分钟复算成交",
            "按核过的行情重新生成信号，保留先前模型参数和选币范围",
        ],
    )
    frozen(OUT / "trade-plan.json", policy)
    seen = {}
    failures = []
    with httpx.Client(
        proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=httpx.Timeout(55.0, connect=8.0), trust_env=False
    ) as client:
        for symbol, day in actions:
            if time.time() >= cutoff:
                break
            try:
                path, row = raw_archive(client, symbol, day)
                seen[path.name] = row
            except (ValueError, httpx.HTTPError, AssertionError) as ex:
                print(symbol, day, type(ex).__name__, str(ex)[:160], flush=True)
                failures.append([symbol, day])
                if isinstance(ex, httpx.HTTPStatusError) and ex.response.status_code in (403, 418, 429):
                    break
                if len(failures) >= 4:
                    break
            if len(seen) % 5 == 0:
                print("进度", len(seen), symbol, day, sum(x["bytes"] for x in seen.values()), flush=True)
    print(len(seen), len(actions), failures, flush=True)
    if len(seen) == len(actions):
        frozen(OUT / "trade-receipts.json", seen)
        print("已核对公开逐笔档案", digest(OUT / "trade-receipts.json"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
