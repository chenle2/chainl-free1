from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from sim.forward_report import LABELS

PAPER_NAMES = ("对照 · 原反弹减半", "持仓与趋势调权", "急涨调减多头", "持仓结构调权")
HEADERS = {"Cache-Control": "no-store"}
CAUSES = ("市场方向", "合约相对走势", "成交时点", "滑点", "手续费", "资金费", "到期处理")
ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    BadZipFile,
    IndexError,
    OverflowError,
    csv.Error,
    EOFError,
)


@dataclass(frozen=True)
class Run:
    key: str
    label: str
    year: int
    revised: int
    phase: int
    delay: int
    reinvest: int
    raw: Path
    raw_hash: str
    effects: Path
    effects_hash: str
    state: Path
    state_hash: str


def checked(path, checksum):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError("文件摘要与归档不一致")
    return content


def member(root, relative):
    path = (root / relative).resolve()
    if path.suffix != ".npz" or not path.is_relative_to(root.resolve()):
        raise ValueError("记录路径无效")
    return path


@lru_cache(maxsize=2)
def catalog(root, version):
    summary = json.loads(version)
    base = root / "attribution-03"
    if tuple(summary["components"]) != CAUSES:
        raise ValueError("损益分类不一致")
    raw = checked(base / "index.csv", summary["files"]["index.csv"])
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    runs = []
    occupied = set()
    for row in rows:
        family = int(row["类型"])
        name = row["方案"]
        if family == 1 and name in ("0", "1", "2", "3"):
            label = PAPER_NAMES[int(name)]
        elif family == 2 and name in LABELS:
            label = LABELS[name]
        else:
            raise ValueError("策略类型无效")
        year, alt, phase, lag, wealth = [int(row[k]) for k in ["年", "递补", "起点", "延迟", "复投"]]
        flags = (family, name, year, alt, phase, lag, wealth)
        if (
            flags in occupied
            or alt not in (0, 1)
            or lag not in (180, 600)
            or wealth not in (0, 1)
            or not 0 <= phase < 48
        ):
            raise ValueError("账本字段异常")
        occupied.add(flags)
        context = f"context-{year}-{alt}.npz"
        runs.append(
            Run(
                f"{family}/{name}",
                label,
                year,
                alt,
                phase,
                lag,
                wealth,
                member(root / f"losses-{family:02d}", row["原路径"]),
                row["原摘要"],
                member(base, row["分解路径"]),
                row["分解摘要"],
                member(base, context),
                summary["files"][context],
            )
        )
    if len(runs) != summary["ledgers"]:
        raise ValueError("清单缺少账本")
    return tuple(runs)


@lru_cache(maxsize=2)
def additional_runs(root, prior, version, source, kinds):
    folder = root / source
    facts = root / "attribution-03"
    manifest = json.loads(version)
    if tuple(manifest["labels"]) != CAUSES or manifest["context"] != hashlib.sha256(prior).hexdigest():
        raise ValueError("新版盈亏分项和市场观测不一致")
    context_files = json.loads(prior)["files"]
    raw = checked(folder / "index.csv", manifest["files"]["index.csv"])
    runs = []
    unique = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        kind, year, alternate, phase, delay, growth = (
            int(row[key]) for key in ("类型", "年", "递补", "起点", "延迟", "复投")
        )
        strategy = row["方案"]
        key = f"{kind}/{strategy}"
        params = (key, year, alternate, phase, delay, growth)
        if (
            params in unique
            or kind not in kinds
            or year not in range(2023, 2027)
            or (alternate and year != 2026)
            or phase not in range(6)
            or growth not in (0, 1)
            or alternate not in (0, 1)
            or delay not in (180, 600)
        ):
            raise ValueError("持续资金账本索引无效")
        unique.add(params)
        path = member(folder, row["路径"])
        state = f"context-{year}-{alternate}.npz"
        runs.append(
            Run(
                key,
                manifest["methods"][strategy],
                year,
                alternate,
                phase,
                delay,
                growth,
                path,
                row["摘要"],
                path,
                row["摘要"],
                member(facts, state),
                context_files[state],
            )
        )
    if len(runs) != manifest["ledgers"]:
        raise ValueError("新版交易记录不完整")
    return tuple(runs)


def get_runs(root):
    raw = (root / "attribution-03" / "summary.json").read_bytes()
    runs = catalog(root, raw)
    for source, kinds in (("updated-05", (3, 4)), ("causes-41", (5, 6))):
        manifest = root / source / "overview.json"
        if manifest.is_file():
            runs += additional_runs(root, raw, manifest.read_bytes(), source, kinds)
    return runs


def holding_comparisons(root, run):
    group = int(run.key.split("/")[0])
    if group not in (5, 6):
        return []
    settings = [run.year, run.revised, run.phase, run.delay, run.reinvest, group - 5]
    name = "comparisons/" + "-".join(map(str, settings)) + ".json"
    folder = root / "causes-41"
    version = json.loads((folder / "overview.json").read_bytes())
    payload = json.loads(checked(folder / name, version["files"][name]))
    if payload["settings"] != settings:
        raise ValueError("持仓复盘与调仓时段不符")
    seen = set()
    for event in payload["events"]:
        identity = event["time"], event["asset"]
        if identity in seen or event["side"] not in (-1, 1) or event["time"] % 3600:
            raise ValueError("持仓复盘事件重复或无效")
        seen.add(identity)
        labels = {row["horizon"] for row in event["history"]}
        if "方向结束" not in labels or len(labels) != len(event["history"]):
            raise ValueError("持仓观察期限不完整")
        for row in event["history"]:
            if row["hours"] <= 0 or not all(math.isfinite(v) for k, v in row.items() if k != "horizon"):
                raise ValueError("持仓观察数据无效")
            direct = row["reduce"] - row["keep"]
            control = row["reduce"] - row["control"]
            effect = math.fsum(row[k] for k in ("price", "execution", "funding", "reserve"))
            if max(abs(direct - row["delta"]), abs(control - row["equal"]), abs(effect - direct)) > 1e-6:
                raise ValueError("持仓复盘盈亏分解不符")
    return payload["events"]


@lru_cache(maxsize=2)
def context(path, checksum):
    with np.load(io.BytesIO(checked(path, checksum)), allow_pickle=False) as z:
        return z["clock"], z["symbols"], z["state"]


def number(v):
    if not np.isfinite(v):
        return None
    return round(float(v), 10)


def feature_values(data):
    result = [number(q) for q in data]
    for i in (5, 6, 7):
        if result[i] is not None:
            result[i] = number(math.exp(result[i]))
    return result


def sample(run):
    with np.load(io.BytesIO(checked(run.raw, run.raw_hash)), allow_pickle=False) as z:
        trades = z["exits"]
        symbols = z["symbols"]
    with np.load(io.BytesIO(checked(run.effects, run.effects_hash)), allow_pickle=False) as z:
        impact = z["attribution"]
    if trades.shape != (len(impact), 14) or impact.shape != (len(trades), 17):
        raise ValueError("成交记录数量异常")
    if not np.isfinite(trades).all() or not np.isfinite(impact).all():
        raise ValueError("存在缺失的损益分项")
    if not np.allclose(trades[:, 11], impact[:, :7].sum(1), rtol=0.0, atol=1.0e-6):
        raise ValueError("平仓归因与净损益不守恒")
    expected = np.where(trades[:, 11] < -1.0e-9, impact[:, :7].argmin(1), -1)
    if not np.array_equal(expected, impact[:, 7]):
        raise ValueError("最大亏损分项与明细不符")
    clock, names, state = context(run.state, run.state_hash)
    if names.ndim != 2 or state.shape != (len(clock), names.shape[1], 16):
        raise ValueError("平仓记录与市场指标维度不匹配")
    if np.any(impact[:, 11] < 0) or np.any(trades[:, 2] < 0):
        raise ValueError("月份或合约序号无效")
    if not np.isin(trades[:, 3], [-1, 1]).all() or np.any(trades[:, 0] > trades[:, 1]):
        raise ValueError("仓位方向或交易时点无效")
    head = impact[:, 8].astype(int)
    positions = impact[:, 9].astype(int)
    if np.any(head < 0) or np.any(positions < head) or np.any(positions > impact[:, 10]):
        raise ValueError("仓位时序不一致")
    if not np.array_equal(names, symbols) or not np.array_equal(clock[head], trades[:, 0]):
        raise ValueError("市场数据和持仓时点不一致")
    symbol = names[impact[:, 11].astype(int), trades[:, 2].astype(int)]
    return trades, impact, symbol, clock, state


def select_rows(run, side, cause, symbol, month, outcome):
    trades, impact, names, clock, state = sample(run)
    chosen = trades[:, 11] < -1.0e-9
    if outcome == "profits":
        chosen = trades[:, 11] > 1.0e-9
    if outcome == "all":
        chosen = np.ones(len(trades), dtype=bool)
    if side:
        chosen &= trades[:, 3] == side
    if cause >= 0:
        chosen &= impact[:, 7] == cause
    if symbol:
        chosen &= names == symbol
    if month:
        chosen &= impact[:, 11] == month - 1
    ids = np.flatnonzero(chosen)
    offset = np.argsort(trades[ids, 11], kind="stable")
    selected = ids[offset[::-1] if outcome == "profits" else offset]
    return (trades, impact, names, clock, state), selected


def record(series, k):
    trades, impact, symbols, clock, states = series
    trade = trades[k]
    attribution = impact[k]
    coin = int(trade[2])
    at, extra = map(int, attribution[8:10])
    return dict(
        id=int(k),
        asset=str(symbols[k]),
        side=int(trade[3]),
        opened=int(trade[0]),
        closed=int(trade[1]),
        updated=int(clock[extra]),
        quantity=number(trade[4]),
        entry=number(trade[5]),
        exit=number(trade[6]),
        gross=number(trade[7]),
        net=number(trade[11]),
        kind=int(trade[13]),
        cause=int(attribution[7]),
        effect=[number(v) for v in attribution[:7]],
        favourable=number(attribution[12]),
        adverse=number(attribution[13]),
        reductions=int(attribution[14]),
        entries=int(attribution[15]),
        state=feature_values(states[at, coin]),
        latest=feature_values(states[extra, coin]),
    )


def page(series, selected, offset, limit):
    trades, impact, symbols, _, _ = series
    valid = trades[selected, 11]
    counts = [int(np.sum(impact[selected, 7] == i)) for i in range(len(CAUSES))]
    return dict(
        count=len(selected),
        total=len(trades),
        net=number(valid.sum()),
        gross=number(trades[selected, 7].sum()),
        costFlips=int(trades[selected, 12].sum()),
        symbols=sorted(set(map(str, symbols))),
        causes=counts,
        records=[record(series, i) for i in selected[offset : offset + limit]],
    )


def export(series, selected):
    rows = io.StringIO(newline="")
    writer = csv.writer(rows)
    columns = [
        "合约",
        "方向",
        "入场UTC秒",
        "最后加仓UTC秒",
        "退出UTC秒",
        "数量",
        "入场参考均价",
        "退出参考价",
        "毛损益",
        "净收益",
        "最大损失项",
        *CAUSES,
        "整点最高浮盈率",
        "整点最大浮亏率",
    ]
    stats = "近六小时涨幅 日涨幅 周涨幅 三日小时波动 未平仓量日变化 头部持仓比 头部账户比 全体账户比 合约主动量差 现货主动量差 指数价差 溢价指数 历史日资金费率 现货量比例 BTC日涨幅 日上涨比例".split()
    writer.writerow(columns + [phase + k for phase in ("开仓前", "最近加仓前") for k in stats])
    for i in selected:
        r = record(series, i)
        label = CAUSES[r["cause"]] if r["cause"] >= 0 else ""
        writer.writerow(
            [
                r["asset"],
                "多" if r["side"] > 0 else "空",
                r["opened"],
                r["updated"],
                r["closed"],
                r["quantity"],
                r["entry"],
                r["exit"],
                r["gross"],
                r["net"],
                label,
                *r["effect"],
                r["favourable"],
                r["adverse"],
                *r["state"],
                *r["latest"],
            ]
        )
    return rows.getvalue().encode("utf-8-sig")


def attach(app, root):
    base = root / "pressure-review"
    asset = Path(__file__).with_name("static") / "losses.html"

    @app.get("/losses")
    def index():
        return FileResponse(asset, headers=HEADERS)

    @app.get("/losses.js")
    def script():
        return FileResponse(asset.with_suffix(".js"), media_type="application/javascript", headers=HEADERS)

    @app.get("/api/losses")
    def reports():
        try:
            runs = get_runs(base)
        except ERRORS as err:
            raise HTTPException(status_code=503, detail="历史平仓清单尚未就绪") from err
        groups = {r.key: r.label for r in runs}
        records = [[i, r.key, r.year, r.revised, r.phase, r.delay, r.reinvest] for i, r in enumerate(runs)]
        return dict(versions=groups, runs=records, parts=list(CAUSES))

    @app.get("/api/losses/{ledger}")
    def rows(
        ledger: int,
        side: int = 0,
        cause: int = -1,
        symbol: str = "",
        month: int = 0,
        offset: int = 0,
        limit: int = 30,
        outcome: str = "losses",
        download: bool = False,
    ):
        if (
            side not in (-1, 0, 1)
            or not -1 <= cause < len(CAUSES)
            or not 0 <= month <= 12
            or offset < 0
            or not 1 <= limit <= 60
            or len(symbol) > 40
            or outcome not in ("losses", "profits", "all")
        ):
            raise HTTPException(status_code=400, detail="筛选条件无效")
        try:
            runs = get_runs(base)
            if ledger < 0 or ledger >= len(runs):
                raise HTTPException(status_code=404, detail="未找到对应账本")
            values, selected = select_rows(runs[ledger], side, cause, symbol, month, outcome)
            if download:
                raw = export(values, selected)
                return Response(
                    raw,
                    media_type="text/csv",
                    headers={**HEADERS, "Content-Disposition": f"attachment; filename=pressure-{ledger}.csv"},
                )
            result = page(values, selected, offset, limit)
            group = runs[ledger].key.split("/")[0]
            if group in ("5", "6"):
                result["comparisons"] = holding_comparisons(base, runs[ledger])
            return result
        except ERRORS as err:
            raise HTTPException(status_code=503, detail="成交、归因或市场档案未通过核验") from err
