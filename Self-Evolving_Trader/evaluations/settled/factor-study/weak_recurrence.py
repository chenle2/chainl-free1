from __future__ import annotations
from pathlib import Path
import time
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import timestamp

DESK = Path("evaluations/live/forward-desk")
BOOK = DESK.parent / "forward"
NOW = timestamp("2026-12-27T06:00:00Z")
SIGNAL = "1000PEPEUSDT"
CASE = DESK / "recurrence"
SPEC = CASE / "design.json"
MEMBERS = ["equal-long", "rate", "base-relative", "blend-third", "paired-third"]


def define():
    signatures = {}
    for t in range(NOW - 3 * 3600, NOW + 1, 3600):
        f = DESK / "plans" / f"{t}.json"
        receipt = DESK / "received" / f"{t}.json"
        audit = read(receipt)
        assert audit["sha256"] == digest(f) and audit["stamp"] < 1000 * t
        focus = [
            n.split(".")[1]
            for n, r in read(f)["plans"].items()
            if r["choice"] == "focus" and r["contract_risks"][0]["symbol"] == SIGNAL
        ]
        assert sorted(focus) == sorted(MEMBERS if t >= NOW - 7200 else [])
        signatures[str(f)] = digest(f)
        signatures[str(receipt)] = digest(receipt)
    for path in [BOOK / "trial.json", Path(__file__), BOOK / f"events/{NOW}/decision.json"]:
        signatures[str(path)] = digest(path)
    CASE.mkdir(exist_ok=True)
    if not SPEC.exists():
        moment = time.time_ns() // 1000000
        assert audit["stamp"] <= moment < NOW * 1000
        frozen(
            SPEC,
            dict(
                registered=moment,
                at=NOW,
                focus=SIGNAL,
                models=MEMBERS,
                sources=signatures,
                observation="五个账户对同一合约连续三个小时提出多头减半。所有信号取自当前模拟已保存的计划。前两个小时的波动对研究者可见，单独列示。合约和行情完全重合，按一次事件解释。",
                question="连续出现的弱势是否支持第三次继续减仓。比较从本次开始维持策略、首次减半、全部退出，与先前已经减半后保持现状、再减半和全部退出。仅调整该合约，保留同样的调仓时间、可用资金、价格、数量约束和交易成本。没有足额盘口则说明原因。",
                timing="用本次决策时刻前同一批盘口作为期初，单独比较之后一小时、六小时。以六小时为主。先前两次只在首次实施减半，此后遵循原调仓计划，直至此次复核。第二次未追加操作。若原策略在中途重新调仓，完整记录。",
                criterion="主判断比较已减半后再减半与保持当前数量。六小时净增量须大于零，最大回撤不增加。五个账户逐项报告并对相同数量和成交路径去重。若方向反转导致提前减仓损失机会，记录损失幅度。全部退出与从未减仓的账户为辅助对照。",
                hypothesis="主动卖出较多且相对走势持续偏弱时，重复信号可能带来新的风险信息。如果反弹收益超过回避的损失和额外成本，就暂停对重复信号继续减仓的建议。",
            ),
        )
    sealed = read(SPEC)
    assert sealed["sources"] == signatures and audit["stamp"] <= sealed["registered"] < 1000 * NOW
    print("复核", digest(SPEC), round(NOW - sealed["registered"] / 1000, 3), len(MEMBERS))


if __name__ == "__main__":
    define()
