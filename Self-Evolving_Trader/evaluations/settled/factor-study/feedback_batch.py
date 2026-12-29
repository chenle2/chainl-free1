from __future__ import annotations

import argparse
import json
from pathlib import Path

from feedback_checkpoint import OUT, capture
from feedback_evaluate import build
from feedback_market_sources import DEST, restored

from sim.feedback import require
from sim.feedback_snapshot import inspect_board, publish
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.trial_review import archive


def verify(folder):
    manifest = read(folder / "verified.json")
    require(all(digest(folder / k) == v for k, v in manifest["files"].items()), "上一次分析摘要不符")
    report = read(folder / "review.json")
    raw = DEST / manifest["label"] / "results"
    require(report["source"] == digest(raw / "proof.json"), "原始表格摘要改变")
    proofs = read(raw / "proof.json")
    require(all(digest(raw / k) == h for k, h in proofs["files"].items()), "反馈文件有变动")
    require(report["at"] == manifest["at"] == proofs["through"], "分析时点不符")
    require(report["realTrading"] is False, "不处理实盘或未标明的来源")
    return report


def finish(label, through):
    require(label.replace("-", "").isalnum(), "批次名称不符")
    _, issued = restored(label)
    require(through * 1000 <= issued and through % 900 == 0, "样本尚未结算")
    current = DEST / label / "results/proof.json"
    if not current.exists():
        build(label, through)
    require(read(current)["through"] == through, "批次对应不同的收盘时刻")
    if not (OUT / label / "verified.json").exists():
        capture(label)
    report = verify(OUT / label)
    published = publish(Path("evaluations"), label)
    data = inspect_board(published)
    public = archive(Path("evaluations"), data["asof"])
    require(
        report["venue"] == data["venue"] and report["strategies"] == data["coverage"]["arms"],
        "面板与结论不一致",
    )
    print(
        json.dumps(
            {
                "label": label,
                "verified": True,
                "through": report["asOf"],
                "strategies": report["strategies"],
                "board": str(published),
                "observations": public,
                "review": str(OUT / label / "review.json"),
            },
            ensure_ascii=False,
        )
    )


def resume():
    marker = read(OUT / "LATEST.json")
    folder = OUT / marker["label"]
    require(
        folder == Path(marker["folder"]) and digest(folder / "verified.json") == marker["index"],
        "索引校验失败",
    )
    r = verify(folder)
    index = read(DEST / marker["label"] / "results/proof.json")
    public = archive(Path("evaluations"), index["available"])
    print(
        json.dumps(
            {
                "last": r["asOf"],
                "observations": public,
                "ledger": r["venue"]["net"],
                "source": r["files"],
                "checks": str(folder / "verified.json"),
                "feedback": read(folder / "next.json"),
                "simulationEnd": r["authorizedUntil"],
                "live": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="复核上一批策略反馈或完成一次已收齐的模拟账本复盘")
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("resume")
    finalize = actions.add_parser("finish")
    finalize.add_argument("label")
    finalize.add_argument("through", type=int)
    args = cli.parse_args()
    if args.action == "resume":
        resume()
    else:
        finish(args.label, args.through)
