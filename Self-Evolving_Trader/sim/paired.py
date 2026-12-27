from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

from microstructure.watch import atomic_json
from . import paper
from .basket import timestamp


def initialize(root, source, first, lag):
    destination = root / f"paired-{lag:02d}s"
    destination.mkdir(exist_ok=True)
    setup = json.loads(json.dumps(dict(source, lag=lag, lead_sec=2700), allow_nan=False))
    model_path = destination / "model.json"
    if not model_path.exists():
        atomic_json(model_path, setup)
    raw = model_path.read_bytes()
    if json.loads(raw) != setup:
        raise ValueError("已有模型和预期模型不一致")
    digest = hashlib.sha256(raw).hexdigest()
    path = destination / "paper.json"
    if not path.exists():
        atomic_json(path, paper.new_account(setup, digest, first))
    account = json.loads(path.read_text())
    if account["model"] != digest:
        raise ValueError("账户和冻结策略不一致")
    return path, setup, digest


def tick(root, accounts, origin):
    forecast = None
    due = []
    for path, model, digest in accounts:
        try:
            state = json.loads(path.read_text())
            if state["model"] != digest:
                raise ValueError("模拟账户版本不一致")
            now = int(time.time())
            if (
                forecast
                and not state["pending"]
                and state["next"] == forecast["boundary"]
                and now < state["next"]
                and not state["deferred"]
            ):
                state["pending"] = dict(deepcopy(forecast), lag=model["lag"])
                atomic_json(path, state)
            paper.advance(root, path, model, state, now, origin)
            if state["pending"] and not forecast:
                forecast = state["pending"]
            due.append(state["next"] + model["lag"] - time.time())
        except Exception:
            logging.exception("对照账户推进失败 %s", path.parent.name)
    return max(0.25, min([4.0, *due])) if due else 10.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--origin", type=timestamp, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    model = json.loads(args.model.read_text())
    first = (int(time.time()) // 3600 + 1) * 3600
    accounts = [initialize(args.state, model, first, lag) for lag in (0, 60, 180)]
    while True:
        time.sleep(tick(args.state, accounts, args.origin))


if __name__ == "__main__":
    main()
