from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time
from sim.feedback import require
from sim.group_ledger import read
from sim.regime_observation import digest
from feedback_batch import finish, verify
from feedback_checkpoint import OUT, ROOT
from feedback_market_sources import DEST
from feedback_outcomes import evaluate
from pilot_quote_score import score
from pilot_signal_freeze import SPEC
from feedback_orders import START, replay
from pressure_restart_bars import END

LAB = Path("evaluations/settled/factor-study")
CANDIDATE = ROOT / "recheck-quotes"
STEP = ROOT / "feedback-step"
FINAL = SPEC["截止"]


def status(event, **values):
    row = dict(time=time.time_ns() // 1000000, event=event, **values)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT / "progress.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def name(path):
    require(
        path.parts[0] == "evaluations"
        and ".." not in path.parts
        and not path.is_absolute()
        and re.fullmatch(r"[a-z0-9A-Z_./-]+", str(path)),
        "只接受项目分析文件",
    )
    return str(path)


@dataclass(frozen=True)
class Peer:
    host: str
    location: str
    release: str
    python: str
    state: str
    socket: str

    def transfer(self, cmd, body):
        args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=8"]
        if self.socket:
            args += ["-S", self.socket]
        args += [self.host, "set -eu;umask 077;cd " + shlex.quote(self.location) + ";" + cmd]
        proc = subprocess.run(args, input=body, capture_output=True, timeout=110)
        if proc.returncode:
            raise RuntimeError(
                "数据作业未完成 " + str(proc.returncode) + " " + proc.stderr.decode(errors="replace")[-340:]
            )
        return proc.stdout

    def pull(self, files):
        paths = " ".join(name(f) for f in files)
        content = self.transfer("tar czf - " + paths, None)
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as stream:
            require(set(stream.getnames()) == set(map(str, files)), "归档名单不一致")
            for f in files:
                row = stream.getmember(name(f))
                require(row.isfile() and row.size <= 64 * 1024 * 1024, "不是普通文件")
                data = stream.extractfile(row).read()
                require(not f.is_symlink(), "拒绝写入符号链接")
                f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                if not f.exists():
                    tmp = f.with_suffix(f.suffix + ".receive")
                    tmp.write_bytes(data)
                    tmp.replace(f)
                require(digest(f) == hashlib.sha256(data).hexdigest(), "同名文件内容发生变化")

    def send(self, files):
        items = io.BytesIO()
        with tarfile.open(fileobj=items, mode="w:gz") as archive:
            for f in files:
                require(
                    f.is_file() and not f.is_symlink() and f.suffix in (".json", ".csv"), "不发布其他资料"
                )
                archive.add(f, arcname=name(f), recursive=False)
        checks = "\n".join(digest(f) + "  " + name(f) for f in files)
        self.transfer(
            "tar xzmf - --no-same-owner; sha256sum -c - >/dev/null <<'VERIFIED'\n" + checks + "\nVERIFIED\n",
            items.getvalue(),
        )

    def analyze(self, module, *args):
        require(
            module in ("feedback_market_sources", "feedback_outcomes", "pilot_quote_score"),
            "只允许运行复算与汇总",
        )
        file = LAB / (module + ".py")
        invocation = shlex.join(
            [
                "env",
                "PYTHONPATH=" + self.release,
                "PYTHONNOUSERSITE=1",
                "OPENBLAS_NUM_THREADS=1",
                "OMP_NUM_THREADS=1",
                "nice",
                "-n",
                "13",
                self.python,
                "-B",
                str(file),
                *map(str, args),
            ]
        )
        self.transfer(
            'echo "' + digest(file) + "  " + name(file) + '"|sha256sum -c - >/dev/null;' + invocation, None
        )

    def collect(self, label, stop):
        require(re.fullmatch("trial-[a-z0-9-]+", label), "批次错误")
        folder = DEST / label
        if not (folder / "collected.json").exists():
            self.analyze("feedback_market_sources", self.state, label)
            self.pull([folder / "input.json.gz", folder / "collected.json"])
        finish(label, stop)
        record = verify(OUT / label)
        page = ROOT / "feedback-board" / (str(read(folder / "collected.json")["issued"]) + ".json")
        files = [*sorted((folder / "results").glob("*.*")), *sorted((OUT / label).glob("*.*")), page]
        self.send(files)
        if read(OUT / "LATEST.json")["label"] == label:
            self.send([OUT / "LATEST.json"])
        status(
            "分析批次已复核",
            label=label,
            through=stop,
            files=len(files),
            net=record["venue"]["net"],
            observations=record["intervals"],
        )

    def outcome(self, at, seconds):
        self.analyze("pilot_quote_score", at, seconds)
        self.pull([CANDIDATE / str(at) / f"grade-{seconds}.json"])
        score(at, seconds, False)
        status("复核意向增量", at=at, seconds=seconds)
        if at == START:
            self.analyze("feedback_outcomes", seconds)
            self.pull([STEP / f"grade-{seconds}.json"])
            evaluate(seconds, False)
            status("核对模拟反馈对照", at=at, seconds=seconds)


def read_market(path, deadline):
    while not path.is_file():
        require(time.time() < deadline, "未按时取得 " + str(path))
        time.sleep(3.0)
    return read(path)


def process(peer):
    require(
        START == 1798438500 and FINAL == START + 1800 and END == 1798444800, "仅复算本次确认的公开实测窗口"
    )
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    errors = []

    def stage(key, op, *args):
        for i in range(3):
            try:
                op(*args)
                return
            except Exception as exc:
                status("复算异常", key=key, attempt=i + 1, reason=type(exc).__name__, detail=str(exc)[:380])
                if i < 2:
                    time.sleep(3.0)
        errors.append(key)

    def prices():
        peer.pull([CANDIDATE / str(START) / n for n in ("before.json", "decision.json", "books.json")])
        peer.pull([STEP / "prepared.json", STEP / "sizing.json"])
        replay()
        status("决策及报价双端核对", at=START)

    def account(stop):
        row = read_market(ROOT / "pilot-arrival/ledger" / f"{stop}.json", stop + 480)
        require(row["paper"] and row["time"] == stop, "模拟账本不匹配")

    def settle(stop):
        row = read_market(ROOT / "confirmed-rotation/outcomes" / str(stop) / "receipt.json", stop + 840)
        require(row["ends"] == stop, "轮换账本不匹配")
        status("逐小时模拟已接收", at=stop)

    status("开始读取本轮已登记行情", at=START, end=END)
    stage("14:15市场", account, START)
    stage("14:15事前信号", prices)
    stage("13:15一小时", peer.outcome, START - 3600, 3600)
    for delta, label in ((900, "trial-1430"), (1800, "trial-1445")):
        t = START + delta
        stage(label + "持仓", account, t)
        stage(label + "对照", peer.outcome, START, delta)
        stage(label + "归档", peer.collect, label, t)
    for t, label in ((END - 3600, "trial-1500"), (END, "trial-1600")):
        stage(label + "市场", settle, t)
        stage(label + "归档", peer.collect, label, t)
    status("本轮处理结束", missed=errors)
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="同步复核本轮限时行情试验。无下单接口。")
    for arg in ("host", "location", "release", "python", "state", "socket"):
        parser.add_argument("--" + arg, required=True)
    p = parser.parse_args()
    os.umask(0o077)
    process(Peer(**vars(p)))
