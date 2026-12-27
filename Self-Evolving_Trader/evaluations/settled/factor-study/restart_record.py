from __future__ import annotations
from contextlib import closing
from pathlib import Path
import hashlib
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time

BASE = Path("/home/cl/chainl-free")
BINARY = BASE / "runtime/bin/python"
BACKUP = BASE / "archive/pve-20261227"
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
OLD = "ac2c88c6-28c6-4e90-9b43-72876b35c775"
MODULES = {
    "perp": "microstructure.watch",
    "quotes": "microstructure.watch",
    "controls": "sim.paper",
    "rate-accounts": "sim.paper",
    "guard-paper": "sim.paper",
    "paired": "sim.paired",
    "dashboard": "web.monitor",
}
ALLOWED = {
    "MALLOC_ARENA_MAX",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "PYTHONDONTWRITEBYTECODE",
    "HOME",
    "CHAINL_MARKET_PROXY",
    "NUMBA_CACHE_DIR",
    "PYTHONNOUSERSITE",
}
LIMITS = {
    "Restart": "on-failure",
    "RestartUSec": "15s",
    "CPUQuotaPerSecUSec": "2s",
    "MemoryMax": "1073741824",
    "TasksMax": "96",
    "UMask": "0077",
    "NoNewPrivileges": "yes",
}
STATE = BASE / "state"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert read(path) == value
        return
    tmp = path.with_suffix(".work")
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def name(key):
    return f"chainl-{key}.service"


def validate(key, cmd, folder, env):
    code = {"perp": "dd43c4d0b2b1", "quotes": "dd43c4d0b2b1", "dashboard": "5a2533c606a1"}.get(key, "ac627d6")
    assert str(BASE / "releases" / code / "Self-Evolving_Trader") == folder
    assert cmd[:4] == [str(BINARY), "-u", "-m", MODULES[key]]
    assert cmd[cmd.index("--state") + 1] == str(STATE if key == "quotes" else STATE / "perp")
    assert all(k.split("=", 1)[0] in ALLOWED for k in env)
    assert "CHAINL_MARKET_PROXY=http://127.0.0.1:7890" in env
    if key == "dashboard":
        assert cmd[-2:] == ["--port", "8777"]
    return sha(Path(folder) / (cmd[3].replace(".", "/") + ".py"))


def service(key):
    args = [
        "systemctl",
        "--user",
        "show",
        name(key),
        "-p",
        ",".join(["MainPID", "WorkingDirectory", "Environment", "ActiveState", *LIMITS]),
    ]
    rec = dict(row.split("=", 1) for row in command(*args).splitlines())
    assert rec["ActiveState"] == "active" and all(rec[k] == v for k, v in LIMITS.items())
    folder = rec["WorkingDirectory"]
    cmd = [x.decode() for x in (Path("/proc") / rec["MainPID"] / "cmdline").read_bytes().split(b"\0") if x]
    env = sorted(shlex.split(rec["Environment"]))
    hash_value = validate(key, cmd, folder, env)
    return dict(work=folder, command=cmd, env=env, sha=hash_value)


def mark():
    bag = {key: service(key) for key in MODULES}
    save(BACKUP / "services.json", dict(services=bag, limits=LIMITS, boot=OLD, python=sha(BINARY)))
    print("已验证服务", len(bag), sha(BACKUP / "services.json"))


def snapshot(tag, full):
    assert BOOT == OLD and tag in ("prepare", "ready")
    directory = BACKUP / tag
    assert not (directory / "manifest.json").exists()
    directory.mkdir(parents=True, exist_ok=True)
    accounts = {}
    files = {}
    for file in sorted((STATE / "perp").glob("*/paper.json")):
        record = read(file)
        model = file.with_name("model.json")
        assert record["model"] == sha(model)
        if full:
            assert record["mark"]["time"] >= 1798380000
        accounts[file.parent.name] = [
            record["first"],
            record["mark"]["time"],
            len(record["hours"]),
            len(record["trades"]),
            record["invalid"],
        ]
        for p in (file, model):
            out = directory / p.relative_to(STATE)
            out.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(p, out)
            assert sha(out) == sha(p)
            files[str(p.relative_to(STATE))] = sha(out)
    assert len(accounts) == 24
    if full:
        for p in [
            STATE / "quotes.sqlite3",
            STATE / "perp/quotes.sqlite3",
            STATE / "perp/funding.sqlite3",
            STATE / "perp/bars-1h.sqlite3",
            STATE / "perp/bars-1m.sqlite3",
            STATE / "perp/bars-5m.sqlite3",
        ]:
            target = directory / p.relative_to(STATE)
            with (
                closing(sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=12)) as source,
                closing(sqlite3.connect(target)) as dest,
            ):
                source.backup(dest, pages=8192, sleep=0.05)
                assert dest.execute("pragma quick_check(1)").fetchone()[0] == "ok"
            files[str(p.relative_to(STATE))] = sha(target)
        for stem in (
            "quotes.json",
            "perp/quotes.json",
            "perp/depth-status.json",
            "perp/forward-review/latest.json",
            "perp/funds/latest.json",
        ):
            out = directory / stem
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(STATE / stem, out)
            read(out)
            files[stem] = sha(out)
        for key in accounts:
            for fname in ["model.json", "paper.json"]:
                s = f"perp/{key}/{fname}"
                assert sha(STATE / s) == files[s]
    save(
        directory / "manifest.json",
        dict(
            stamp=time.time_ns() // 1000000,
            boot=BOOT,
            accounts=accounts,
            files=files,
            services=sha(BACKUP / "services.json"),
        ),
    )
    os.sync()
    print(
        "已核对账户",
        len(accounts),
        len(files),
        min(row[1] for row in accounts.values()),
        max(row[1] for row in accounts.values()),
        sum(v[-1] for v in accounts.values()),
        sha(directory / "manifest.json"),
    )


def restore(tag):
    manifest = read(BACKUP / tag / "manifest.json")
    controls = read(BACKUP / "services.json")
    assert controls["limits"] == LIMITS and controls["python"] == sha(BINARY)
    assert manifest["services"] == sha(BACKUP / "services.json")
    assert BOOT != manifest["boot"] == OLD
    assert command("systemctl", "is-active", "mihomo") == "active"
    for key in MODULES:
        spec = controls["services"][key]
        assert validate(key, spec["command"], spec["work"], spec["env"]) == spec["sha"]
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", name(key)]).returncode == 0:
            assert service(key) == spec
            continue
        if MODULES[key].startswith("sim."):
            for k in manifest["accounts"]:
                raw = STATE / "perp" / k / "paper.json"
                old = read(BACKUP / tag / "perp" / k / "paper.json")
                current = read(raw)
                assert current["model"] == old["model"] == sha(raw.with_name("model.json"))
                assert current["hours"][: len(old["hours"])] == old["hours"]
                assert current["trades"][: len(old["trades"])] == old["trades"]
        args = [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            "--unit=" + name(key),
            "--service-type=exec",
            "--working-directory=" + spec["work"],
        ]
        for opt in (
            "NoNewPrivileges=yes",
            "UMask=0077",
            "MemoryMax=1G",
            "TasksMax=96",
            "CPUQuota=200%",
            "Restart=on-failure",
            "RestartSec=15s",
        ):
            args.extend(["-p", opt])
        args.extend("--setenv=" + e for e in spec["env"])
        subprocess.run([*args, *spec["command"]], check=True)
        print("已启动", key)
        assert service(key) == spec


def verify(tag):
    expected = read(BACKUP / "services.json")
    assert {k: service(k) for k in MODULES} == expected["services"]
    checked = read(BACKUP / tag / "manifest.json")
    assert sha(BACKUP / "services.json") == checked["services"]
    for n in checked["accounts"]:
        d = Path("perp") / n / "paper.json"
        old = read(BACKUP / tag / d)
        actual = read(STATE / d)
        assert old["model"] == actual["model"] == sha((STATE / d).with_name("model.json"))
        assert (
            actual["first"] == old["first"]
            and actual["hours"][: len(old["hours"])] == old["hours"]
            and actual["trades"][: len(old["trades"])] == old["trades"]
        )
        assert not actual["invalid"] or old["invalid"]
    print("账户及模型一致", len(checked["accounts"]))
    for relpath in ("quotes.json", "perp/quotes.json"):
        data = read(STATE / relpath)
        age = time.time() - data["asof_ms"] / 1000
        print(relpath, data["asof_ms"], len(data["quotes"]), len(data["missing"]), round(age, 2))
        assert len(data["quotes"]) >= 20 and age < 60
    print("已核对服务", len(MODULES), BOOT)


if __name__ == "__main__":
    os.umask(0o077)
    assert Path.cwd() == BASE / "research" and os.getuid() == 1000
    step = sys.argv[1]
    if step in ("ready", "prepare"):
        assert BOOT == OLD
        mark()
        snapshot(step, step == "ready")
    elif step == "resume":
        restore(sys.argv[2])
    elif step == "verify":
        verify(sys.argv[2])
    else:
        raise ValueError(step)
