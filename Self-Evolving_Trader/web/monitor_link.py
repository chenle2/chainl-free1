from __future__ import annotations

import argparse
from datetime import datetime, timezone
import re
import signal
import socket
import subprocess
from threading import Event
import time


def arguments(host, port, remote):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
        raise ValueError("SSH 主机名无效")
    if not 1024 <= port <= 65535 or not 1 <= remote <= 65535:
        raise ValueError("监控端口无效")
    return [
        "ssh",
        "-NTn",
        "-S",
        "none",
        "-o",
        "ControlMaster=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"127.0.0.1:{port}:127.0.0.1:{remote}",
        host,
    ]


def record(*values):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *values, flush=True)


def serve(host, port, remote, maximum_delay):
    command = arguments(host, port, remote)
    if maximum_delay < 1:
        raise ValueError("最大重试间隔必须为正")
    stopping = Event()
    link = None

    def stop(signum, frame):
        stopping.set()
        if link is not None and link.poll() is None:
            link.terminate()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    delay = 1
    while not stopping.is_set():
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        start = time.monotonic()
        link = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        with link:
            record("连接", host, port, link.pid)
            if stopping.is_set():
                link.terminate()
            status = link.wait()
        if stopping.is_set():
            return
        if time.monotonic() - start >= 60:
            delay = 1
        record("连接已断开", status, "等待秒数", delay)
        stopping.wait(delay)
        delay = min(maximum_delay, 2 * delay)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--host", default="cl-pve")
    cli.add_argument("--port", default=18777, type=int)
    cli.add_argument("--remote", default=8777, type=int)
    cli.add_argument("--maximum-delay", default=30, type=int)
    args = cli.parse_args()
    serve(args.host, args.port, args.remote, args.maximum_delay)


if __name__ == "__main__":
    main()
