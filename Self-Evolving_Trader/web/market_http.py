from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from threading import Lock
import time

import httpx


@dataclass(eq=False)
class Session:
    transport: httpx.Client
    opened: float
    active: int


class MarketClient:
    def __init__(self, timeout, trust_env, proxy, maximum_age, limits):
        if maximum_age <= 0:
            raise ValueError("连接池持续时间必须为正数")
        self.timeout = timeout
        self.trust_env = trust_env
        self.proxy = proxy
        self.maximum_age = maximum_age
        self.limits = limits
        self._session: Session | None = None
        self._lock = Lock()

    @staticmethod
    def _close_old(previous):
        if previous is not None and previous.active == 0:
            previous.transport.close()

    @contextmanager
    def _checkout(self):
        with self._lock:
            current = self._session
            if current is None or time.monotonic() - current.opened >= self.maximum_age:
                client = httpx.Client(
                    timeout=self.timeout, trust_env=self.trust_env, proxy=self.proxy, limits=self.limits
                )
                self._session = Session(client, time.monotonic(), 0)
                self._close_old(current)
            selected = self._session
            selected.active += 1
        try:
            yield selected
        finally:
            with self._lock:
                selected.active -= 1
                if selected is not self._session:
                    self._close_old(selected)

    def get(self, url, params):
        for attempt in range(2):
            with self._checkout() as session:
                try:
                    return session.transport.get(url, params=params)
                except httpx.PoolTimeout:
                    # 等待在途请求结束后再关闭旧池，避免中断同期盘口采集。
                    with self._lock:
                        if session is self._session:
                            self._session = None
                    if attempt:
                        raise
                    logging.getLogger(__name__).warning("行情连接池超时，改用新连接池重试一次")
        raise RuntimeError("行情请求没有获得响应")

    def close(self):
        with self._lock:
            old = self._session
            self._session = None
            self._close_old(old)
