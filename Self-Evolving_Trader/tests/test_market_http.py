from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
import time

import httpx
import pytest

from web.market_http import MarketClient


@contextmanager
def feed():
    started = Event()
    release = Event()

    class Market(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/pending":
                started.set()
                release.wait(timeout=5)
            payload = self.path.encode("ascii")
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    service = ThreadingHTTPServer(("127.0.0.1", 0), Market)
    listener = Thread(target=service.serve_forever, daemon=True)
    listener.start()
    try:
        yield f"http://127.0.0.1:{service.server_port}", started, release
    finally:
        release.set()
        service.shutdown()
        service.server_close()
        listener.join(2)


def session(age):
    return MarketClient(
        httpx.Timeout(6, pool=0.15),
        False,
        None,
        age,
        httpx.Limits(max_connections=1, max_keepalive_connections=1),
    )


def test_real_concurrent_pool_timeout_releases_old_pool_only_when_finished():
    with feed() as (base, started, release), ThreadPoolExecutor(2) as workers:
        client = session(60)
        try:
            pending = workers.submit(client.get, base + "/pending", {})
            assert started.wait(timeout=2)
            old = client._session
            assert old.active == 1
            next_response = client.get(base + "/current", {"tick": 1})
            assert next_response.status_code == 200 and next_response.text == "/current?tick=1"
            assert not old.transport.is_closed and client._session is not old
            release.set()
            assert pending.result(timeout=2).text == "/pending"
            assert old.transport.is_closed
            assert client.get(base + "/current", {}).is_success
        finally:
            release.set()
            client.close()


def test_expired_session_can_be_replaced_before_the_next_request():
    with feed() as (base, _, release):
        client = session(0.04)
        try:
            assert client.get(base + "/a", {}).text == "/a"
            previous = client._session
            time.sleep(0.06)
            assert client.get(base + "/b", {}).text == "/b"
            assert previous.transport.is_closed and client._session is not previous
            cached = client._session
            client.close()
            assert cached.transport.is_closed
        finally:
            release.set()
            client.close()


def test_negative_age_is_rejected():
    with pytest.raises(ValueError):
        session(-2)
