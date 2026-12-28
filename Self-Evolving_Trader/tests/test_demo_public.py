from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import httpx
import pytest
from sim.demo_preflight import Demo, ProbeError, PublicReadError, read_preflight


class ReadService(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        self.server.reads.append(path)
        if path == "/fapi/v1/time" and self.server.reads.count(path) > 1:
            data = b'{"serverTime":1798434900000}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.close_connection = True
        self.connection.close()

    def log_message(self, format, *args):
        pass


def test_public_read_retries_only_context_endpoints():
    with ThreadingHTTPServer(("127.0.0.1", 0), ReadService) as server:
        server.reads = []
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                response, started, ended = read_preflight(client, "/fapi/v1/time", {})
                assert 0 <= ended - started < 2500
                assert Demo.decode(response)["serverTime"] == 1798434900000
                assert server.reads == ["/fapi/v1/time"] * 2
                with pytest.raises(PublicReadError):
                    read_preflight(client, "/fapi/v1/exchangeInfo", {})
                with pytest.raises(ProbeError):
                    read_preflight(client, "/fapi/v1/order", {})
                assert server.reads == ["/fapi/v1/time"] * 2 + ["/fapi/v1/exchangeInfo"] * 2
        finally:
            server.shutdown()
            worker.join(2.0)
