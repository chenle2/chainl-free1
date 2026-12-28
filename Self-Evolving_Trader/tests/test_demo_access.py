from __future__ import annotations
import json
from base64 import b64decode
from urllib.parse import unquote
import secrets
import subprocess
import pytest
from sim.demo_preflight import DEMO, TEST, ProbeError, settings, signed_request


def create_pair(root):
    private = root / "demo.pem"
    public = root / "demo.pub"
    subprocess.run(
        [
            "/usr/bin/openssl",
            "genpkey",
            "-algorithm",
            "RSA",
            "-pkeyopt",
            "rsa_keygen_bits:2048",
            "-out",
            str(private),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    private.chmod(0o600)
    subprocess.run(
        ["/usr/bin/openssl", "pkey", "-in", str(private), "-pubout", "-out", str(public)],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    path = private.with_suffix(".json")
    path.write_text(json.dumps(dict(origin=DEMO, algorithm="RSA", KEY=secrets.token_hex(32))))
    path.chmod(0o600)
    return path, private, public


def test_demo_signature_and_permissions(tmp_path):
    config, private, public = create_pair(tmp_path)
    session = settings(config, ("KEY", "SECRET"))
    assert session.key not in repr(session) and str(private) not in repr(session)
    signature = tmp_path / "detached.bin"
    for method, endpoint in [("POST", TEST), ("GET", "/fapi/v1/accountConfig")]:
        query = signed_request(session, method, endpoint, {"symbol": "AKEUSDT"}, 1798430400000)
        data, token = query.split("&signature=")
        assert not set("+/=").intersection(token) and session.key not in query
        assert data == "symbol=AKEUSDT&recvWindow=5000&timestamp=1798430400000"
        signature.write_bytes(b64decode(unquote(token), validate=True))
        result = subprocess.run(
            ["/usr/bin/openssl", "dgst", "-sha256", "-verify", str(public), "-signature", str(signature)],
            input=data.encode(),
            capture_output=True,
        )
        assert result.returncode == 0
    with pytest.raises(ProbeError):
        signed_request(session, "POST", "/fapi/v1/order", {}, 1)
    private.chmod(0o644)
    with pytest.raises(ProbeError):
        signed_request(session, "POST", TEST, {}, 1)
    private.chmod(0o600)
    config.chmod(0o644)
    with pytest.raises(ProbeError):
        settings(config, ("KEY", "SECRET"))


def test_demo_isolated_origin(tmp_path):
    config, private, _ = create_pair(tmp_path)
    raw = json.loads(config.read_text())
    config.write_text(json.dumps(dict(raw, origin="https://example.org")))
    with pytest.raises(ProbeError):
        settings(config, ("KEY", "SECRET"))
    config.write_text(json.dumps(raw))
    private.rename(tmp_path / "old.pem")
    private.symlink_to(tmp_path / "old.pem")
    with pytest.raises(ProbeError):
        settings(config, ("KEY", "SECRET"))
