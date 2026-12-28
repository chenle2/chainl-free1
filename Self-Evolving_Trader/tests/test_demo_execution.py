from dataclasses import replace
from decimal import Decimal
import pytest
from sim.demo_preflight import ProbeError
from sim.demo_execution import (
    confirmed,
    verify_action,
    locked,
    Evidence,
    LEVERAGE,
    PROTECT,
    MARGIN,
    ORDER,
    round_units,
)


def test_scoped_permissions_and_pending_journal(tmp_path):
    terms = confirmed()
    token = "cp80-1798434900-a-o0"
    entry = dict(
        symbol="AKEUSDT",
        side="BUY",
        positionSide="BOTH",
        type="LIMIT",
        timeInForce="IOC",
        quantity="16000",
        price="0.00035",
        newOrderRespType="RESULT",
        newClientOrderId=token,
    )
    protect = dict(
        symbol="AKEUSDT",
        side="SELL",
        positionSide="BOTH",
        type="STOP_MARKET",
        algoType="CONDITIONAL",
        workingType="MARK_PRICE",
        quantity="16000",
        triggerPrice=".000329",
        reduceOnly="true",
        clientAlgoId="cp80-1798434900-a-s0",
    )
    for path, params in [
        (ORDER, entry),
        (LEVERAGE, dict(symbol="ENAUSDT", leverage=1)),
        (MARGIN, dict(symbol="ENAUSDT", marginType="ISOLATED")),
        (PROTECT, protect),
    ]:
        verify_action("POST", path, params, terms, terms.finish - 100)
    for path, params in [
        (ORDER, dict(entry, quantity="20000")),
        (ORDER, dict(entry, symbol="BTCUSDT")),
        (ORDER, dict(entry, type="MARKET")),
        (ORDER, dict(entry, timeInForce="GTC")),
        (PROTECT, dict(protect, workingType="CONTRACT_PRICE")),
        (PROTECT, dict(protect, reduceOnly="false")),
        (LEVERAGE, dict(symbol="ENAUSDT", leverage=2)),
        (MARGIN, dict(symbol="ENAUSDT", marginType="CROSSED")),
        ("https://invalid.test", entry),
    ]:
        with pytest.raises(ProbeError):
            verify_action("POST", path, params, terms, terms.finish - 100)
    with pytest.raises(ProbeError):
        verify_action("POST", ORDER, entry, terms, terms.finish)
    with pytest.raises(ProbeError):
        verify_action("POST", ORDER, entry, replace(terms, total=Decimal(20)), terms.finish - 100)
    with pytest.raises(ProbeError):
        verify_action("DELETE", PROTECT, {"clientAlgoId": "other"}, terms, terms.finish)
    with locked(tmp_path / "orders"):
        book = Evidence(tmp_path / "orders")
        book.write("入场意向", tag="test")
        book.write("发出", request=token)
        assert book.sent(token) and book.pending() == {token}
        with pytest.raises(BlockingIOError):
            with locked(tmp_path / "orders"):
                raise AssertionError
    with locked(tmp_path / "orders"):
        other = Evidence(tmp_path / "orders")
        assert other.active() == ["test"] and other.pending() == {token}
        other.write("复核已生效", request=token)
        other.write("已结算", tag="test")
        assert not other.pending() and not other.active()
    assert round_units(Decimal("11.884"), Decimal(".01"), False) == Decimal("11.88")


def test_demo_book_and_amount_guard(tmp_path):
    from sim.demo_roundtrip import verify_quote, stop_at, reserve, token
    from sim.demo_execution import client_id

    stamp = 1798434900050
    quote = dict(
        symbol="ENAUSDT", bidPrice="0.1234", askPrice="0.1236", askQty="800", bidQty="790", time=stamp
    )
    mark = dict(symbol="ENAUSDT", markPrice="0.1235", time=stamp)
    assert verify_quote(quote, mark, "BUY", "ENAUSDT", stamp + 1) == (
        Decimal("0.1236"),
        Decimal("0.1235"),
        Decimal(800),
    )
    for book in [
        dict(quote, time=stamp - 3000),
        dict(quote, askPrice="0.13"),
        dict(quote, bidPrice="0.124"),
        dict(quote, symbol="BTCUSDT"),
    ]:
        with pytest.raises(ProbeError):
            verify_quote(book, mark, "BUY", "ENAUSDT", stamp + 1)
    value = Decimal("0.1236")
    tick = Decimal(".0001")
    assert stop_at("BUY", value, tick) == Decimal(".1162")
    assert stop_at("SELL", value, tick) == Decimal(".1310")
    assert reserve("BUY", Decimal(43), value, tick) < confirmed().daily / 2
    assert client_id(token(1798434900, "ENAUSDT") + "-s0")
    assert not client_id("foreign")


def test_exchange_receipts_and_protective_price():
    from sim.demo_roundtrip import receipt_price, stop_at

    amount = {"status": "FILLED", "side": "BUY", "executedQty": "43", "price": "0.1239000"}
    tick = Decimal(".0001")
    assert receipt_price(amount, tick) == 0
    ref = Decimal(".1238")
    for extra in (
        {"cumQuote": "5.3234000"},
        {"avgPrice": "0.1238000"},
        {"cumQuote": "5.3234000", "avgPrice": "0.1238000"},
    ):
        current = receipt_price(dict(amount, **extra), tick)
        assert current == ref
        assert stop_at("BUY", current, tick) == Decimal(".1164")
    with pytest.raises(ProbeError):
        receipt_price(dict(amount, cumQuote="5.3234000", avgPrice="0.125"), tick)
    with pytest.raises(ProbeError):
        receipt_price(dict(amount, executedQty="0"), tick)


def test_ledger_read_and_protection_gate(tmp_path):
    from sim.demo_trial import registered, holdings
    from sim.demo_roundtrip import PROBE, RECHECK, token
    from sim.demo_execution import Exchange
    from sim.demo_preflight import Demo, DemoRsa
    import subprocess

    private = tmp_path / "unit.pem"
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
    with Demo(None) as client, locked(tmp_path / "journal"):
        journal = Evidence(tmp_path / "journal")
        desk = Exchange(client, DemoRsa("x" * 36, private), confirmed(), journal)
        with pytest.raises(ProbeError):
            registered(desk)
        journal.write(
            "已结算", tag=token(PROBE, "ENAUSDT"), net="-.01", reason="保护异常主动退出", fills=[{}, {}]
        )
        with pytest.raises(ProbeError):
            registered(desk)
        journal.write("已结算", tag=token(RECHECK, "ENAUSDT"), net="-.01", reason="往返检查", fills=[{}, {}])
        registered(desk)
        assert holdings(desk) == []
        tag = token(confirmed().windows[0], "AKEUSDT")
        journal.write("入场意向", tag=tag)
        with pytest.raises(ProbeError):
            holdings(desk)
        journal.write(
            "持仓保护", tag=tag, name="AKEUSDT", quantity="15000", price=".00035", stop=".000371", side="SELL"
        )
        [r] = holdings(desk)
        assert r.name == "AKEUSDT" and r.side == "SELL" and r.stop == Decimal(".000371")
        journal.write("发出", request=tag + "-x0")
        with pytest.raises(ProbeError):
            registered(desk)
        journal.write("复核已生效", request=tag + "-x0")
        journal.write("已结算", tag=tag, net="0", reason="到期", fills=[])
        assert not holdings(desk)
        journal.write("停止新增", reason="日损停止")
        with pytest.raises(ProbeError):
            registered(desk)
