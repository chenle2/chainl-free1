import pytest

from sim.asset_sensitivity import FILES, NAMES, exclude_contract
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.basket import timestamp, utc


def sample(root, change):
    data = root / "iteration/without-lab"
    data.mkdir(parents=True)
    ref = {}
    months = []
    for i in range(1, 13):
        month = f"2026-{i:02}"
        symbols = [f"A{j}USDT" for j in range(20)]
        first = timestamp(month + "-01")
        months.append(dict(month=month, symbols=symbols, training=utc(first - 86400)))
        if i in (6, 7, 8):
            ref[utc(first)] = dict(input_end=utc(first - 86400), entrant=symbols[-1], old_rank=10)
    name = list(ref)[0]
    if change == "future":
        ref[name]["input_end"] = name
    if change == "included":
        months[4]["symbols"][2] = "LABUSDT"
    frozen(data / "changes.json", dict(asset="LABUSDT", months=ref))
    frozen(data / "checks.json", months)
    controls = []
    reports = []
    terms = []
    sections = ["2026-01-01", "2026-06-01", "2026-07-01", "2026-09-01", "2026-12-25"]
    for model, (family, rule) in NAMES.items():
        for cap in ("固定", "复投"):
            controls.append(
                dict(
                    family=family,
                    rule=rule,
                    cap=cap,
                    reset="年初",
                    estimate=2.0,
                    rate=2.0,
                    minute=2.0,
                    three=2.0,
                )
            )
            for lag in (0, 60, 180):
                annual = 0.0
                for k, (a, b) in enumerate(zip(sections, sections[1:])):
                    h = (timestamp(b) - timestamp(a)) // 3600
                    now = 2 if k == 0 else 1
                    terms.append(
                        [model, cap, lag, k, a, b, h, 2 * h, now * h, (now - 2) * h, (now - 2) * h, 0, 0, 0]
                    )
                    annual += h * now
                after = annual / 8592
                reports.append(
                    [
                        model,
                        cap,
                        lag,
                        2,
                        1.5,
                        2,
                        1,
                        after,
                        after - 2.0,
                        after - 1.5,
                        1,
                        2,
                        6,
                        40,
                        58,
                        0,
                        0,
                        0,
                        90,
                        "A",
                        "B",
                    ]
                )
    if change == "missing":
        reports[0][15] = 1
    if change == "cost":
        terms[0][11] = 1.0
    if change == "repeat":
        reports[1] = reports[0].copy()
    if change == "baseline":
        controls[1]["rate"] = 7
    write_csv(data / "yearless3-regimes.csv", range(14), terms)
    write_csv(data / "yearless3.csv", range(21), reports)
    files = {}
    for source in ("yearless3.csv", "yentry-year6.csv"):
        write_csv(root / source, range(2), [["样本", 34]])
        files[source] = digest(root / source)
    frozen(data / "yearless3-proof.json", dict(missing=0, source=files))
    frozen(root / "annual-assets.json", {n: digest(data / n) for n in FILES})
    return dict(rows=controls, hours=8592)


def test_monthly_retraining_and_net_effect(tmp_path):
    source = sample(tmp_path, "complete")
    scope = exclude_contract(tmp_path, source)
    assert scope["cases"] == 144 and len(scope["changes"]) == 3
    entry = source["rows"][0]["sensitivity"]["180"]
    assert entry["net"] == pytest.approx(1.0 + 151 / 358)
    assert entry["drawdown"] == 40 and len(entry["terms"]) == 4


@pytest.mark.parametrize("change", ["future", "included", "missing", "cost", "repeat", "baseline"])
def test_transfer_requires_reconciled_universe_and_costs(tmp_path, change):
    with pytest.raises(ValueError):
        exclude_contract(tmp_path, sample(tmp_path, change))
