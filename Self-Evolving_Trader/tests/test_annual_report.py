from copy import deepcopy

import pytest

from sim.annual_report import annual_report, LAYOUT
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest


def reference():
    results = []
    coverage = []
    pairs = []
    effects = []
    for family in range(4):
        for cap in ("固定", "复投") if family < 2 else ("固定",):
            for version in (0, 1):
                key = ["方法" + str(family), "调整" if version else "原规则", cap]
                gain = version * 0.2
                accumulated = 1.0 + gain
                results.append(
                    [
                        *key,
                        "年初" if family < 2 else "逐月",
                        8592,
                        6,
                        0.9,
                        accumulated,
                        accumulated,
                        accumulated - 0.2,
                        accumulated + 0.2,
                        accumulated - 0.05,
                        accumulated - 0.1,
                        6,
                        12.0,
                        10000.0,
                        accumulated,
                        0.25,
                        0.1,
                        accumulated + 0.35,
                    ]
                )
                for delay in (0, 60, 180):
                    pairs.append(
                        [*key, delay, gain, gain, gain - 0.05, gain + 0.05, 6 * version, 0.0, 0.0, gain]
                    )
                    if family < 2 and version:
                        effects.append(
                            [
                                key[0],
                                cap,
                                delay,
                                gain,
                                -0.15,
                                0.55,
                                -0.25,
                                0.65,
                                0.16,
                                0.12,
                                0.08,
                                177,
                                170,
                                "2026-01-01",
                                84.0,
                                -68.0,
                            ]
                        )
                    for i in range(6):
                        coverage.append([*key, i, delay, 900, 10, 7, 1, 1, 0, 1])
    waits = [
        [
            "标准",
            3,
            "2026-05",
            "2026-05-03T03:00:00Z",
            "TUSDT",
            80.0,
            180,
            "2026-05-03T03:03:33Z",
            33,
            0.2,
            200.0,
            5.0,
            70.0,
            "b" * 64,
            1,
            10,
            12,
        ]
    ]
    return dict(zip(LAYOUT, [results, coverage, pairs, effects, waits], strict=True))


def save(folder, data):
    for name, n in LAYOUT.items():
        write_csv(folder / name, list(range(n)), data[name])
    frozen(folder / "annual-verified.json", dict(sources={f: digest(folder / f) for f in LAYOUT}))


def test_report_uses_all_matched_controls_and_discloses_wait(tmp_path):
    source = reference()
    save(tmp_path, source)
    outcome = annual_report(tmp_path)
    assert (outcome["cases"], outcome["missing"], outcome["fills"]) == (216, 0, 2160)
    assert outcome["rows"][1]["matched"]["0"]["months"] == [-0.25, 0.65]
    assert outcome["counts"]["expired"] == 216
    assert outcome["supplement"][0]["wait"] == 33
    assert outcome["supplement"][0]["delta"] == 2.0
    with (tmp_path / "annual-binding.csv").open("a") as f:
        f.write("x")
    with pytest.raises(ValueError, match="变化"):
        annual_report(tmp_path)


@pytest.mark.parametrize(
    "filename,slot,number",
    [
        ("coverage", 10, 1),
        ("binding", 19, 3.0),
        ("pair", 4, 0.7),
        ("effect", 6, 9.0),
        ("wait", 8, 31),
        ("wait", 10, 20),
        ("binding", 11, float("inf")),
    ],
)
def test_annual_rejects_mismatched_settlement_even_with_new_digests(tmp_path, filename, slot, number):
    source = reference()
    source["annual-" + filename + ".csv"][0][slot] = number
    save(tmp_path, source)
    with pytest.raises(ValueError):
        annual_report(tmp_path)


def test_annual_requires_a_distinct_observation_for_every_offset_and_delay(tmp_path):
    source = reference()
    table = source["annual-coverage.csv"]
    table[1] = deepcopy(table[0])
    save(tmp_path, source)
    with pytest.raises(ValueError, match="用例重复"):
        annual_report(tmp_path)
