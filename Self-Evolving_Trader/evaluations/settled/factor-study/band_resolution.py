from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from sim.rate_audit import write_csv
from minute_store import OUT


def main():
    terms = defaultdict(list)
    joint = defaultdict(list)
    observed = {}
    anomalies = {}
    for folder in sorted(Path("evaluations").rglob("depth-check")):
        if folder.parent.name.startswith(("yearblend", "week2025", "week2026")):
            continue
        for file in sorted(folder.glob("*.json")):
            if file.stem[-10:-6] not in ("2024", "2026"):
                continue
            data = json.loads(file.read_text())
            for record in data["orders"]:
                for key_lag, side in record.get("bands", {}).items():
                    if not side["asks"] or not side["bids"]:
                        continue
                    lowest = min(a["px"] for a in side["asks"])
                    highest = max(a["px"] for a in side["bids"])
                    if highest > lowest + 1e-9:
                        case = (record["symbol"], record["time"], int(key_lag))
                        anomalies[case] = [
                            *case,
                            side["bids"][0]["stamp"],
                            highest,
                            lowest,
                            record["reference"],
                            data["sha256"],
                        ]
                if not record["time"].endswith(":00:00Z"):
                    continue
                sides = record.get("bands", {}).get("0")
                if not sides:
                    continue
                key = record["symbol"], record["time"]
                marker = record["time"][:7]
                if key in observed:
                    assert observed[key] == data["sha256"]
                    continue
                observed[key] = data["sha256"]
                buy = {r["band"]: r for r in sides["asks"]}
                sell = {r["band"]: r for r in sides["bids"]}
                paired = {}
                for width in (0.2, 1.0):
                    if width not in buy or width not in sell:
                        continue
                    ask, bid = buy[width], sell[width]
                    assert ask["stamp"] == bid["stamp"]
                    if min(ask["quantity"] * ask["px"], bid["quantity"] * bid["px"]) < 2500.0:
                        continue
                    avg = (ask["px"] + bid["px"]) / 2.0
                    spread = (ask["px"] - bid["px"]) / avg / 2 * 1.0e4
                    if (key[0], key[1], 0) in anomalies:
                        continue
                    if not spread >= -1e-8:
                        raise ValueError(key)
                    terms[marker, width].append(spread)
                    paired[width] = (ask, bid, avg)
                if len(paired) == 2:
                    (a, b, mid), (above, below, _) = paired[0.2], paired[1.0]
                    assert a["stamp"] == above["stamp"]
                    add_buy = (above["px"] - a["px"]) / mid * 1.0e4
                    add_sell = (b["px"] - below["px"]) / mid * 1.0e4
                    joint[marker].append([add_buy, add_sell, (add_buy + add_sell) / 2.0])
    print("异常", len(anomalies), list(anomalies.values())[:1])
    write_csv(
        OUT / "crossed.csv",
        ["合约", "时点", "延迟", "档案时点", "买侧最高均价", "卖侧最低均价", "小时参考价", "档案摘要"],
        [anomalies[k] for k in sorted(anomalies)],
    )
    summary = []
    for length in (4, 7):
        for label in sorted(set(m[:length] for m, b in terms)):
            for width in (0.2, 1.0):
                vals = [
                    v
                    for (month, w), arr in terms.items()
                    if w == width and month[:length] == label
                    for v in arr
                ]
                if not vals:
                    continue
                summary.append([label, width, len(vals), np.mean(vals), *np.quantile(vals, [0.1, 0.5, 0.9])])
                if length == 4:
                    print(summary[-1])
    pairs = []
    for length in (4, 7):
        for label in sorted(set(m[:length] for m in joint)):
            sample = np.array([row for m, arr in joint.items() if m[:length] == label for row in arr])
            pairs.append(
                [label, len(sample), *np.mean(sample, axis=0), *np.quantile(sample[:, 2], [0.1, 0.5, 0.9])]
            )
            if length == 4:
                print(pairs[-1])
    write_csv(
        OUT / "depth-precision.csv",
        ["期间", "深度百分比", "同点双侧覆盖时点", "半价差均值", "十分位", "中位数", "九十分位"],
        summary,
    )
    write_csv(
        OUT / "same-depth.csv",
        [
            "期间",
            "同时有两档",
            "平均额外买入成本基点",
            "平均额外卖出成本基点",
            "两侧平均基点",
            "十分位",
            "中位数",
            "九十分位",
        ],
        pairs,
    )


if __name__ == "__main__":
    main()
