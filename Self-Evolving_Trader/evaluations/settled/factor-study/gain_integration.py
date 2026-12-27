from __future__ import annotations
from sim.attribution import midpoint
from sim.group_ledger import read
from paired_live import verify_plan, trial as benchmark
from gain_proposal import suggestion, SPEC
from gain_trial import collect, trial, compare


def run():
    first = 1798336800
    terms = read(SPEC)["design"]
    profiles = verify_plan(first)
    stop = first + 21600
    _, tape, source = collect(stop)
    end = {}
    for k in range(13):
        measured = benchmark(k, first, stop, profiles, tape)
        end["sides-" + str(k)] = measured[0][3]
    number = 0
    adjusted = 0
    fees = 0.0
    for hour in (1, 2, 3, 4):
        known = first + 3600 * hour
        at = known + 3600
        _, earlier, _ = collect(known)
        entry = earlier[known][0]
        marks = {c: midpoint(data) for c, data in entry["before"].items()}
        rules = {c: quote["rules"] for c, quote in entry["entries"].items()}
        for k in range(13):
            key = "sides-" + str(k)
            item, coins, deals, _, _ = benchmark(k, first, known, profiles, earlier)
            lots = {a[1]: a[3] for a in deals}
            assert len(lots) == len(deals)
            predicted = suggestion(lots, {r[1]: r[2] for r in coins}, item[3], marks, rules)
            description = dict(books={key: dict(group="sides", index=k, **predicted)})
            data = (description, terms, {"sides": profiles}, tape, source, end, {})
            stats = []
            orders = {}
            for variant in range(6):
                row, slips, trajectory = trial(key, variant, stop, data, first, at)
                assert len(trajectory) == 1 + (stop - at) // 3600
                assert abs(row[16] - row[17] * 6) < 1.0e-6
                orders[variant] = slips
                stats.append(row)
                fees += sum(e[10] for e in slips)
                number += 1
            if predicted["eligible"]:
                result = compare(key, stats, orders, stop, at)
                assert result[-1] == 1
                adjusted += 1
            else:
                assert all(abs(row[16] - end[key]) < 1.0e-6 for row in stats)
    assert number == 312
    print("历史集成复核", number, adjusted, round(fees, 6))


if __name__ == "__main__":
    run()
