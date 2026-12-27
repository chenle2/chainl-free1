from pathlib import Path
from sim.group_ledger import read
from sim.regime_observation import digest
from weak_recurrence import SPEC, NOW, MEMBERS, SIGNAL

KEY = "dc966cffd5dde69e192f7db8acbdee2094c012ea79f6f22424b672831bcd54c4"


def verify():
    assert digest(SPEC) == KEY
    record = read(SPEC)
    assert (
        record["registered"] < NOW * 1000
        and record["at"] == NOW
        and record["models"] == MEMBERS
        and record["focus"] == SIGNAL
    )
    seen = []
    for key, sha in record["sources"].items():
        source = Path(key)
        if source.is_absolute():
            assert source.parts[-4:] == ("evaluations", "settled", "factor-study", "weak_recurrence.py")
            source = Path(*source.parts[-4:])
        assert digest(source) == sha, (source, sha)
        seen.append(source)
    assert len(set(seen)) == 11
    print(KEY, len(seen), record["registered"])
    return record


if __name__ == "__main__":
    verify()
