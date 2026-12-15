"""用 Python 单独复核 MATLAB 图的分母、得失和窗口。只读取合成实验汇总表。"""

import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def select(path, **filters):
    with (ROOT / (path + ".csv")).open(encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if all(row[key] == str(value) for key, value in filters.items())
        ]


def one(path, **filters):
    (row,) = select(path, **filters)
    return row


def check():
    if not __debug__:
        raise RuntimeError("Run without -O so all research checks are active")
    base = one("ledger/summary", experiment="normalized", split="primary", method="current_original")
    assert int(base["wide_miss"]) == 8309 and int(base["wide_trials"]) == 28672
    single = one("link_belief/summary", method="wide_shared")
    assert isclose(float(single["pct"]), 100 * int(single["miss"]) / 28672)
    for split, roads, misses in (("primary", 896, 4593), ("additional", 1024, 5268)):
        path = f"shared_delivery/{split}/"
        record = one(path + "summary", method="guarded")
        assert int(record["roads"]) == roads and int(record["miss"]) == misses
        assert sum(int(record[k]) for k in ("air", "quota", "late_loss")) == misses
        assert isclose(float(record["pct"]), 100 * misses / (32 * roads))
        assert int(record["late"]) == 0 and 0 < float(record["peak"]) <= 50
        print(split, misses, "/", 32 * roads, "peak_ms", record["peak"])
        if split == "additional":
            continue
        ref = dict(reference="current_original", method="guarded")
        users = select(path + "users", band=200, **ref)
        assert sorted(int(r["user"]) for r in users) == list(range(9))
        for key, metric in (("lost", "lost"), ("recovered", "regained")):
            assert sum(int(r[key]) for r in users if r["user"] != "0") == int(record[metric])
        assert int(base["wide_miss"]) + int(record["lost"]) - int(record["regained"]) == misses
        wide = select(path + "wide", method="guarded")
        assert sorted(int(r["user"]) for r in wide) == list(range(1, 9))
        assert sum(int(r["miss"]) for r in wide) == misses
        wins = select(path + "windows", **ref)
        assert sorted(r["tenant"] for r in wins) == ["A", "B"]
        for row in wins:
            assert int(row["original"]) + int(row["newly_failed"]) - int(row["regained"]) == int(row["new"])
            assert int(row["windows"]) == 9 * roads
            assert isclose(100 * int(row["new"]) / (9 * roads), float(record[row["tenant"]]))
        assert sum(int(r["newly_failed"]) for r in wins) == 94


if __name__ == "__main__":
    check()
