"""Verify published aggregate arithmetic, including failed goals. No training data needed."""

import json
from math import isclose, isfinite
from pathlib import Path

SUMMARY = Path(__file__).resolve().parents[1] / "examples/isac_meeting/results/hamilton_holdout/summary.json"
TRIAL = json.loads(SUMMARY.read_text(encoding="utf-8"))
ARMS = TRIAL["arms"]


def test_validation_metrics_and_model_size():
    data = TRIAL["validation"]
    assert data["parameters"] == 3_001_918_500 and data["best_epoch"] == data["epochs"] == 6
    before, after = data["before"], data["after"]
    keys = {"mae", "brier", "first_brier", "first_mae", "first_worst2", "first_odd", "first_even"}
    assert set(before) == set(after) == keys
    assert all(0 <= after[k] <= before[k] and isfinite(before[k]) for k in keys)
    assert after["first_mae"] < before["first_mae"]


def test_scopes_and_measured_costs():
    assert set(ARMS) == {"guarded", "pulse", "hamilton"}
    assert TRIAL["road_count"] == 256 and TRIAL["deadline_ms"] == 50
    frames = TRIAL["road_count"] * TRIAL["frames_per_road"]
    for arm in ARMS.values():
        assert arm["whole_200_tests"] == 8192 and arm["k0_200_tests"] == 704
        for field in ["miss", "tests"]:
            assert arm["whole_200_" + field] == arm["k0_200_" + field] + arm["k1_11_200_" + field]
        for stage in ["whole_200", "k0_200", "k1_11_200"]:
            miss, count = arm[stage + "_miss"], arm[stage + "_tests"]
            assert 0 <= miss <= count and isclose(100 * miss / count, arm[stage + "_pct"])
        for stage in ["whole_200", "k0_200"]:
            assert arm[stage + "_A_miss"] + arm[stage + "_B_miss"] == arm[stage + "_miss"]
        assert 0 <= arm["waste_bytes"] <= arm["total_bytes"]
        assert isclose(arm["reserved"], arm["total_bytes"] * 8 / (frames * TRIAL["frame_ms"] * 1000))
        assert 0 <= arm["backup"] <= frames and 0 <= arm["late"] <= frames
        assert all(0 <= arm[key] <= 2304 for key in ("A", "B"))


def test_changes_are_paired_and_uncertain():
    new, old = ARMS["hamilton"], ARMS["pulse"]
    d = TRIAL["hamilton_minus_pulse"]
    for stage in ("whole_200", "k0_200"):
        delta = new[stage + "_miss"] - old[stage + "_miss"]
        assert delta == d[stage + "_lost"] - d[stage + "_saved"]
        change = 100 * delta / new[stage + "_tests"]
        assert isclose(change, d[stage + "_change_pp"])
        low, high = d[stage + "_95_pp"]
        assert low <= change < 0 < high


def test_tradeoffs_and_failed_objectives_are_preserved():
    new, old, ref = ARMS["hamilton"], ARMS["pulse"], ARMS["guarded"]
    assert [ref["whole_200_miss"], old["whole_200_miss"], new["whole_200_miss"]] == [1304, 976, 971]
    assert new["whole_200_miss"] - (new["whole_200_tests"] - 1) // 10 == 152
    assert ref["k0_200_miss"] < new["k0_200_miss"] < old["k0_200_miss"]
    assert new["whole_200_A_miss"] - old["whole_200_A_miss"] == 7
    assert new["whole_200_B_miss"] - old["whole_200_B_miss"] == -12
    assert new["A"] == old["A"] and ref["B"] < new["B"] < old["B"]
    assert new["energy"] < ref["energy"] and new["energy_200"] > ref["energy_200"]
    assert new["total_bytes"] < old["total_bytes"] < ref["total_bytes"]
