"""Validate the fixed-size study's published aggregates, including regressions."""

import json
from math import isclose, isfinite
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "examples/isac_meeting/results/relay_holdout/summary.json"
STUDY = json.loads(PATH.read_text(encoding="utf-8"))
ARMS = STUDY["arms"]
OLD, NEW = ARMS["hamilton"], ARMS["relay"]
PAIR = STUDY["relay_minus_hamilton"]


def test_matched_population_and_accounting():
    assert set(ARMS) == {"guarded", "hamilton", "relay"}
    assert STUDY["road_count"] == 256 and STUDY["first_frame_student_parameters"] == 82_695
    assert STUDY["tenant_window_thresholds_mbps"] == [1440, 1920]
    assert STUDY["floor_bps_hz"] == 1.5 and STUDY["deadline_ms"] == 50
    frames = STUDY["road_count"] * STUDY["frames_per_road"]
    wide = STUDY["road_count"] * STUDY["wide_frames_per_road"]
    for a in ARMS.values():
        assert a["whole_200_tests"] == wide * STUDY["users"] == 8192
        assert a["all_tests"] == frames * STUDY["users"] == 24576
        assert a["k0_200_tests"] == 720 and a["k0_200_total_bytes"] == 0
        for key in ("tests", "miss"):
            assert a["whole_200_" + key] == a["k0_200_" + key] + a["k1_11_200_" + key]
        for name in ("k0_200", "k1_11_200", "whole_200", "all"):
            misses, size = a[name + "_miss"], a[name + "_tests"]
            assert 0 <= misses <= size and isclose(100 * misses / size, a[name + "_pct"])
            if name != "k1_11_200":
                assert a[name + "_A_miss"] + a[name + "_B_miss"] == misses
        assert a["k0_200_miss"] == a["k0_200_omitted"] + a["k0_200_air_fail"]
        assert a["k1_11_200_miss"] == sum(a["k1_11_200_" + k] for k in ("omitted", "air_fail", "quota"))
        assert 0 <= a["waste_bytes"] <= a["total_bytes"]
        for count, cost, rate in [(frames, "total_bytes", "reserved"), (wide, "bytes_200", "reserved_200")]:
            assert isclose(a[rate], a[cost] * 8 / (count * STUDY["frame_ms"] * 1000))
        assert isclose(a["energy"], sum(a["energy_" + k] for k in ("50", "100", "200")) / 3)
        assert 0 <= a["backup"] <= frames and a["late"] == 0
        for stage in ("first200_ms", "all_ms"):
            ms = [a[stage][k] for k in ("p50", "p95", "p99", "max")]
            assert all(isfinite(x) for x in ms) and 0 < ms[0] <= ms[1] <= ms[2] <= ms[3] <= 50


def test_paired_outage_and_tenant_changes():
    windows = STUDY["road_count"] * (STUDY["frames_per_road"] - STUDY["window_length"] + 1)
    assert windows == 2304
    for name in ("k0_200", "k1_11_200", "whole_200", "A", "B"):
        key = name if name in ("A", "B") else name + "_miss"
        size = windows if key == name else NEW[name + "_tests"]
        delta = NEW[key] - OLD[key]
        assert 0 <= NEW[key] <= size
        assert delta == PAIR[name + "_lost"] - PAIR[name + "_saved"]
        assert isclose(100 * delta / size, PAIR[name + "_change_pp"])
        lo, hi = PAIR[name + "_95_pp"]
        assert lo <= 100 * delta / size <= hi
        if name in ("k0_200", "whole_200"):
            assert lo <= 0 <= hi
    assert (PAIR["k0_200_saved"], PAIR["k0_200_lost"]) == (21, 17)
    assert NEW["k1_11_200_miss"] - OLD["k1_11_200_miss"] == 16
    assert [a["whole_200_miss"] for a in (ARMS["guarded"], OLD, NEW)] == [1281, 1008, 1020]


def test_no_hidden_cost_or_service_tradeoffs():
    for metric in ("energy", "energy_200", "reserved", "reserved_200"):
        change = NEW[metric] - OLD[metric]
        lo, hi = PAIR[metric + "_95"]
        assert isclose(change, PAIR[metric + "_change"])
        assert lo <= change <= hi < 0 and NEW[metric] < ARMS["guarded"][metric]
    for metric in ("energy_50", "energy_100"):
        assert NEW[metric] > OLD[metric]
    assert NEW["mean_min_user_mbps"] < OLD["mean_min_user_mbps"]
    assert NEW["total"] < OLD["total"]
    assert (NEW["A"], NEW["B"]) == (6, 52)
    assert NEW["A"] > OLD["A"] and NEW["B"] < OLD["B"]


def test_joint_goal_is_not_a_single_score():
    limit = (NEW["whole_200_tests"] - 1) // 10
    assert NEW["whole_200_miss"] - limit == 201
    gates = [
        NEW["whole_200_miss"] <= limit,
        NEW["k0_200_miss"] < OLD["k0_200_miss"],
        all(NEW[k] <= OLD[k] for k in ("A", "B", "whole_200_A_miss", "whole_200_B_miss")),
        all(NEW[k] <= OLD[k] for k in ("energy", "energy_200", "total_bytes", "bytes_200")),
        NEW["mean_min_user_mbps"] >= OLD["mean_min_user_mbps"],
    ]
    assert gates == [False, True, False, True, False]
    assert STUDY["joint_objective_met"] is all(gates)
