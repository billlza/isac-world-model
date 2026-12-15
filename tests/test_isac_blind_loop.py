"""Reconcile archived aggregates. A passing check does not imply meeting the research targets."""

import json
from math import isclose
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "examples/isac_meeting/results/blind_loop/summary.json"
TRIAL = json.loads(FILE.read_text(encoding="utf-8"))
ARMS = TRIAL["arms"]
LOOP = ARMS["loop"]
WIDE, FIRST = TRIAL["tests_200"], TRIAL["k0_tests_200"]
WINDOWS = TRIAL["windows_per_tenant"]


def in_interval(value, interval):
    lo, hi = interval
    assert lo <= value <= hi


def test_paired_outages():
    assert TRIAL["split"] == "blind" and TRIAL["roads"] == 256
    assert TRIAL["users"] == 8 and TRIAL["frames_per_road"] == 12
    assert WIDE == TRIAL["roads"] * 4 * TRIAL["users"] == 8192
    assert FIRST == 73 * TRIAL["users"] == 584
    expected = {"guarded": (1223, 210, 3254), "I": (894, 233, 2611), "loop": (883, 221, 2551)}
    assert set(ARMS) == set(expected)
    for name, arm in ARMS.items():
        assert (arm["miss"], arm["k0_200_miss"], arm["all_miss"]) == expected[name]
        assert arm["k0_200_miss"] + arm["k1_11_200_miss"] == arm["miss"]
        assert arm["pct"] == 100 * arm["miss"] / WIDE
        in_interval(arm["pct"], (arm["lower_pct"], arm["upper_pct"]))
        causes = [arm[k] for k in ("deadline", "omitted", "air_fail", "quota")]
        assert min(causes) >= 0 and sum(causes) == arm["all_miss"]
    pairs = TRIAL["loop_minus"]
    assert set(pairs) == {"guarded", "I"}
    for ref, pair in pairs.items():
        for prefix, count, ci in (("", WIDE, "whole_200_95_pp"), ("k0_200_", FIRST, "k0_200_95_pp")):
            before = ARMS[ref][prefix + "miss"]
            saved, lost = pair[prefix + "saved"], pair[prefix + "lost"]
            assert 0 <= saved <= before and 0 <= lost <= count - before
            assert before - saved + lost == LOOP[prefix + "miss"]
            in_interval(100 * (lost - saved) / count, pair[ci])
    in_interval(0, pairs["I"]["whole_200_95_pp"])
    assert pairs["I"]["k0_200_95_pp"][1] < 0 < pairs["guarded"]["k0_200_95_pp"][0]


def test_clock_costs_and_tenants():
    assert TRIAL["deadline_ms"] == 50 and TRIAL["frame_ms"] == 100
    assert WINDOWS == (TRIAL["frames_per_road"] - 4 + 1) * TRIAL["roads"] == 2304
    frames = TRIAL["roads"] * TRIAL["frames_per_road"]
    for name, arm in ARMS.items():
        assert (arm["late"], arm["backup"]) == ((1, 2) if name == "I" else (0, 0))
        assert (arm["peak_ms"] > TRIAL["deadline_ms"]) == bool(arm["late"])
        assert arm["deadline"] == arm["late"] * TRIAL["users"]
        assert 0 <= arm["waste_bytes"] <= arm["total_bytes"]
        assert 0 < arm["bytes_200"] <= arm["total_bytes"]
        assert isclose(arm["reserved"], 8 * arm["total_bytes"] / (frames * TRIAL["frame_ms"] * 1000))
        assert 0 < arm["energy"] <= 4 and 0 < arm["energy_200"] <= 4
    for ref, pair in TRIAL["loop_minus"].items():
        old = ARMS[ref]
        in_interval(LOOP["energy"] - old["energy"], pair["energy_change_95"])
        in_interval(LOOP["reserved"] - old["reserved"], pair["reserved_change_95_mbps"])
        for tenant in ("A", "B"):
            assert 0 <= LOOP[tenant] < old[tenant] <= WINDOWS
            in_interval(100 * (LOOP[tenant] - old[tenant]) / WINDOWS, pair[tenant + "_95_pp"])
    assert (LOOP["A"], LOOP["B"]) == (5, 36)
    assert TRIAL["loop_minus"]["I"]["B_95_pp"][1] < 0
    assert ARMS["guarded"]["energy_200"] < LOOP["energy_200"] < ARMS["I"]["energy_200"]
    assert LOOP["bytes_200"] < ARMS["I"]["bytes_200"] < ARMS["guarded"]["bytes_200"]


def test_missed_targets():
    limit = (WIDE - 1) // 10
    assert TRIAL["max_miss_below_10"] == limit == 819
    assert TRIAL["extra_misses_above_target"] == LOOP["miss"] - limit == 64
    checks = {"wide_below_10": 10 * LOOP["miss"] < WIDE}
    for ref in ("guarded", "I"):
        old = ARMS[ref]
        checks[f"lower_first_200_vs_{ref}"] = LOOP["k0_200_miss"] < old["k0_200_miss"]
        checks[f"lower_all_200_vs_{ref}"] = LOOP["miss"] < old["miss"]
        checks[f"energy_not_higher_vs_{ref}"] = LOOP["energy"] <= old["energy"]
        checks[f"bytes_not_higher_vs_{ref}"] = LOOP["total_bytes"] <= old["total_bytes"]
        for tenant in ("A", "B"):
            checks[f"tenant_{tenant}_not_higher_vs_{ref}"] = LOOP[tenant] <= old[tenant]
    assert checks == TRIAL["checks"]
    assert {k for k, v in checks.items() if not v} == {
        "wide_below_10",
        "lower_first_200_vs_guarded",
        "energy_not_higher_vs_I",
        "bytes_not_higher_vs_I",
    }


def test_offline_teacher_and_live_student():
    model = TRIAL["first_frame_model"]
    assert (model["layers"], model["group"], model["passes"]) == (24, 4, 2)
    assert (model["teacher_parameters"], model["student_and_scorer_parameters"]) == (3001918500, 82695)
    assert model["training_roads"] * model["epochs"] == model["updates"] * model["batch"]
    assert model["updates"] == 84 and min(model["teacher_cpu_ms"]) > TRIAL["deadline_ms"]
    live = model["live"]
    assert live == {"eligible": 73, "scored": 70, "changed": 67}
    pred = model["predictions"]
    assert pred["pass1"]["log_mae"] < model["hold_mae"]
    for new, old in (("pass2", "pass1"), ("student", "pass2")):
        delta = model["mae_delta"][f"{new}_minus_{old}"]
        assert isclose(delta["mean"], pred[new]["log_mae"] - pred[old]["log_mae"], abs_tol=1e-7)
        in_interval(delta["mean"], delta["ci95"])
        assert delta["ci95"][1] < 0
    assert pred["pass1"]["hits"] == 365
    assert pred["pass2"]["hits"] == pred["student"]["hits"] == 364
    in_interval(0, model["student_minus_pass2_outage_95_pp"])
    masked_delta = 100 * (model["masked_hits"] - pred["student"]["hits"]) / FIRST
    in_interval(masked_delta, model["student_minus_masked_outage_95_pp"])
    in_interval(0, model["student_minus_masked_outage_95_pp"])


def test_separate_first_frame_extension():
    extra = TRIAL["extension"]
    assert extra["roads"] == 1024 and extra["eligible"] == 376
    assert extra["tests"] == extra["eligible"] * TRIAL["users"] == 3008
    assert extra["interstation_bytes"] == 0
    hits = extra["hits"]
    assert hits == {"original": 1879, "I_proxy": 1827, "loop_proxy": 1891, "expanded": 1899}
    intervals = extra["expanded_minus_outage_95_pp"]
    for ref in ("original", "I_proxy", "loop_proxy"):
        in_interval(100 * (hits[ref] - hits["expanded"]) / extra["tests"], intervals[ref])
    assert intervals["original"][1] < 0
    in_interval(0, intervals["loop_proxy"])
    assert 0 < extra["cost"]["expanded"]["energy"] < extra["cost"]["original"]["energy"]
    for cost in extra["cost"].values():
        assert cost["over50"] == 0 and 0 < cost["peak_ms"] <= TRIAL["deadline_ms"]
