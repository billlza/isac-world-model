"""Check published Pulse aggregates without equating a valid report with hitting its targets."""

import json
from math import isclose, isfinite
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "examples/isac_meeting/results/blind_pulse/summary.json"
SCOPES = ("all", "wide", "first", "later")
REFS = ("guarded", "loop")
CAUSES = ("deadline", "omitted", "air_fail", "quota")
COUNTS = ("tests", "miss", *CAUSES, "late", "backup", "zero", "total_bytes", "waste_bytes")


@pytest.fixture(scope="module")
def trial():
    return json.loads(FILE.read_text(encoding="utf-8"))


def test_denominators_and_causes(trial):
    assert trial["split"] == "blind" and trial["roads"] == 256
    assert trial["users"] == 8 and trial["frames_per_road"] == 12
    arms = trial["arms"]
    assert set(arms) == {*REFS, "pulse"}
    first = arms["pulse"]["first"]["tests"]
    assert first % 8 == 0 and 0 <= first <= 8 * trial["roads"]
    for arm in arms.values():
        assert arm["first"]["tests"] == first
        assert arm["wide"]["tests"] == 8192 and arm["all"]["tests"] == 24576
        for k in COUNTS:
            assert arm["first"][k] + arm["later"][k] == arm["wide"][k] <= arm["all"][k]
        for scope in SCOPES:
            row = arm[scope]
            assert all(type(row[k]) is int and row[k] >= 0 for k in COUNTS)
            assert sum(row[k] for k in CAUSES) == row["miss"] <= row["tests"]
            assert row["zero"] <= row["miss"] - row["deadline"]
            assert row["deadline"] == row["late"] * trial["users"]
            assert row["backup"] * trial["users"] <= row["tests"]
            if row["tests"]:
                assert isclose(row["pct"], 100 * row["miss"] / row["tests"])
                assert 0 <= row["lower_pct"] <= row["pct"] <= row["upper_pct"] <= 100
            else:
                assert scope == "first"
                assert row["pct"] is row["lower_pct"] is row["upper_pct"] is None


def test_billed_resources_and_clock(trial):
    assert trial["frame_ms"] == 100 and trial["deadline_ms"] == 50
    for arm in trial["arms"].values():
        whole, wide = arm["all"], arm["wide"]
        assert whole["total_bytes"] == arm["granted_bytes"] + whole["waste_bytes"]
        assert whole["energy"] <= arm["offered"] + 1e-10 <= 4 + 1e-9
        assert 0 <= arm["weak"] <= whole["total"] / trial["users"]
        for scope in SCOPES:
            row = arm[scope]
            frames = row["tests"] // trial["users"]
            assert 0 <= row["waste_bytes"] <= row["total_bytes"]
            if not frames:
                assert row["total_bytes"] == 0
                assert row["energy"] is row["reserved"] is row["total"] is row["peak_ms"] is None
                continue
            assert 0 <= row["energy"] <= 4 + 1e-9 and 0 <= row["total"] < float("inf")
            assert isclose(row["reserved"], 8 * row["total_bytes"] / (frames * trial["frame_ms"] * 1000))
            assert isfinite(row["peak_ms"]) and row["peak_ms"] > 0
            assert (row["peak_ms"] > trial["deadline_ms"]) == bool(row["late"])
        for k in ("energy", "reserved", "total"):
            weighted = sum(arm[s][k] * arm[s]["tests"] for s in ("first", "later") if arm[s]["tests"])
            assert isclose(weighted / wide["tests"], wide[k], abs_tol=1e-10)


def reconcile(before, after, count, pair):
    saved, lost = pair["saved"], pair["lost"]
    assert type(saved) is type(lost) is int
    assert 0 <= saved <= before and 0 <= lost <= count - before
    assert before - saved + lost == after


def test_paired_service_and_budget_intervals(trial):
    pulse = trial["arms"]["pulse"]
    assert set(trial["pulse_minus"]) == set(REFS)
    for ref, pair in trial["pulse_minus"].items():
        old = trial["arms"][ref]
        for k in ("saved", "lost"):
            assert pair["first"][k] + pair["later"][k] == pair["wide"][k] <= pair["all"][k]
        for scope in SCOPES:
            before, after = old[scope], pulse[scope]
            reconcile(before["miss"], after["miss"], after["tests"], pair[scope])
            for k in ("pct", "energy", "reserved", "total"):
                estimate, lo, hi = pair[scope][k]
                if not after["tests"]:
                    assert estimate is lo is hi is None
                    continue
                assert isclose(estimate, after[k] - before[k], abs_tol=1e-9)
                assert isfinite(lo) and isfinite(hi) and lo <= estimate <= hi


def test_tenant_windows(trial):
    windows = trial["windows_per_tenant"]
    assert windows == (trial["frames_per_road"] - 4 + 1) * trial["roads"] == 2304
    pulse = trial["arms"]["pulse"]
    for ref, pair in trial["pulse_minus"].items():
        old = trial["arms"][ref]
        for tenant in "AB":
            for arm in (old, pulse):
                assert type(arm[tenant]) is int and 0 <= arm[tenant] <= windows
            lo, hi = pair[tenant + "_95_pp"]
            assert -100 <= lo <= 100 * (pulse[tenant] - old[tenant]) / windows <= hi <= 100
        events = {"saved": pair["windows_saved"], "lost": pair["windows_lost"]}
        reconcile(old["A"] + old["B"], pulse["A"] + pulse["B"], 2 * windows, events)


def test_observed_goals_including_misses(trial):
    pulse = trial["arms"]["pulse"]
    wide = pulse["wide"]
    limit = (wide["tests"] - 1) // 10
    assert trial["max_miss_below_10"] == limit == 819
    assert trial["extra_misses_above_target"] == max(0, wide["miss"] - limit)
    checks = {"wide_below_10": 10 * wide["miss"] < wide["tests"]}
    for ref in REFS:
        old = trial["arms"][ref]
        first = pulse["first"]
        checks[f"lower_first_200_vs_{ref}"] = first["miss"] < old["first"]["miss"] if first["tests"] else None
        checks[f"lower_all_200_vs_{ref}"] = wide["miss"] < old["wide"]["miss"]
        checks[f"energy_not_higher_vs_{ref}"] = pulse["all"]["energy"] <= old["all"]["energy"]
        checks[f"bytes_not_higher_vs_{ref}"] = pulse["all"]["total_bytes"] <= old["all"]["total_bytes"]
        for tenant in "AB":
            checks[f"tenant_{tenant}_not_higher_vs_{ref}"] = pulse[tenant] <= old[tenant]
    assert checks == trial["checks"]
    assert sorted(trial["missed_targets"]) == sorted(k for k, value in checks.items() if value is False)


def test_independent_cold_start(trial):
    extra = trial["cold_start"]
    assert extra["source"] == 2048
    n = extra["eligible"]
    assert extra["tests"] == 8 * n and 0 < n <= extra["source"]
    assert extra["interstation_bytes"] == 0
    for arm in extra["arms"].values():
        assert arm["miss"] == arm["A"] + arm["B"]
        assert 0 <= min(arm["A"], arm["B"]) <= max(arm["A"], arm["B"]) <= 4 * n
        assert 0 <= arm["skipped"] <= n and 0 <= arm["over50"] <= n
        assert isclose(arm["pct"]["mean"], 100 * arm["miss"] / (8 * n))
        assert 0 < arm["energy"]["mean"] <= 4
    h = extra["arms"]["pulse"]
    for ref in REFS:
        g = extra["arms"][ref]
        d = extra["pairs"][ref]
        assert 0 <= d["saved"] <= g["miss"] and 0 <= d["lost"] <= 8 * n - g["miss"]
        assert g["miss"] - d["saved"] + d["lost"] == h["miss"]
        for k in ("pp", "energy", "A_pp", "B_pp"):
            if k == "energy":
                diff = h[k]["mean"] - g[k]["mean"]
            elif k == "pp":
                diff = (h["miss"] - g["miss"]) * 100 / (8 * n)
            else:
                diff = (h[k[0]] - g[k[0]]) * 100 / (4 * n)
            assert isclose(d[k]["mean"], diff, abs_tol=1e-9)
            lo, hi = d[k]["ci95"]
            assert -100 <= lo <= hi <= 100


def test_timed_first_frame_follow_up(trial):
    frame = trial["timed_first"]
    assert frame["source"] == 768 and frame["tests"] == 8 * frame["eligible"]
    assert 0 < frame["eligible"] <= frame["source"]
    assert frame["cutoff_ms"] == 38 and frame["deadline_ms"] == 50
    arms = frame["arms"]
    assert set(arms) == {*REFS, "pulse", "sprint"}
    for row in arms.values():
        assert row["miss"] == row["A"] + row["B"] <= frame["tests"]
        assert 0 <= row["changed"] <= row["scored"] <= frame["eligible"]
        assert 0 <= row["late"] * 8 <= row["miss"]
        assert 0 <= row["backup"] <= frame["eligible"]
        assert isclose(row["pct"][0], 100 * row["miss"] / frame["tests"])
    for ref in (*REFS, "pulse"):
        change = frame["pairs"][ref]
        old = arms[ref]
        new = arms["sprint"]
        assert old["miss"] - change["saved"] + change["lost"] == new["miss"]
        for key, metric, scale in (
            ("pp", "miss", 100 / frame["tests"]),
            ("backup_pp", "backup", 100 / frame["eligible"]),
            ("energy", "energy", 1),
        ):
            val, lo, hi = change[key]
            assert isclose(val, (new[metric] - old[metric]) * scale, abs_tol=1e-9)
            assert -100 <= lo <= hi <= 100


def test_frozen_event_counts(trial):
    counts = {
        "guarded": (1329, 262, 6, 50, 2094, 807),
        "loop": (1015, 262, 6, 57, 2109, 837),
        "pulse": (997, 282, 8, 50, 2096, 857),
    }
    for name, expected in counts.items():
        arm = trial["arms"][name]
        assert (
            arm["wide"]["miss"],
            arm["first"]["miss"],
            arm["A"],
            arm["B"],
            trial["cold_start"]["arms"][name]["miss"],
            trial["timed_first"]["arms"][name]["miss"],
        ) == expected
    assert trial["timed_first"]["arms"]["sprint"]["miss"] == 818
    assert trial["extra_misses_above_target"] == 178
