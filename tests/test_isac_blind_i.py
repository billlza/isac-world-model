"""Check the archived two-arm totals. A valid report can record a missed research target."""

import json
from math import isclose
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "examples/isac_meeting/results/blind_i/summary.json"
TRIAL = json.loads(FILE.read_text(encoding="utf-8"))
BANDS = TRIAL["bands_mhz"]
BASE, CANDIDATE = "guarded", "candidate_I"


def test_blind_i_paired_outage():
    """Use integer event counts to reconcile both disjoint halves and paired changes."""
    assert TRIAL["split"] == "blind"
    assert [p["roads"] for p in TRIAL["batches"]] == [128, 128]
    assert TRIAL["roads"] == 256
    paired = TRIAL["paired_200"]
    assert sum(paired[k] for k in ("roads_improved", "roads_tied", "roads_worse")) == TRIAL["roads"]
    old, new = BANDS["200"][BASE], BANDS["200"][CANDIDATE]
    assert old["tests"] == new["tests"] == 8192
    for batch in TRIAL["batches"]:
        assert batch["guarded_miss"] + batch["lost"] - batch["saved"] == batch["candidate_miss"]
    for key, value in [
        ("candidate_miss", new["miss"]),
        ("guarded_miss", old["miss"]),
        ("saved", paired["saved"]),
        ("lost", paired["lost"]),
    ]:
        assert sum(b[key] for b in TRIAL["batches"]) == value
    assert (old["miss"], new["miss"], paired["saved"], paired["lost"]) == (1293, 974, 655, 336)
    assert paired["change_pp"] == (new["miss"] - old["miss"]) * 100 / new["tests"]
    lo, hi = paired["change_interval_pp"]
    assert lo <= paired["change_pp"] <= hi < 0
    for arm in old, new:
        lo, hi = arm["outage_interval_pct"]
        assert 0 <= lo <= arm["pct"] <= hi <= 100


def test_blind_i_cost_and_timing():
    """Verify the overall energy reduction and the opposite change at 200 MHz."""
    assert set(BANDS) == {"50", "100", "200", "all"}
    assert TRIAL["users"] == 8 and TRIAL["frames_per_band_per_road"] == 4
    trials = TRIAL["roads"] * TRIAL["users"] * TRIAL["frames_per_band_per_road"]
    for band, pack in BANDS.items():
        for name in BASE, CANDIDATE:
            arm = pack[name]
            assert arm["tests"] == trials * (3 if band == "all" else 1)
            assert 0 <= arm["miss"] <= arm["tests"]
            assert isclose(100 * arm["miss"] / arm["tests"], arm["pct"])
            assert 0 < arm["peak_ms"] <= TRIAL["deadline_ms"] == 50
            assert arm["late"] == arm["backup"] == 0
            assert 0 <= arm["waste_bytes"] <= arm["total_bytes"]
            assert 0 < arm["energy"] <= 4
        delta = pack[CANDIDATE]["energy"] - pack[BASE]["energy"]
        assert isclose(pack["energy_change"], delta, abs_tol=1e-12)
        lo, hi = pack["energy_change_interval"]
        assert lo <= delta <= hi
    for name in BASE, CANDIDATE:
        rows = [BANDS[b][name] for b in ("50", "100", "200")]
        overall = BANDS["all"][name]
        for key in ("miss", "tests", "total_bytes", "waste_bytes"):
            assert sum(row[key] for row in rows) == overall[key]
        assert isclose(sum(row["energy"] for row in rows) / 3, overall["energy"])
    assert BANDS["all"]["energy_change_interval"][1] < 0
    assert BANDS["200"]["energy_change_interval"][0] > 0


def test_blind_i_service_tradeoffs():
    overall = BANDS["all"]
    assert overall[CANDIDATE]["total_mbps"] < overall[BASE]["total_mbps"]
    assert overall[CANDIDATE]["weakest_mbps"] > overall[BASE]["weakest_mbps"]
    for tenant in ("A", "B"):
        w = TRIAL["tenant_windows"][tenant]
        assert w["windows"] == 9 * TRIAL["roads"]
        assert 0 <= w["saved"] <= w["before"] < w["after"] <= w["windows"]
        assert w["before"] + w["lost"] - w["saved"] == w["after"]
    assert TRIAL["tenant_windows"]["B"]["after"] == 83


def test_blind_i_strict_target_is_missed():
    wide, overall = BANDS["200"][CANDIDATE], BANDS["all"]
    limit = (wide["tests"] - 1) // 10
    assert TRIAL["max_miss_below_10_percent"] == limit == 819
    assert TRIAL["excess_misses"] == wide["miss"] - limit == 155
    checks = {
        "wide_below_10": 10 * wide["miss"] < wide["tests"],
        "mean_energy_not_higher": overall[CANDIDATE]["energy"] <= overall[BASE]["energy"],
        "billed_bytes_not_higher": overall[CANDIDATE]["total_bytes"] <= overall[BASE]["total_bytes"],
    }
    assert TRIAL["checks"] == checks
    assert not checks["wide_below_10"]
    assert TRIAL["all_three_observed"] is all(checks.values()) is False
