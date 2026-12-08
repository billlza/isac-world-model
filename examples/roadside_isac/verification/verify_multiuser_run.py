"""从原始导频事件和逐用户记录，独立复算每次决策可用的信息、空口预算和汇总指标。"""
import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)


def verify(folder):
    cfg = json.loads((folder / "run_info.json").read_text())
    methods = cfg["methods"]
    counts = cfg["userCounts"]
    if isinstance(counts, int):
        counts = [counts]
    floor = cfg["floor_se"]
    packets = defaultdict(list)
    lost = 0
    with (folder / "pilot_reports.csv").open() as f:
        for row in csv.DictReader(f):
            capture, arrival = map(float, (row["capture_s"], row["arrival_s"]))
            assert close(capture, (int(row["cpi"]) - 1) * cfg["interval_s"])
            assert math.isnan(arrival) == bool(int(row["dropped"]))
            assert math.isnan(arrival) or arrival >= capture
            lost += int(row["dropped"])
            packets[int(row["scene"]), int(row["user_id"])].append((capture, arrival))
    assert len(packets) == cfg["sceneCount"] * max(counts)
    for events in packets.values():
        assert len(events) == len(set(t for t, _ in events)) == cfg["steps"]

    deferrals = defaultdict(int)
    seen = set()
    stats = defaultdict(lambda: defaultdict(float))
    frame_key = lambda r: (int(r["scene"]), int(r["cpi"]), int(r["users"]), r["method"])
    with (folder / "trials.csv").open() as f:
        for key, block in itertools.groupby(csv.DictReader(f), frame_key):
            scene, cpi, n, method = key
            assert 1 <= scene <= cfg["sceneCount"] and 1 <= cpi <= cfg["steps"]
            assert n in counts and method in methods and key not in seen
            seen.add(key)
            rows = list(block)
            assert [int(r["user_id"]) for r in rows] == list(range(1, n + 1))
            s = stats[n, method]
            s["frames"] += 1
            shares = {}
            power = defaultdict(float)
            for row in rows:
                u = int(row["user_id"])
                decision, execute = map(float, (row["decision_s"], row["execute_s"]))
                assert close(execute, cpi * cfg["interval_s"])
                assert close(decision, execute - cfg["interval_s"] + cfg["decision_after_capture_s"])
                eligible = [(t, a) for t, a in packets[scene, u] if a <= decision + 1e-12]
                capture, arrival = map(float, (row["last_capture_s"], row["last_available_s"]))
                if eligible:
                    newest = max(eligible)
                    assert close(capture, newest[0]) and close(arrival, newest[1])
                else:
                    assert math.isnan(capture) and math.isnan(arrival)
                active = bool(eligible) and execute - capture <= cfg["max_age_s"] + 1e-12
                assert active == bool(int(row["usable_csi"]))
                late = float(row["decision_ms"]) > (execute - decision) * 1000
                assert late == bool(int(row["late"]))
                before, pred, link, delivered = map(float, (row[k] for k in
                    ("before_net_se", "predicted_net_se", "link_net_se", "delivered_net_se")))
                assert all(math.isfinite(v) and v >= 0 for v in (before, pred, link, delivered))
                assert close(delivered, 0 if late else link)
                for flag, value in (("alert_before", before), ("alert", pred), ("outage", delivered)):
                    assert bool(int(row[flag])) == (value < floor)
                g = int(row["group_id"])
                p = float(row["power_share"])
                share = float(row["airtime_share"])
                if "prior_deferrals" in row and method == "service_scheduler":
                    debt_key = (scene, n, u)
                    wait = deferrals[debt_key]
                    assert int(row["prior_deferrals"]) == wait
                    if active and wait >= cfg["max_eligible_deferrals"]:
                        assert g > 0
                    deferrals[debt_key] = wait+1 if active and (g==0 or late) else 0
                if active and g==0:
                    assert method == "service_scheduler"
                if g>0:
                    assert active and g >= 1 and 0 < p <= 1 and 0 < share <= 1
                    assert 1 <= int(row["rf_beam"]) <= cfg["beam_count"]
                    assert g not in shares or close(share, shares[g])
                    shares[g] = share
                    power[g] += p
                else:
                    assert g == p == share == pred == link == delivered == 0
                    if not active:
                        assert before == 0
                s["sum"] += delivered
                s["link"] += link
                s["outages"] += delivered < floor
                s["service_gaps"] += not active
                s["alerts"] += pred < floor
            assert all(close(v, 1) for v in power.values())
            if shares:
                guards = (len(shares) - 1) * cfg["guard_units_per_switch"]
                assert close(sum(shares.values()), 1 - (n + guards) / cfg["resource_units"])
            s["late"] += int(rows[0]["late"])
    assert len(seen) == cfg["sceneCount"] * cfg["steps"] * len(counts) * len(methods)
    with (folder / "summary.csv").open() as f:
        summaries = {(int(r["users"]), r["method"]): r for r in csv.DictReader(f)}
    assert summaries.keys() == stats.keys()
    for (n, method), s in stats.items():
        r = summaries[n, method]
        frames = s["frames"]
        assert frames == int(r["decisions"]) == cfg["sceneCount"] * cfg["steps"]
        assert s["late"] == int(r["late_decisions"])
        assert close(s["sum"]/frames, float(r["mean_delivered_sum_se"]))
        assert close(s["link"]/frames, float(r["mean_link_sum_se"]))
        for name, column in (("outages", "outage_pct"), ("alerts", "alarm_pct"), ("service_gaps", "missing_or_stale_pct")):
            assert close(100*s[name]/(frames*n), float(r[column]))
    with (folder / "paired_effects.csv").open() as f:
        contrasts = list(csv.DictReader(f))
    assert len(contrasts) == len(counts)*(len(methods)-1)
    for r in contrasts:
        n = int(r["users"])
        a, b = (summaries[n, r[k]] for k in ("target","reference"))
        for delta, column in (("sum_se_delta", "mean_delivered_sum_se"), ("outage_delta_pp", "outage_pct")):
            assert close(float(r[delta]), float(a[column])-float(b[column]))
    return dict(frames=len(seen), user_records=int(sum(n*s["frames"] for (n,_),s in stats.items())),
                unique_pilot_reports=sum(map(len,packets.values())), dropped=lost,
                late=int(sum(s["late"] for s in stats.values())), summary_rows=len(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run), indent=2))
