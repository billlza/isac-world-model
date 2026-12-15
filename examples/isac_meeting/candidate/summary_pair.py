"""Audit the two already finished runs and compare on a road-paired basis."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from run_pair import sha


def audit(data, charges):
    m, t, wave, bill, pre, work, trace, log = (
        data[k] for k in ("meta", "clock", "wave", "allocation", "prefix", "work", "risk", "roster")
    )
    bw = m[:, 0]
    assert m.shape == (12, 40) and np.isfinite(m).all()
    assert np.array_equal(np.sort(bw), np.repeat([50, 100, 200], 4))
    assert (m[:, 28] <= 1 + 1e-12).all() and (m[:, 29] <= 4 + 1e-10).all()
    assert (m[:, 33] <= 2).all() and (m[:, 38] < 1e-8).all()
    paid, air = m[:, 2:10], m[:, 10:18]
    elapsed = t[:, 7] - t[:, 3] + bill[:, 9]
    late = elapsed > 50_000_000
    np.testing.assert_array_equal(late, m[:, 1])
    dual = (wave[:, 272:304].reshape(-1, 8, 4) > 0).sum(2) == 2
    quota = np.where(dual, np.minimum(air, bill[:, :8] / 12500), air)
    np.testing.assert_array_equal(paid, np.where(late[:, None], 0, quota))
    waste = 0
    requested = data["request"]
    for k in range(12):
        proposal = wave[k, :328].copy()
        proposal[306:314] = requested[k]
        fee, sent, used = charges(proposal, np.ascontiguousarray(paid[:k]), int(bw[k]),
                                 int(t[k, 6] - t[k, 3]), pre[k], 3, 2)
        np.testing.assert_array_equal(fee, bill[k])
        assert used <= sent
        waste += int(sent - used)
    change = (bw == 200) & (trace[:, 0] > 0) & (log[:, 0] != log[:, 1])
    for k in np.flatnonzero(change):
        a, b, n, copies, cost = map(int, log[k])
        assert n > 0 and 0 < a <= trace[k, 0] and b == 1 + int(trace[k, 2])
        assert 0 < cost <= 44000000 - 3000000 * copies
        choices = trace[k, 10:10+9*int(trace[k, 0])].reshape(-1, 9)[:, 1:]
        assert (choices[b-1, choices[a-1] >= 1.5] >= 1.55).all()
        assert ((choices[a-1] == 0) & (choices[b-1] >= 1.55)).any()
        if work[k, 6] == 0:
            assert copies == dual[k].sum()
    bad = paid < 1.5 * bw[:, None]
    wide = bad[bw == 200]
    failures = np.stack([
        np.convolve(paid[:, g::2].sum(1), np.ones(4), "valid") < goal
        for g, goal in enumerate((1440, 1920))
    ])
    sent = (wave[:, 272:304].reshape(-1, 8, 4) > 0).any(2)
    facts = dict(
        miss=int(wide.sum()), all_miss=int(bad.sum()), total=float(paid.sum(1).mean()),
        weak=float(paid.mean(0).min()), late=int(late.sum()), peak_ms=float(elapsed.max()/1e6),
        zero=int((sent & (paid==0) & ~late[:, None]).sum()), backup=int((work[:, 6]!=0).sum()),
        reserved=float((bill[:, :8].sum()+waste)/(12500*12)),
        adjusted=int(change.sum()), executed=int((change & (work[:, 6]==0)).sum()),
        A=int(failures[0].sum()), B=int(failures[1].sum())
    )
    return bw, bad, failures, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    root, path = args.root.resolve(strict=True), args.run.resolve(strict=True)
    if not __debug__ or path.is_relative_to(root.parent):
        ap.error("keep assertions enabled and use an external experiment directory")
    os.chdir(root)
    sys.dont_write_bytecode = True
    os.environ["RP_CACHE"] = str(root / "propagation/test_data")
    sys.path.insert(0, str(root))
    from monotone.budget import charges
    spec = json.loads((path / "design.json").read_text())
    receipt = json.loads((path / "complete.json").read_text())
    assert spec["version"]["design.json"] == sha(root / "shared_delivery/design.json")
    trials = spec["roads"]
    assert len(set(trials)) == len(trials) and trials
    arms = ("guarded", "roster")
    assert set(receipt["files"]) == {f"{road}_{tag}.npz" for road in trials for tag in arms}
    rows, counts = [], np.zeros((2, 8), int)
    for road in trials:
        row = {"road": road}
        history = []
        for tag in arms:
            f = path / f"{road}_{tag}.npz"
            assert sha(f) == receipt["files"][f.name]
            with np.load(f, allow_pickle=False) as data:
                bw, miss, failures, facts = audit(data, charges)
            history.append((bw, miss, failures))
            row.update({tag + "_" + k:v for k,v in facts.items()})
        (freq, old, windows), (width, new, current) = history
        np.testing.assert_array_equal(freq, width)
        hit = (freq == 200)[:, None]
        counts[0] += (hit & old & ~new).sum(0)
        counts[1] += (hit & ~old & new).sum(0)
        row.update(saved=int((hit & old & ~new).sum()), lost=int((hit & ~old & new).sum()),
                   all_saved=int((old & ~new).sum()), all_lost=int((~old & new).sum()),
                   windows_saved=int((windows & ~current).sum()), windows_lost=int((~windows & current).sum()))
        assert row["saved"] - row["lost"] == row["guarded_miss"] - row["roster_miss"]
        rows.append(row)
    result = dict(split=spec["split"], roads=len(rows), wide_tests=32*len(rows),
                  saved_by_user=counts[0].tolist(), lost_by_user=counts[1].tolist())
    for tag in arms:
        totals = {}
        for key in facts:
            v = [r[tag+"_"+key] for r in rows]
            if key in ("total", "weak", "reserved"):
                totals[key] = float(np.mean(v))
            else:
                totals[key] = max(v) if key == "peak_ms" else sum(v)
        totals["pct"] = 100*totals["miss"]/result["wide_tests"]
        result[tag] = totals
    for key in ("saved", "lost", "all_saved", "all_lost", "windows_saved", "windows_lost"):
        result[key] = sum(r[key] for r in rows)
    diff = np.array([r["roster_miss"] - r["guarded_miss"] for r in rows]) * (100/32)
    rng = np.random.default_rng(715297)
    draws = rng.choice(diff, (5000,len(rows)), replace=True).mean(1)
    result["change_pp"] = float(diff.mean())
    result["exploratory_road_bootstrap_95_pp"] = np.percentile(draws,[2.5,97.5]).tolist()
    with (path/"paired.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    txt = json.dumps(result, indent=2)
    (path/"summary.json").write_text(txt+"\n")
    print(txt)


if __name__ == "__main__":
    main()
