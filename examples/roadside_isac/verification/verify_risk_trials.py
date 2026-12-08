"""Audit the closed-loop risk ablation and the phase quadrature control."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_closed_loop import physical_scores


def audit(folder):
    risk = pd.read_csv(folder / "risk_trials.csv")
    main = pd.read_csv(folder / "trials.csv")
    geometry = pd.read_csv(folder / "scenes.csv")
    info = pd.read_csv(folder / "run_info.csv").iloc[0]
    policies = ["risk0", "risk2"]
    keys = ["scene", "band", "policy", "cpi"]
    assert set(risk.policy) == set(policies)
    assert set(risk.band) == {"wide", "cold20", "switch"}
    assert not risk.duplicated(keys).any()
    assert len(risk) == info.test_scenes * (info.steps - info.warmup) * 3 * len(policies)
    risk = risk.sort_values(keys)
    previous = risk.groupby(keys[:3]).beam.shift(1).fillna(10)
    np.testing.assert_array_equal(risk.previous_beam, previous)
    np.testing.assert_array_equal(risk.decision_cpi, risk.cpi - 1)
    np.testing.assert_array_equal(risk.outage, risk.se < info.net_se_outage)
    np.testing.assert_allclose(risk.se * info.tx_mhz, risk.rate_mbps, rtol=2e-12)
    early = risk[risk.cpi <= info.switch_cpi]
    early = early.pivot(index=["scene", "policy", "cpi"], columns="band", values="beam")
    np.testing.assert_array_equal(early.wide, early["switch"])

    comparisons = ["scene", "band", "cpi"]
    hard = risk.loc[risk.policy == "risk2"].set_index(comparisons).sort_index()
    quad = risk.loc[risk.policy == "risk0"].set_index(comparisons).sort_index()
    exact = main.loc[main.policy == "learned"].set_index(comparisons).sort_index()
    assert quad.index.equals(exact.index) and hard.index.equals(quad.index)
    differences = {
        "risk0_vs_analytic_mean": int((quad.beam != exact.beam).sum()),
        "risk2_vs_risk0": int((hard.beam != quad.beam).sum()),
    }
    buckets = risk.groupby("scene")
    max_rate_error = 0.0
    for sid, scene in geometry.groupby("scene"):
        scene = scene.sort_values("cpi")
        scores = physical_scores(scene, int(info.test_block_first))
        records = buckets.get_group(sid)
        index = records.cpi.to_numpy() - 1
        beam = records.beam.to_numpy() - 1
        observed = scores[index, beam]
        max_rate_error = max(max_rate_error, float(np.abs(observed - records.se).max()))
        np.testing.assert_allclose(scores.max(axis=1)[index], records.oracle_se, rtol=0, atol=3e-6)
        np.testing.assert_array_equal(scene.blocked.to_numpy()[index], records.blocked)
        np.testing.assert_array_equal(
            scene.reflection_available.to_numpy()[index], records.reflection_available
        )
    assert max_rate_error < 3e-6

    return {
        "rows_checked": len(risk),
        "scenes": risk.scene.nunique(),
        "conditions": 3,
        "phase_quadrature_nodes": 16,
        "policy_count": 2,
        "max_abs_net_se_error": max_rate_error,
        "observed_beam_differences": differences,
        "paired_actions_per_comparison": len(quad),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.results), indent=2) + "\n")
