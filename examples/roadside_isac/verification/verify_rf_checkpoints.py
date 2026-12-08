"""Audit exported RF model checkpoints, temporal shifts and the fresh test cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.special import expit

from verify_closed_loop import physical_scores


def verify(folder):
    data = loadmat(folder / "latent_inputs.mat", simplify_cells=True)
    saved = loadmat(folder / "latent_models.mat", simplify_cells=True)
    stats = json.loads((folder / "latent_stats.json").read_text())
    H, G, y, ids, cpi = [data[key] for key in ("H", "G", "y", "sceneIds", "cpis")]
    models, coeff = saved["models"], saved["coef"]
    # Adjacent inputs overlap by exactly three of four completed CPIs.
    # The next fixed-reference target must become the current target one row later.
    adjacent = ids[1:] == ids[:-1]
    np.testing.assert_array_equal(cpi[1:][adjacent], cpi[:-1][adjacent] + 1)
    np.testing.assert_array_equal(H[1:, :51][adjacent], H[:-1, 17:][adjacent])
    np.testing.assert_array_equal(data["Tnow"][1:][adjacent], data["Tnext"][:-1][adjacent])
    warm = np.tile((np.array([7, 9, 8, 10]) - 8.5) / 8, (np.count_nonzero(cpi == 5), 1))
    np.testing.assert_array_equal(H[cpi == 5, 16::17], warm)
    true_pca = models["target"]
    val = np.isin(ids, np.unique(ids)[4::5])
    pooled = np.vstack((data["Tnow"][~val], data["Tnext"][~val]))
    standardized = (pooled - pooled.mean(0)) / pooled.std(0)
    _, _, vt = np.linalg.svd(standardized, full_matrices=False)
    basis = true_pca["basis"]
    projection_delta = np.abs(basis @ basis.T - vt[:8].T @ vt[:8]).max()
    assert projection_delta < 1e-9
    offset = coeff[0] + G @ coeff[1:]
    losses = {"geometry": (expit(offset[val]) - y[val]) ** 2}
    errors = []
    performance = {}
    for name, target in (("current", "Tnow"), ("future", "Tnext")):
        model = models[name]
        np.testing.assert_allclose(model["geometry_coeff"], coeff, atol=0, rtol=0)
        X = (H - model["history_center"]) / model["history_scale"]
        net = model["net"]
        preview = np.tanh(X @ net["W1"] + net["b1"]) @ net["W2"] + net["b2"]
        Z = (preview - model["rep_center"]) / model["rep_scale"]
        head = model["head"]
        probabilities = expit(offset + head[0] + Z @ head[1:])
        latent = ((data[target] - true_pca["center"]) / true_pca["scale"]) @ basis
        loss = ((preview[val] - latent[val]) ** 2).mean()
        brier_values = (probabilities[val] - y[val]) ** 2
        losses[name] = brier_values
        errors.extend((abs(loss - stats[name]["validation_mse_final"]),
                       abs(brier_values.mean() - stats[name]["validation_brier"])))
        performance[name] = {"validation_mse": float(loss), "validation_brier": float(brier_values.mean())}
    assert max(errors) < 1e-10
    groups = pd.DataFrame(losses).groupby(ids[val]).mean()
    draws = np.random.default_rng(177).integers(len(groups), size=(20000, len(groups)))
    comparisons = {}
    for a, b in (("future", "current"), ("future", "geometry"), ("current", "geometry")):
        diff = (groups[a] - groups[b]).to_numpy()
        ci = np.quantile(diff[draws].mean(1), [0.025, 0.975])
        comparisons[f"{a}_minus_{b}"] = [float(diff.mean()), *ci.tolist()]

    trials = pd.read_csv(folder / "latent_trials.csv")
    geo = pd.read_csv(folder / "latent_scenes.csv")
    ids_test = np.arange(stats["test_scene_first"], stats["test_scene_first"]+stats["n_test_scenes"])
    assert np.array_equal(np.sort(trials.scene.unique()), ids_test)
    merged = trials.sort_values(["scene", "band", "policy", "cpi"])
    previous = merged.groupby(["scene", "band", "policy"]).beam.shift(1).fillna(10)
    np.testing.assert_array_equal(merged.previous_beam, previous)
    np.testing.assert_array_equal(merged.decision_cpi, merged.cpi - 1)
    np.testing.assert_array_equal(merged.outage, merged.se < 1.5)
    np.testing.assert_allclose(merged.rate_mbps, 100*merged.se, rtol=2e-12)
    assert len(merged) == len(ids_test) * stats["scored_frames"] * 9
    early = merged[merged.cpi<=17].pivot(index=["scene", "cpi", "policy"], columns="band", values="beam")
    np.testing.assert_array_equal(early.wide, early["switch"])
    # physical_scores receives an offset in the original global, one-based scene coordinates.
    seed_offset = int(stats["test_stream_first"] - stats["test_scene_first"] + 1)
    buckets = merged.groupby("scene")
    max_rate_error = 0.
    for sid, scene in geo.groupby("scene"):
        scene = scene.sort_values("cpi")
        scores = physical_scores(scene, seed_offset)
        records = buckets.get_group(sid)
        k = records.cpi.to_numpy() - 1
        beam = records.beam.to_numpy() - 1
        max_rate_error = max(max_rate_error, float(np.max(np.abs(scores[k, beam] - records.se))))
        np.testing.assert_allclose(scores.max(axis=1)[k], records.oracle_se, rtol=0, atol=3e-6)
        np.testing.assert_array_equal(scene.blocked.to_numpy()[k], records.blocked)
    assert max_rate_error < 3e-6

    return {
        "matched_training_reference_shifts": int(adjacent.sum()),
        "fit_only_PCA_projector_max_error": float(projection_delta),
        "max_error_in_validation_metrics": float(max(errors)),
        "validation_metrics": performance,
        "validation_brier_differences_mean_and_paired_scene_95ci": comparisons,
        "heldout_test_policy_records": len(merged),
        "generator_block_first_last": [stats["test_stream_first"], stats["test_stream_first"] + len(ids_test) - 1],
        "independent_channel_max_abs_net_se_error": max_rate_error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.results), indent=2) + "\n")
