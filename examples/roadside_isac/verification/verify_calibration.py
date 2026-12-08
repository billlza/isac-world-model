"""Compare next-CPI blockage forecasts on the same held-out trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(folder):
    rows = pd.read_csv(folder / "train_features.csv")
    coefficients = np.loadtxt(folder / "coeffs.csv", delimiter=",")
    training_report = json.loads((folder / "coeffs.csv.stats.json").read_text())
    scene_ids = np.sort(rows.scene.unique())
    validation_scenes = scene_ids[4::5]
    held_out = rows.scene.isin(validation_scenes)
    validation = rows.loc[held_out].copy()
    assert set(validation.policy) == {"predict"}
    assert not rows.duplicated(["scene", "cpi"]).any()
    assert rows.groupby("scene").size().nunique() == 1

    features = [f"x{i}" for i in range(1, 9)]
    design = validation[features].to_numpy()
    logits = coefficients[0] + design @ coefficients[1:]
    forecasts = 0.5 * (1 + np.tanh(logits / 2))
    outcomes = validation.blocked.to_numpy()
    fit_prevalence = rows.loc[~held_out, "blocked"].mean()
    # x1 = absolute one-step predicted lateral clearance / known disk radius.
    hard = (validation.x1 <= 1).astype(float)
    validation["model"] = (forecasts - outcomes) ** 2
    validation["hard_geometry"] = (hard - outcomes) ** 2
    validation["fit_prevalence"] = (fit_prevalence - outcomes) ** 2
    names = ["model", "hard_geometry", "fit_prevalence"]
    losses = validation.groupby("scene")[names].mean()
    means = losses.mean()
    np.testing.assert_allclose(
        [means["model"], means["fit_prevalence"]],
        [training_report["validation_brier"], training_report["prevalence_only_validation_brier"]],
        atol=1e-12,
        rtol=0,
    )

    seed = 177
    repetitions = 20_000
    generator = np.random.default_rng(seed)
    draws = generator.integers(len(losses), size=(repetitions, len(losses)))
    improvements = {}
    for method in ("hard_geometry", "fit_prevalence"):
        delta = (losses[method] - losses["model"]).to_numpy()
        interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        improvements[method] = {
            "comparator_minus_model": float(delta.mean()),
            "paired_trajectory_percentile_95ci": interval.tolist(),
        }

    reliability = []
    intervals = np.minimum((forecasts * 5).astype(int), 4)
    for i in range(5):
        selects = intervals == i
        if not np.any(selects):
            continue
        reliability.append({
            "forecast_interval": [i / 5, (i + 1) / 5],
            "rows": int(selects.sum()),
            "mean_forecast": float(forecasts[selects].mean()),
            "observed_fraction": float(outcomes[selects].mean()),
        })

    return {
        "population": "next-CPI labels on 100 MHz heuristic-predictor-policy held-out trajectories",
        "fit_scenes": int((~np.isin(scene_ids, validation_scenes)).sum()),
        "fit_prevalence": float(fit_prevalence),
        "validation_scenes": int(len(losses)),
        "validation_rows": int(len(validation)),
        "validation_prevalence": float(outcomes.mean()),
        "model_version": "radius-normalized features; x1 = abs(d_pred)/radius",
        "brier": means.to_dict(),
        "brier_improvement": improvements,
        "bootstrap_seed": seed,
        "bootstrap_repetitions": repetitions,
        "reliability_bins": reliability,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.results), indent=2) + "\n")
