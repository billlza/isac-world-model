"""Check fresh reference controllers against RF episodes and all executed channels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_closed_loop import METHODS, physical_scores


def verify(results, controls):
    controls = pd.read_csv(controls)
    latent = pd.read_csv(results / 'latent_trials.csv')
    geo = pd.read_csv(results / 'latent_scenes.csv')
    idx = ['scene', 'cpi', 'band', 'policy']
    ref = controls[controls.policy == 'learned'].sort_values(idx).reset_index(drop=True)
    rf = latent[latent.policy == 'learned'].sort_values(idx).reset_index(drop=True)
    pd.testing.assert_frame_equal(ref, rf, check_exact=True)
    n = geo.scene.nunique()
    assert set(controls.policy) == METHODS
    assert not controls.duplicated(idx).any()
    assert len(controls) == n * 28 * 18
    assert set(controls.scene) == set(range(193, 193 + n))
    assert set(controls.band) == {'wide','cold20','switch'}
    np.testing.assert_array_equal(controls.decision_cpi, controls.cpi - (controls.policy != 'oracle'))
    np.testing.assert_array_equal(controls.outage, controls.se < 1.5)
    controls = controls.sort_values(['scene', 'band', 'policy', 'cpi'])
    previous = controls.groupby(['scene', 'band', 'policy']).beam.shift(1).fillna(10)
    np.testing.assert_array_equal(controls.previous_beam, previous)
    groups = controls.groupby('scene')
    max_error = 0.0
    for sid, geom in geo.groupby('scene'):
        h = physical_scores(geom.sort_values('cpi'), 501)
        rows = groups.get_group(sid)
        frame = rows.cpi.to_numpy() - 1
        np.testing.assert_array_equal(rows.blocked, geom.blocked.to_numpy()[frame])
        np.testing.assert_array_equal(rows.reflection_available, geom.reflection_available.to_numpy()[frame])
        oracle_rows = rows[rows.policy == 'oracle']
        np.testing.assert_array_equal(oracle_rows.beam, h.argmax(axis=1)[oracle_rows.cpi.to_numpy()-1]+1)
        chosen = h[frame, rows.beam.to_numpy() - 1]
        oracle = h[frame].max(axis=1)
        np.testing.assert_allclose(chosen, rows.se, atol=2e-8, rtol=0)
        np.testing.assert_allclose(oracle, rows.oracle_se, atol=2e-8, rtol=0)
        max_error = max(max_error, np.abs(chosen-rows.se).max(), np.abs(oracle-rows.oracle_se).max())
    return {'fresh_scenes': n, 'tested_rows': len(controls), 'shared_learned_rows_exact': len(ref),
            'max_execution_or_oracle_se_reference_error': float(max_error)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('results', type=Path)
    ap.add_argument('--controls', type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    checks = verify(args.results, args.controls or (args.results / 'latent_controls.csv'))
    result = json.dumps(checks, ensure_ascii=False, indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + '\n')
