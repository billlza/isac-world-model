"""Exercise both fitters on an independent, ordered-feature fixture; run from any folder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]


def quoted(path):
    return "'" + str(path).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(260408)
    scenes = np.repeat(np.arange(20) * 3 + 11, 19)
    val = np.isin(scenes, np.unique(scenes)[4::5])
    x = rng.normal(size=(len(scenes), 8))
    logits = x @ np.array([.3, -.4, 1.2, -1.5, .7, -.6, .8, 0]) + .1
    x = x * [12, .3, 40, 4, 1.e-2, 70, 1, 1] + [-5, 3, 5, 100, 0, -51, 12, 0]
    x[:, -1] = -9.25
    y = (rng.uniform(size=len(scenes)) < expit(logits)).astype(int)
    order = rng.permutation(len(scenes))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        report = {}
        baseline_coeffs = {}
        for mode, labels in (("original", y), ("flipped_validation_labels", np.where(val, 1-y, y))):
            csvfile = work/(mode+".csv")
            with csvfile.open("w", newline="") as out:
                w = csv.writer(out)
                w.writerow(["scene","cpi","policy","blocked",*(f"x{i}" for i in range(1,9))])
                for i in order:
                    w.writerow([scenes[i], i%19, "test_fixture", labels[i], *x[i]])
            pfile, mfile = work/(mode+"_python.csv"),work/(mode+"_octave.csv")
            subprocess.run([sys.executable, str(ROOT/"reference/fit_blockage.py"),str(csvfile),str(pfile)], check=True)
            script = f"addpath({quoted(ROOT/'matlab')}); fit_blockage({quoted(csvfile)},{quoted(mfile)}); disp(version());"
            res = subprocess.run([args.octave,"-q","--eval",script],check=True,capture_output=True,text=True)
            p,m = [np.loadtxt(f, delimiter=",") for f in (pfile,mfile)]
            ps,ms = [json.loads(Path(str(f)+".stats.json").read_text()) for f in (pfile,mfile)]
            probs = expit(x @ m[1:] + m[0]); probs_py = expit(x @ p[1:] + p[0])
            independent_brier = np.mean((probs[val]-labels[val])**2)
            np.testing.assert_allclose(m,p,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(probs,probs_py,rtol=1e-11,atol=1e-12)
            for key in ("fit_scenes","fit_rows","validation_scenes","validation_rows"):
                assert ps[key]==ms[key]
            assert abs(independent_brier-ms["validation_brier"]) < 1e-13
            assert abs(independent_brier-ps["validation_brier"]) < 1e-13
            assert m[-1] == p[-1] == 0
            coeffs = {"python":p,"octave":m}
            if mode=="original": baseline_coeffs=coeffs
            else:
                for name,coeff in coeffs.items(): np.testing.assert_array_equal(coeff,baseline_coeffs[name])
            report[mode] = {"csv_sha256":hashlib.sha256(csvfile.read_bytes()).hexdigest(),
                            "n_validation_scenes":int(len(np.unique(scenes[val]))),
                            "n_rows":len(scenes),"coefficient_max_abs_difference":float(abs(m-p).max()),
                            "probability_max_abs_difference":float(abs(probs-probs_py).max()),
                            "raw_units_manual_validation_brier":float(independent_brier)}
        version = res.stdout.strip().splitlines()[-1]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({"octave_version":version,
        "fixture":"20 nonconsecutive scenes; 19 records each, shuffled order; 7 features with distinct scales and offsets plus an exactly constant eighth feature",
        "validation_labels_flipped_without_altering_fitted_coefficients":True,
        "tests":report},indent=2)+"\n")


if __name__=="__main__":
    main()
