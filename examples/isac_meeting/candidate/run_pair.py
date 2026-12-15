"""Replay the guarded controller and a causal roster candidate on the same roads."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="unpacked recurrent_phy directory")
    ap.add_argument("out", type=Path, help="new output folder outside the archive")
    ap.add_argument("--group", choices=["development", "primary", "additional"], default="development")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()
    root, out = args.root.resolve(strict=True), args.out.resolve()
    if not __debug__ or out.is_relative_to(root.parent):
        ap.error("Use normal Python assertions and an external output folder")
    os.environ["RP_CACHE"] = str(root / "propagation/test_data")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    os.chdir(root)
    sys.path.insert(0, str(root))
    from early_copy.run import export, PACKAGE, torch
    from shared_delivery import plan
    import numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = plan.check()
    scope = cfg["scopes"][args.group]
    ids = [(b, j) for b in scope["blocks"] for j in range(scope["n"])]
    if not (0 <= args.offset < len(ids) and 0 < args.count <= len(ids) - args.offset):
        ap.error("requested roads outside the selected split")
    ids = ids[args.offset:args.offset + args.count]
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as sub:
        runtime = Path(sub)
        export(runtime, cfg, plan)
        ctl = runtime / PACKAGE / "control.py"
        text = ctl.read_text()
        for old, new in [
            ("from shared_delivery.cost import Worker,SIZE", "from shared_delivery.cost import SIZE\nfrom roster import Worker"),
            ("'granted': ('<i8', (8,)),", "'roster': ('<i8', (5,)), 'granted': ('<i8', (8,)),"),
            ("a['risk'][k] = unit.record", "a['risk'][k] = unit.record\n                    if unit.record[0] > 0 and unit.bands[k] == 200:\n                        a['roster'][k] = unit.roster_log"),
        ]:
            if text.count(old) != 1:
                raise RuntimeError("unexpected controller template")
            text = text.replace(old, new)
        ctl.write_text(text)
        sys.path.insert(0, str(runtime))
        e = importlib.import_module(PACKAGE + ".reserve")
        runs = ("guarded", "roster")
        design = dict(split=args.group, roads=[b+j for b,j in ids], order="alternating, guarded first",
                      version={p.name:sha(p) for p in [HERE/"run_pair.py", HERE/"roster.py", plan.LOCK, ctl]},
                      python=sys.version, numpy=np.__version__, torch=str(torch.__version__), start=e.now())
        (out/"design.json").write_text(json.dumps(design, indent=2))
        funcs, radio, limit = e.load(), e.sensor("rust_ordered"), e.bridge()
        with e.ExitStack() as stack:
            alarm = stack.enter_context(e.Alarm("cpp_exact"))
            heads = {}
            for tag in runs:
                settings = dict(cfg["config"], window_depth=4, admission="guarded", protect_roster=tag=="roster")
                trial = e.Price(settings, e.limits("guarded", funcs), cfg["calibration"]["guarded"], limit)
                heads[tag] = stack.enter_context(trial)
            train = e.body(e.TRAIN)
            for tag in runs:
                for j in range(cfg["warm"]):
                    e.step(heads[tag], radio, alarm, train, j)
            block = None
            for pos, (b,j) in enumerate(ids):
                if block != b:
                    obs = e.observations(args.group, b, root)
                    block = b
                for tag in runs[::(-1 if pos%2 else 1)]:
                    unit = heads[tag]
                    data = e.step(unit, radio, alarm, obs, j)
                    data["roster"] = unit.data["roster"].copy()
                    np.savez_compressed(out/f"{b+j}_{tag}.npz", **data)
                    print(b+j, tag, e.summarize({k:v[None] for k,v in data.items()}), flush=True)
        assert cfg == plan.check()
        (out/"complete.json").write_text(json.dumps(dict(finish=e.now(),files={p.name: sha(p) for p in out.glob("*.npz")}),indent=2))


if __name__ == "__main__":
    main()
