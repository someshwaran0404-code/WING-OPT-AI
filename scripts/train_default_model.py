"""Train the bundled default AI surrogate model.

Generates a synthetic dataset with the preliminary reduced-order solver and
trains a CPU-friendly gradient-boosted tree surrogate (held-out test split by
design group + group-aware cross-validation).  All labels are explicitly
tagged ``SYNTHETIC_FROM_PRELIMINARY_SOLVER``.

Usage:
    python scripts/train_default_model.py
    python scripts/train_default_model.py --designs 200 --conditions 8 --model xgboost
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warnings

warnings.filterwarnings("ignore")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs", type=int, default=160, help="number of synthetic wing designs (groups)")
    parser.add_argument("--conditions", type=int, default=8, help="flight conditions evaluated per design")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ship", type=int, default=2, help="write top-N model types into the registry")
    parser.add_argument("--model", default="hist_gradient_boosting", help="model type to train (or 'auto' to compare)")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv", type=int, default=4)
    parser.add_argument("--aircraft-class", default=None, choices=[None, "UAV", "Commercial", "Military"])
    args = parser.parse_args(argv)

    from ai import dataset as ds
    from ai import models as aim

    t0 = time.time()
    print(f"[1/3] Generating synthetic dataset: {args.designs} designs x {args.conditions} conditions (seed {args.seed}) ...")
    last = {"t": 0.0}

    def cb(i: int, n: int, msg: str) -> None:
        now = time.time()
        if now - last["t"] > 3.0 or i == n:
            print(f"      {i}/{n} {msg}")
            last["t"] = now

    dataset = ds.generate_dataset(n_designs=args.designs, n_conditions=args.conditions, seed=args.seed,
                                  aircraft_class=args.aircraft_class, progress=cb)
    csv_path, meta_path = ds.save_dataset(dataset, name=f"prelim_{args.designs}x{args.conditions}_seed{args.seed}")
    print(f"      {len(dataset.frame)} rows, {dataset.meta.get('n_groups')} design groups -> {csv_path.name}  ({time.time() - t0:.1f} s)")

    candidates = [args.model] if args.model != "auto" else ["hist_gradient_boosting", "random_forest", "extra_trees", "xgboost"]
    results: list[tuple[str, str, dict]] = []
    print(f"[2/3] Training {len(candidates)} model type(s) with grouped split + GroupKFold CV ...")
    for mt in candidates:
        if mt in aim.unavailable_model_types():
            print(f"      skip {mt}: {aim.model_unavailable_reason(mt)}")
            continue
        t1 = time.time()
        cfg = aim.TrainConfig(model_type=mt, test_size=args.test_size, cv_splits=args.cv, random_state=args.seed, save=True)
        bundle, report = aim.train_model(dataset, cfg)
        mid = report.get("model_id", "")
        met = report.get("metrics", {})
        mean_r2 = sum(float(v.get("r2", 0.0)) for v in met.values()) / max(len(met), 1)
        mean_mae = sum(float(v.get("mae", 0.0)) for v in met.values()) / max(len(met), 1)
        worst = min((float(v.get("r2", 0.0)) for v in met.values()), default=0.0)
        results.append((str(mid), mt, report))
        print(f"      {mt:24s} id={mid}  mean R2={mean_r2:.4f}  worst-target R2={worst:.4f}  mean MAE={mean_mae:.5g}  ({time.time() - t1:.1f} s)")
        for tname, m in met.items():
            print(f"          {tname.upper():3s} R2={float(m.get('r2', 0.0)):.4f} MAE={float(m.get('mae', 0.0)):.5g} "
                  f"RMSE={float(m.get('rmse', 0.0)):.5g}")

    if not results:
        print("No model could be trained.", file=sys.stderr)
        return 1

    def score(item: tuple[str, str, dict]) -> float:
        met = item[2].get("metrics", {})
        return min((float(v.get("r2", 0.0)) for v in met.values()), default=-1e9)

    results.sort(key=score, reverse=True)
    # Remove older model files that are not among the freshly trained keepers.
    keep = {mid for mid, _mt, _rep in results}
    if args.ship and args.ship > 0:
        for old in aim.registry.list_models():
            oid = str(old.get("model_id", ""))
            if oid and oid not in keep:
                try:
                    aim.registry.delete_model(oid)
                except Exception:  # noqa: BLE001
                    pass
        for mid, _mt, _rep in results[args.ship:]:
            try:
                aim.registry.delete_model(mid)
            except Exception:  # noqa: BLE001
                pass

    best_id, best_type, best_rep = results[0]
    pointer = {
        "model_id": best_id,
        "model_type": best_type,
        "model_label": best_rep.get("model_label", best_type),
        "dataset": csv_path.name,
        "n_designs": args.designs,
        "n_conditions": args.conditions,
        "seed": args.seed,
        "trained_at": best_rep.get("trained_at"),
        "note": "Default surrogate trained ONLY on synthetic labels from the preliminary reduced-order solver. "
                "It reproduces the preliminary solver, not wind-tunnel or CFD data.",
    }
    (ROOT / "data" / "default_model.json").write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    print(f"[3/3] Default model: {best_id} ({best_type}) -> data/default_model.json")
    print(f"Done in {time.time() - t0:.1f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
