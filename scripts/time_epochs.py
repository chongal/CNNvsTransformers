import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from data import AugConfig, build_input_store, build_loaders, class_weights, make_split, read_metadata
from experiment import base_protocol
from models import build_model
from training import RunConfig, fit_run
from utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["densenet121", "regnety_004", "convmixer_256_8", "vit_tiny_p8",
                                                    "pvt_v2_b0", "mobilevit_xs", "cct_7_3x1", "vit_small_p8",
                                                    "densenet201"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "timing" / "epoch_times.json"))
    args = ap.parse_args()
    frame = read_metadata(ROOT / "dataset" / "kneeMRI")
    base = base_protocol()
    split = make_split(frame, 0.2, 0.1, base["split_seed"])
    store = build_input_store(frame, "C_roicrop", 128, 0.5, ROOT / "results" / "cache")
    out = {}
    for name in args.models:
        set_seed(1000)
        loaders = build_loaders(split, store, 32, 0, AugConfig(**base["augmentation"]), False)
        model = build_model(name)
        rc = RunConfig(epochs=args.epochs, warmup_epochs=1, checkpoint="final")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = fit_run(model, loaders, rc, class_weights(split["train"]["label"].to_numpy()))
        total = time.time() - t0
        per_epoch = (res["wall_clock_s"]) / args.epochs
        out[name] = {"sec_per_epoch": per_epoch, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                     "steps_per_epoch": res["steps_per_epoch"], "total_s": total}
        print(f"{name:18s} {per_epoch:6.2f} s/epoch  peak {out[name]['peak_mem_gb']:.2f} GB", flush=True)
        del model, loaders
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
