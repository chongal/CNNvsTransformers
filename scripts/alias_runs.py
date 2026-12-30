import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def main():
    n = 0
    for model in ("densenet121", "convmixer_256_8"):
        for s in range(1000, 1005):
            src = RUNS / "orig" / model / "A_mid" / f"seed{s}"
            dst = RUNS / "orig_noabort" / model / "A_mid" / f"seed{s}"
            m = json.loads((src / "metrics.json").read_text(encoding="utf-8"))
            if m["aborted_at"] is not None or m["epochs_run"] != 100:
                sys.exit(f"{src} was aborted; it must be re-run without the abort rule")
            if (dst / "metrics.json").exists():
                continue
            shutil.copytree(src, dst, dirs_exist_ok=True)
            cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            cfg["exp"] = "orig_noabort"
            cfg["alias_of"] = str(src.relative_to(ROOT))
            cfg["alias_reason"] = ("identical configuration: the abort rule did not trigger in this run, so the "
                                   "run without the rule is the same run")
            cfg["hyperparameters"]["min_progress_epoch"] = 0
            (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            n += 1
    print(f"aliased {n} runs")


if __name__ == "__main__":
    main()
