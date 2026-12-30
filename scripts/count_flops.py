import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import timm.layers
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape

timm.layers.set_fused_attn(False)

from models import DISPLAY_NAME, FAMILY, build_model
from utils import count_parameters

MODELS = ["densenet121", "vit_tiny_p8", "regnety_004", "pvt_v2_b0", "mobilevit_xs", "convmixer_256_8",
          "cct_7_3x1", "cct_7_3x2", "vit_small_p8", "densenet201"]
REFERENCE_AS = {"densenet121_radimagenet": "densenet121", "vit_tiny_in1k": "vit_tiny_p8"}


def conv_mode_flop(inputs, outputs):
    w = get_shape(inputs[1])
    out = get_shape(outputs[0])
    n = 1
    for d in out:
        n *= d
    k = 1
    for d in w[1:]:
        k *= d
    return n * k


def main():
    rows = []
    x = torch.zeros(1, 1, 128, 128)
    for name in MODELS:
        model = build_model(name).eval()
        fca = FlopCountAnalysis(model, x).set_op_handle("aten::_convolution_mode", conv_mode_flop)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        total = fca.total()
        unsupported = fca.unsupported_ops()
        by_op = fca.by_operator()
        rows.append({
            "model": name, "display_name": DISPLAY_NAME[name], "family": FAMILY[name],
            "params": count_parameters(model), "params_M": round(count_parameters(model) / 1e6, 3),
            "flops": int(total), "gflops": total / 1e9,
            "matmul_share": sum(v for k, v in by_op.items() if k in ("matmul", "linear", "bmm", "einsum")) / total,
            "unsupported_ops": ";".join(f"{k}:{v}" for k, v in sorted(unsupported.items())),
            "convention": "fvcore: one fused multiply-add = one FLOP; elementwise ops not counted",
        })
        print(f"{DISPLAY_NAME[name]:18s} {rows[-1]['params_M']:7.3f} M  {rows[-1]['gflops']:7.3f} GFLOPs")
    for ref, src in REFERENCE_AS.items():
        r = dict(next(r for r in rows if r["model"] == src))
        r.update({"model": ref, "display_name": DISPLAY_NAME[ref]})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "model_complexity.csv", index=False)
    main6 = df[df["model"].isin(MODELS[:6])]
    print(f"ratio max/min over the six main models: {main6['gflops'].max() / main6['gflops'].min():.1f}")


if __name__ == "__main__":
    main()
