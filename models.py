"""The six backbones compared in this study (Section 2.4, Table 1).

All are randomly initialised (pretrained=False), take a single-channel
128 x 128 input and emit three logits. Parameter counts are MEASURED under
exactly that configuration by main.py -- they are not copied from the
original papers, which configure these networks for three-channel 224 x 224
input and a 1000-way head. Run "python models.py" to print them.

Expected counts under this configuration (Table 1):

    name              params      family        built-in structural prior
    ----------------------------------------------------------------------
    densenet121       6.951 M     CNN           locality + weight sharing + hierarchy
    vit_tiny_p8       5.401 M     transformer   none
    regnety_004       3.904 M     CNN           locality + weight sharing + hierarchy
                                                (+ channel attention via SE)
    pvt_v2_b0         3.407 M     transformer   hierarchy + overlapping tokens
                                                + conv in feed-forward
    mobilevit_xs      1.934 M     hybrid        conv stem, attention between patches
    convmixer_256_8   0.708 M     CNN           locality + weight sharing,
                                                patch tokenisation, no hierarchy
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import timm
import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from timm.models.convmixer import ConvMixer
from timm.models.vision_transformer import Block, VisionTransformer

IMG_SIZE = 128
IN_CHANS = 1
N_CLASSES = 3


def _densenet121(**kw) -> nn.Module:
    return timm.create_model("densenet121", pretrained=False, **kw)


def _regnety_004(**kw) -> nn.Module:
    """RegNetY-400MF: 'regnety_004' in timm (~400 MFLOPs, Y = with SE)."""
    return timm.create_model("regnety_004", pretrained=False, **kw)


def _convmixer_256_8(**kw) -> nn.Module:
    """ConvMixer-256/8 with patch 4 and 9x9 depthwise kernels.

    timm ships only the large ConvMixer variants, so the small configuration
    from the original paper is instantiated directly from the class. Patch 4
    (not 7) because the input is 128 x 128: it keeps a 32 x 32 token grid,
    and with no downsampling anywhere in the network that grid is the only
    spatial resolution the model ever has.
    """
    return ConvMixer(dim=256, depth=8, kernel_size=9, patch_size=4, **kw)


def _vit_tiny_p8(**kw) -> nn.Module:
    """ViT-Tiny with patch 8 rather than 16.

    At 128 x 128 a patch size of 16 yields only 8 x 8 = 64 tokens, so
    self-attention would have almost nothing to mix and any failure could not
    be attributed to the absence of a convolutional prior rather than to
    insufficient token resolution. Patch 8 gives 16 x 16 = 256 tokens.
    Depth 12, embed_dim 192, 3 heads -- the standard Tiny configuration.
    """
    return VisionTransformer(
        img_size=IMG_SIZE, patch_size=8, embed_dim=192, depth=12, num_heads=3, **kw
    )


def _pvt_v2_b0(**kw) -> nn.Module:
    """PVTv2-B0. Accepts any input size (overlapping patch embedding), so no
    img_size argument is passed or needed."""
    return timm.create_model("pvt_v2_b0", pretrained=False, **kw)


def _mobilevit_xs(**kw) -> nn.Module:
    """MobileViT-XS. Input side must be divisible by 32; 128 satisfies this."""
    return timm.create_model("mobilevit_xs", pretrained=False, **kw)


class ConvTokenizer(nn.Module):
    def __init__(self, in_chans: int, dim: int, kernel_size: int = 3, n_layers: int = 1,
                 mid_chans: int = 64) -> None:
        super().__init__()
        layers = []
        ch = in_chans
        for i in range(n_layers):
            out = dim if i == n_layers - 1 else mid_chans
            layers += [nn.Conv2d(ch, out, kernel_size, stride=1, padding=kernel_size // 2, bias=False),
                       nn.ReLU(inplace=True),
                       nn.MaxPool2d(3, stride=2, padding=1)]
            ch = out
        self.layers = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).flatten(2).transpose(1, 2)


class CCT(nn.Module):
    def __init__(self, img_size: int = IMG_SIZE, in_chans: int = IN_CHANS, num_classes: int = N_CLASSES,
                 dim: int = 256, depth: int = 7, num_heads: int = 4, mlp_ratio: float = 2.0,
                 kernel_size: int = 3, n_conv_layers: int = 1, drop_rate: float = 0.0,
                 drop_path_rate: float = 0.0) -> None:
        super().__init__()
        self.tokenizer = ConvTokenizer(in_chans, dim, kernel_size, n_conv_layers)
        with torch.no_grad():
            n_tokens = self.tokenizer(torch.zeros(1, in_chans, img_size, img_size)).shape[1]
        self.num_tokens = n_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        self.pos_drop = nn.Dropout(drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            Block(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=False, drop_path=dpr[i])
            for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.attention_pool = nn.Linear(dim, 1)
        self.head = nn.Linear(dim, num_classes)
        trunc_normal_(self.pos_embed, std=0.2)
        for m in [self.blocks, self.attention_pool, self.head]:
            m.apply(self._init_linear)

    @staticmethod
    def _init_linear(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_drop(self.tokenizer(x) + self.pos_embed)
        x = self.norm(self.blocks(x))
        w = torch.softmax(self.attention_pool(x), dim=1)
        x = (w.transpose(1, 2) @ x).squeeze(1)
        return self.head(x)


def _cct_7_3x1(**kw) -> nn.Module:
    return CCT(img_size=IMG_SIZE, dim=256, depth=7, num_heads=4, mlp_ratio=2.0,
               kernel_size=3, n_conv_layers=1, **kw)


def _cct_7_3x2(**kw) -> nn.Module:
    return CCT(img_size=IMG_SIZE, dim=256, depth=7, num_heads=4, mlp_ratio=2.0,
               kernel_size=3, n_conv_layers=2, **kw)


def _vit_small_p8(**kw) -> nn.Module:
    return VisionTransformer(
        img_size=IMG_SIZE, patch_size=8, embed_dim=384, depth=12, num_heads=6, **kw
    )


def _densenet201(**kw) -> nn.Module:
    return timm.create_model("densenet201", pretrained=False, **kw)


REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "densenet121": _densenet121,
    "regnety_004": _regnety_004,
    "convmixer_256_8": _convmixer_256_8,
    "vit_tiny_p8": _vit_tiny_p8,
    "pvt_v2_b0": _pvt_v2_b0,
    "mobilevit_xs": _mobilevit_xs,
}

EXTRA_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "cct_7_3x1": _cct_7_3x1,
    "cct_7_3x2": _cct_7_3x2,
    "vit_small_p8": _vit_small_p8,
    "densenet201": _densenet201,
}

MAIN_MODELS = ("densenet121", "regnety_004", "convmixer_256_8",
               "vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs")
CNN_MODELS = ("densenet121", "regnety_004", "convmixer_256_8")
ATTENTION_MODELS = ("vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs")

FAMILY: Dict[str, str] = {
    "densenet121": "CNN",
    "regnety_004": "CNN",
    "convmixer_256_8": "CNN",
    "vit_tiny_p8": "Transformer",
    "pvt_v2_b0": "Transformer",
    "mobilevit_xs": "Hybrid",
    "cct_7_3x1": "Transformer",
    "cct_7_3x2": "Transformer",
    "vit_small_p8": "Transformer",
    "densenet201": "CNN",
    "densenet121_radimagenet": "CNN",
    "vit_tiny_in1k": "Transformer",
}

DISPLAY_NAME: Dict[str, str] = {
    "densenet121": "DenseNet-121",
    "regnety_004": "RegNetY-400MF",
    "convmixer_256_8": "ConvMixer-256/8",
    "vit_tiny_p8": "ViT-Tiny/8",
    "pvt_v2_b0": "PVTv2-B0",
    "mobilevit_xs": "MobileViT-XS",
    "cct_7_3x1": "CCT-7/3×1",
    "cct_7_3x2": "CCT-7/3×2",
    "vit_small_p8": "ViT-Small/8",
    "densenet201": "DenseNet-201",
    "densenet121_radimagenet": "DenseNet-121 (RadImageNet)",
    "vit_tiny_in1k": "ViT-Tiny (ImageNet)",
}

# Column 4 of Table 1, written out so the table can be generated from code
# rather than retyped into the manuscript.
STRUCTURAL_PRIOR: Dict[str, str] = {
    "densenet121": ("Locality, weight sharing, multi-scale hierarchy; "
                    "dense connectivity for feature reuse"),
    "vit_tiny_p8": "None; patch tokenisation with learned positional embeddings",
    "regnety_004": ("Locality, weight sharing, hierarchy; "
                    "squeeze-excitation channel attention"),
    "pvt_v2_b0": ("Hierarchy, overlapping tokenisation, depthwise convolution "
                  "inside the feed-forward path"),
    "mobilevit_xs": ("Convolutional stem and blocks alternating with attention "
                     "between patches"),
    "convmixer_256_8": ("Locality and weight sharing; patch tokenisation, "
                        "no downsampling"),
}

# Ordering by how much structure the architecture assumes before training,
# from none (rank 0) to the full convolutional set (rank 4). Section 3.3
# compares the observed ranking against this one; it is the study's
# hypothesis, recorded here so the comparison cannot be made after the fact.
PRIOR_RANK: Dict[str, int] = {
    "vit_tiny_p8": 0,       # no locality, no weight sharing, no hierarchy
    "pvt_v2_b0": 1,         # hierarchy + overlapping tokens + conv in FFN
    "mobilevit_xs": 2,      # conv blocks alternating with attention
    "convmixer_256_8": 3,   # fully convolutional mixing, but patch tokenised
    "regnety_004": 4,       # full convolutional prior
    "densenet121": 4,       # full convolutional prior
}


RADIMAGENET_DENSENET = Path(__file__).resolve().parent / "weights" / "radimagenet" / "DenseNet121.pt"
VIT_TINY_IN1K = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


def build_reference(name: str, num_classes: int = N_CLASSES) -> nn.Module:
    if name == "densenet121_radimagenet":
        model = timm.create_model("densenet121", pretrained=False, num_classes=num_classes, in_chans=IN_CHANS)
        sd = torch.load(RADIMAGENET_DENSENET, map_location="cpu", weights_only=True)
        sd = {k.replace("backbone.0.", "features.", 1): v for k, v in sd.items()}
        sd["features.conv0.weight"] = sd["features.conv0.weight"].sum(dim=1, keepdim=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or set(missing) != {"classifier.weight", "classifier.bias"}:
            raise RuntimeError(f"RadImageNet load mismatch: missing={missing} unexpected={unexpected}")
        return model
    if name == "vit_tiny_in1k":
        return timm.create_model(VIT_TINY_IN1K, pretrained=True, num_classes=num_classes, in_chans=IN_CHANS,
                                 img_size=IMG_SIZE, patch_size=8)
    raise KeyError(name)


def build_model(
    name: str,
    num_classes: int = N_CLASSES,
    in_chans: int = IN_CHANS,
    drop_rate: float = 0.0,
) -> nn.Module:
    """Instantiate one backbone, randomly initialised.

    No architecture-specific hyperparameter is set here beyond what Section
    2.4 states (ViT patch size, ConvMixer width/depth/patch/kernel): the
    point of the study is that the six models differ in how they process an
    image, not in how they were configured or tuned.
    """
    if name not in REGISTRY and name not in EXTRA_REGISTRY:
        raise KeyError(f"unknown model '{name}'; available: {sorted(REGISTRY) + sorted(EXTRA_REGISTRY)}")
    factory = REGISTRY.get(name) or EXTRA_REGISTRY[name]
    kwargs = dict(num_classes=num_classes, in_chans=in_chans)
    if drop_rate:
        kwargs["drop_rate"] = drop_rate
    try:
        return factory(**kwargs)
    except TypeError as exc:
        if "drop_rate" in kwargs and "drop_rate" in str(exc):
            # a backbone in this timm version does not take drop_rate; the
            # protocol uses drop_rate = 0 anyway, so say so and carry on
            raise TypeError(
                f"{name} does not accept drop_rate in this timm version; "
                f"set drop_rate: 0.0 in configs/base.yaml"
            ) from exc
        raise


if __name__ == "__main__":  # sanity check: shapes and measured parameter counts
    import torch

    x = torch.randn(2, IN_CHANS, IMG_SIZE, IMG_SIZE)
    rows = []
    for name in REGISTRY:
        model = build_model(name).eval()
        with torch.no_grad():
            y = model(x)
        assert tuple(y.shape) == (2, N_CLASSES), f"{name} produced {tuple(y.shape)}"
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows.append((DISPLAY_NAME[name], FAMILY[name], n))
    print(f"{'Architecture':18s} {'Family':12s} {'Parameters':>12s}")
    for display, family, n in sorted(rows, key=lambda r: -r[2]):
        print(f"{display:18s} {family:12s} {n/1e6:11.3f}M")
