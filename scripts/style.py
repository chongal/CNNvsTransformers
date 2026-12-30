import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["densenet121", "regnety_004", "convmixer_256_8", "vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs", "cct_7_3x2"]
COLOR = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
COLOR.update({"densenet121_radimagenet": "#e34948", "vit_tiny_in1k": "#52514e"})
MARKER = dict(zip(ORDER, ["o", "s", "^", "D", "v", "P", "X"]))
MARKER.update({"densenet121_radimagenet": "*", "vit_tiny_in1k": "h"})
CNN = {"densenet121", "regnety_004", "convmixer_256_8", "densenet201", "densenet121_radimagenet"}


def linestyle(model):
    return "-" if model in CNN else "--"


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e3", "grid.linewidth": 0.5, "axes.edgecolor": "#52514e",
        "lines.linewidth": 1.4, "savefig.dpi": 300, "figure.dpi": 100,
    })
