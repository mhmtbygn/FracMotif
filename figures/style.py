import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pathlib, io
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; RES = R / "results"; FIG = R / "figures_out"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "center", "axes.titleweight": "normal", "legend.frameon": False, "lines.linewidth": 1.3, "pdf.fonttype": 42, "axes.linewidth": .8})
C = dict(blue="#2F6690", red="#B23A48", green="#55A868", orange="#C97B22", purple="#8172B2", grey="#6B6F79", teal="#2A9D8F", light="#BDBDBD")
WIDTH_PX = 3420   # 5.7 in at 600 dpi
TITLES = {
    "alpha_beta_map": dict(a="Exponent of the variance", b="Variance at $\\beta=0.6$, $\\alpha_c=0.3$", c="Finite-length exponent"),
    "memory_transfer": dict(a="Covariance, $H=0.8$", b="Variance exponent", c="Critical order"),
    "bias_floor": dict(a="Entropy deficit", b="Irreversibility floor", c="Effect of the order"),
    "independent_overlap": dict(a="Exact and simulated", b="Covariance, 012", c="Variance ratio"),
    "antipersistent": dict(a="Linear input", b="Sign indicator"),
    "benchmark_exponents": dict(a="Exact predictions", b="All configurations"),
    "explanation": dict(c="Path and its line", d="After levelling", e="Motif counts")}
def letter(ax, s, dx=0, dy=0): ax._letter = s
def save(fig, name):
    """Panel titles '(a) Title' above each panel; RGB PNG, 3,420 pixels wide (600 dpi at 5.7 in)."""
    for a in fig.axes:
        s = getattr(a, "_letter", None)
        if s is None: continue
        t = TITLES.get(name, {}).get(s) or a.get_title("left") or a.get_title("center"); a.set_title("", loc="left"); a.set_title(f"({s}) {t}".strip(), loc="center", fontweight="normal", pad=6)
    FIG.mkdir(parents=True, exist_ok=True); fig.canvas.draw(); w = fig.get_tightbbox(fig.canvas.get_renderer()).width + .08; b = io.BytesIO(); fig.savefig(b, dpi=WIDTH_PX / w, bbox_inches="tight", pad_inches=.04, facecolor="white")
    im = Image.open(b).convert("RGB"); im = im if im.width == WIDTH_PX else im.resize((WIDTH_PX, round(im.height * WIDTH_PX / im.width)), Image.LANCZOS); im.save(FIG / f"{name}.png", dpi=(600, 600)); plt.close(fig); print(name, im.size, "placed height %.2f in" % (im.height / 600))
