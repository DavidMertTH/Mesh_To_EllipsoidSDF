"""Compose the teaser from the Blender renders.

Left: bind pose; middle: two close-ups of the bind pose stacked (forearm and hand, hip); right: an
unseen pose.  Renders: renders/{tpose,arm,hip,<pose>}<suffix>.png (transparent background).

    python scripts/teaser_compose.py [suffix] [primitive count] [pose name] [output name]
    python scripts/teaser_compose.py 300 296 fight
    python scripts/teaser_compose.py 120 <count> fight teaser120
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "renders"
INK = "#120C10"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "text.color": INK})


def load(name, pad=10):
    img = plt.imread(R / f"{name}.png")
    alpha = img[..., 3]
    ys, xs = np.flatnonzero(alpha.max(1) > 0.02), np.flatnonzero(alpha.max(0) > 0.02)
    img = img[max(ys[0] - pad, 0):ys[-1] + pad, max(xs[0] - pad, 0):xs[-1] + pad]
    rgb, a = img[..., :3], img[..., 3:4]
    return rgb * a + (1 - a)                      # on white


SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""     # e.g. 300: renders/tpose300.png ...
COUNT = sys.argv[2] if len(sys.argv) > 2 else "195"
POSE = sys.argv[3] if len(sys.argv) > 3 else "fight"
OUT = sys.argv[4] if len(sys.argv) > 4 else "teaser"      # tex/fig/<OUT>.pdf
tpose, arm, hip, pose = (load(n + SUFFIX) for n in ("tpose", "arm", "hip", POSE))


def crop_aspect(img, aspect, center=0.55):
    """Trim rows so that width / height >= aspect (a close-up may be cut at top and bottom)."""
    h = int(round(img.shape[1] / aspect))
    if h >= img.shape[0]:
        return img
    top = int(np.clip(center * img.shape[0] - h / 2, 0, img.shape[0] - h))
    return img[top:top + h]


hip = crop_aspect(hip, 0.75, center=0.5)

W, HF = 7.0, 2.75                                  # figure size (in)
LABEL = 0.22                                       # label band under a panel (in)
TOP = 0.05
fig = plt.figure(figsize=(W, HF))


def place(img, x, y, h=None, w=None):
    """Axes for img with its lower-left corner at (x, y) in inches, given height or width."""
    ar = img.shape[1] / img.shape[0]
    w = h * ar if w is None else w
    h = w / ar if h is None else h
    ax = fig.add_axes([x / W, y / HF, w / W, h / HF])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    return ax, w, h


def label(x_center, y, text):
    fig.text(x_center / W, y / HF, text, ha="center", va="bottom", fontsize=7.5)


# outer panels: full height
H = HF - LABEL - TOP
ax_t, w_t, _ = place(tpose, 0.0, LABEL, h=H)
w_p = H * pose.shape[1] / pose.shape[0]
ax_p, _, _ = place(pose, W - w_p, LABEL, h=H)
label(w_t / 2, 0.04, f"(a) Bind pose, {COUNT} superquadrics")
label(W - w_p / 2, 0.04, "(d) Unseen pose")

# middle column: forearm and hand above, hip below, centered between the outer panels
x0, x1 = w_t + 0.12, W - w_p - 0.12
mid = (x0 + x1) / 2
w_arm = min(x1 - x0, 2.1)
h_arm = w_arm * arm.shape[0] / arm.shape[1]
h_hip = min(H - h_arm - LABEL - 0.12, w_arm * hip.shape[0] / hip.shape[1])
w_hip = h_hip * hip.shape[1] / hip.shape[0]
place(hip, mid - w_hip / 2, LABEL, h=h_hip)
label(mid, 0.04, "(c) Hip")
y_arm = LABEL + h_hip + LABEL + 0.06 + 0.5 * (H - h_arm - h_hip - LABEL - 0.06)  # spare height above
place(arm, mid - w_arm / 2, y_arm, w=w_arm)
label(mid, y_arm - LABEL + 0.04, "(b) Forearm and hand")

fig.savefig(PAPER / "tex" / "fig" / f"{OUT}.pdf", dpi=300)
fig.savefig(PAPER / "tex" / "fig" / f"{OUT}.png", dpi=160)
print(f"teaser: bind {w_t:.2f} in, arm {w_arm:.2f}x{h_arm:.2f} in, hip {w_hip:.2f}x{h_hip:.2f} in, pose {w_p:.2f} in")
