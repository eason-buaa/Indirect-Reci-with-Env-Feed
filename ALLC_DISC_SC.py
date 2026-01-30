import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =============================
# Parameters
b = 1.01
c = 1
u_x = 0.02
u_a = 0.02
eps = (1 - u_x) * (1 - u_a) + u_x * u_a

# =============================
# SC norm parameters
p = 1
q = 0

# Reputation-update probabilities for interacting with a bad recipient
P_BC = p * (eps - u_a) + q * (1 - eps - u_a) + u_a
P_BD = q * (1 - 2 * u_a) + u_a


def fZ(n):
    """Interior equilibrium line f_Z(n)."""
    return (c / b) * (2 * n - 1) / (P_BC - P_BD)


# =============================
# Sample n on a uniform grid
n_vals = np.round(np.arange(0, 1.0001, 0.05), 2)  # includes 0 and 1
fz_vals = fZ(n_vals)

# Stable interior line exists only when 0 < fZ < 1
mask_line = (fz_vals > 0) & (fz_vals < 1)

# Boundary stability when the interior line is stable:
# - If fZ <= 0: f=0 stable, f=1 unstable
# - If 0 < fZ < 1: interior stable, both boundaries unstable
# - If fZ >= 1: f=1 stable, f=0 unstable
stable0 = (fz_vals <= 0)
stable1 = (fz_vals >= 1)

# =============================
# Figure
fig_w, fig_h = 6, 6
fig, ax = plt.subplots(figsize=(fig_w, fig_h))

# =============================
# Draw vertical flow arrows pointing toward the stable set
y0, y1 = 0.02, 0.98
arrow_ns = np.round(np.arange(0.1, 1.0001, 0.2), 2)
arrowprops_gray = dict(arrowstyle="->", lw=2, mutation_scale=18, color="gray")

for n in arrow_ns:
    f = float(fZ(n))

    if 0 < f < 1:
        # Converge to the stable interior line f
        gap = 0.02  # keep a small gap so arrows do not cover the marker

        # Lower part: arrow up toward f - gap
        y_end_low = max(y0, f - gap)
        if y_end_low > y0:
            ax.annotate("", xy=(n, y_end_low), xytext=(n, y0),
                        arrowprops=arrowprops_gray, zorder=2)

        # Upper part: arrow down toward f + gap
        y_end_high = min(y1, f + gap)
        if y1 > y_end_high:
            ax.annotate("", xy=(n, y_end_high), xytext=(n, y1),
                        arrowprops=arrowprops_gray, zorder=2)

    else:
        # No interior line within [0, 1]: flow goes to the stable boundary
        if f <= 0:
            ax.annotate("", xy=(n, y0), xytext=(n, y1),
                        arrowprops=arrowprops_gray, zorder=2)
        else:
            ax.annotate("", xy=(n, y1), xytext=(n, y0),
                        arrowprops=arrowprops_gray, zorder=2)

# =============================
# Markers

# Stable interior line (filled yellow circles)
ax.scatter(n_vals[mask_line], fz_vals[mask_line],
           s=100, facecolors="gold", edgecolors="gold", linewidths=1.0, zorder=4)

# Boundary f=0 (blue): filled if stable, hollow if unstable
ax.scatter(n_vals[stable0], np.zeros_like(n_vals[stable0]),
           s=100, facecolors="blue", edgecolors="blue", linewidths=1.2, zorder=5)
ax.scatter(n_vals[~stable0], np.zeros_like(n_vals[~stable0]),
           s=100, facecolors="none", edgecolors="blue", linewidths=2.0, zorder=5)

# Boundary f=1 (green): filled if stable, hollow if unstable
ax.scatter(n_vals[stable1], np.ones_like(n_vals[stable1]),
           s=100, facecolors="green", edgecolors="green", linewidths=1.2, zorder=5)
ax.scatter(n_vals[~stable1], np.ones_like(n_vals[~stable1]),
           s=100, facecolors="none", edgecolors="green", linewidths=2.0, zorder=5)

# =============================
# Axes styling
pad = 0.03
ax.set_xlim(-pad, 1 + pad)
ax.set_ylim(-pad, 1 + pad)
ax.grid(False)

for spine in ax.spines.values():
    spine.set_linewidth(2.0)
ax.tick_params(axis="both", which="both", labelsize=16, width=2.0, length=6)

plt.tight_layout()

# =============================
# Save to the directory of the current .py file (fallback to cwd for notebooks)
try:
    save_dir = Path(__file__).resolve().parent
except NameError:
    save_dir = Path.cwd()

b_tag = str(b).replace(".", "p")
outname = f"ALLC_vs_DISC_SC_b{b_tag}.png"
outpath = save_dir / outname

plt.savefig(outpath, dpi=300, bbox_inches="tight")
print("Saved to:", outpath)

plt.show()
