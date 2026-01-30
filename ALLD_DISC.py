import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =============================
# Parameters
b = 3
c = 1
u_x = 0.02
u_a = 0.02
eps = (1 - u_x) * (1 - u_a) + u_x * u_a


def fZ(n):
    """Interior threshold f_Z(n)."""
    return (c / b) * (2 * n - 1) / (eps - u_a)


# =============================
# Sample n on a uniform grid
n_vals = np.round(np.arange(0, 1.0001, 0.05), 2)  # includes 0 and 1
fz_vals = fZ(n_vals)

# Interior unstable equilibrium exists only when 0 < fZ < 1
mask_int = (fz_vals > 0) & (fz_vals < 1)

# Boundary stability summary:
# - If fZ <= 0: no interior threshold; f=1 stable, f=0 unstable
# - If 0 < fZ < 1: interior unstable threshold; both boundaries stable
# - If fZ >= 1: f=0 stable, f=1 unstable (rare for current parameters)
stable0 = np.where(fz_vals <= 0, False, True)  # stability at f=0
stable1 = np.where(fz_vals >= 1, False, True)  # stability at f=1

# =============================
# Figure size
fig_w, fig_h = 6, 6
fig, ax = plt.subplots(figsize=(fig_w, fig_h))

# =============================
# Draw vertical flow arrows (fixed length) at selected n values
y0, y1 = 0.02, 0.98
arrow_ns = np.round(np.arange(0.1, 1.0001, 0.2), 2)

for n in arrow_ns:
    f = float(fZ(n))

    if 0 < f < 1:
        # Bistable: below the unstable threshold -> f=0; above -> f=1
        gap = 0.02  # keep a small gap around the unstable point
        y_low_top = max(y0, f - gap)
        y_high_bot = min(y1, f + gap)

        # Downward arrow: lower region -> f=0
        if y_low_top > y0:
            ax.annotate(
                "", xy=(n, y0), xytext=(n, y_low_top),
                arrowprops=dict(arrowstyle="->", lw=2, mutation_scale=18, color="gray"),
                zorder=2
            )

        # Upward arrow: upper region -> f=1
        if y1 > y_high_bot:
            ax.annotate(
                "", xy=(n, y1), xytext=(n, y_high_bot),
                arrowprops=dict(arrowstyle="->", lw=2, mutation_scale=18, color="gray"),
                zorder=2
            )

    else:
        # No interior threshold: flow goes from the unstable boundary to the stable boundary
        if f <= 0:
            ax.annotate(
                "", xy=(n, y1), xytext=(n, y0),
                arrowprops=dict(arrowstyle="->", lw=2, mutation_scale=18, color="gray"),
                zorder=2
            )
        else:
            ax.annotate(
                "", xy=(n, y0), xytext=(n, y1),
                arrowprops=dict(arrowstyle="->", lw=2, mutation_scale=18, color="gray"),
                zorder=2
            )

# Interior unstable points: hollow yellow circles
ax.scatter(
    n_vals[mask_int], fz_vals[mask_int],
    s=100, facecolors="none", edgecolors="gold", linewidths=2.0, zorder=4,
    label="Unstable (interior)"
)

# Boundary f=0: red (filled if stable, hollow if unstable)
ax.scatter(
    n_vals[stable0], np.zeros_like(n_vals[stable0]),
    s=98, facecolors="red", edgecolors="red", linewidths=1.2, zorder=5,
    label="Stable at f=0"
)
ax.scatter(
    n_vals[~stable0], np.zeros_like(n_vals[~stable0]),
    s=98, facecolors="none", edgecolors="red", linewidths=2.0, zorder=5,
    label="Unstable at f=0"
)

# Boundary f=1: green (filled if stable, hollow if unstable)
ax.scatter(
    n_vals[stable1], np.ones_like(n_vals[stable1]),
    s=98, facecolors="green", edgecolors="green", linewidths=1.2, zorder=5,
    label="Stable at f=1"
)
ax.scatter(
    n_vals[~stable1], np.ones_like(n_vals[~stable1]),
    s=98, facecolors="none", edgecolors="green", linewidths=2.0, zorder=5,
    label="Unstable at f=1"
)

# =============================
# Expand axes slightly so boundary markers are fully visible
pad = 0.03
ax.set_xlim(-pad, 1 + pad)
ax.set_ylim(-pad, 1 + pad)

ax.grid(False)

# Thicker spines and ticks for better visibility
for spine in ax.spines.values():
    spine.set_linewidth(2.0)

ax.tick_params(axis="both", which="both", labelsize=16, width=2.0, length=6)

plt.tight_layout()

# =============================
# Save to the directory of the current .py file
save_dir = Path(__file__).resolve().parent
b_tag = str(b).replace(".", "p")
outname = f"ALLD_vs_DISC_b{b_tag}.png"
outpath = save_dir / outname

plt.savefig(outpath, dpi=300, bbox_inches="tight")
print("Saved to:", outpath)
