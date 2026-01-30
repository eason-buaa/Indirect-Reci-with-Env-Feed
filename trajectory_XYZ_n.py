import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from math import sqrt


# Global parameters
up = 0.02
ua = 0.02
nu1 = 1.0
nu2 = 1.0 - nu1
epsilon = 0.1
theta = 0.5


def compute_pgood(p, q, uaa, upp):
    """Compute reputation-update probabilities (good reputation) under errors."""
    eps_val = (1 - uaa) * (1 - upp) + uaa * upp
    pgoodGC = eps_val
    pgoodGD = uaa
    pgoodBC = p * (eps_val - uaa) + q * (1 - eps_val - uaa) + uaa
    pgoodBD = q * (1 - 2 * uaa) + uaa
    return pgoodGC, pgoodGD, pgoodBC, pgoodBD


def nsoln(uaa, upp, fXXX, fYYY, fZZZ, p, q):
    """Solve the self-consistency equations for reputation states (g-variables)."""
    guess = [0.49] * 12
    f1X = f2X = fXXX
    f1Y = f2Y = fYYY
    f1Z = f2Z = fZZZ

    pgoodGC, pgoodGD, pgoodBC, pgoodBD = compute_pgood(p, q, uaa, upp)

    def equations(vars):
        g11X, g12X, g21X, g22X, g11Y, g12Y, g21Y, g22Y, g11Z, g12Z, g21Z, g22Z = vars

        g11 = f1X * g11X + f1Y * g11Y + f1Z * g11Z
        g12 = f1X * g12X + f1Y * g12Y + f1Z * g12Z
        g21 = f2X * g21X + f2Y * g21Y + f2Z * g21Z
        g22 = f2X * g22X + f2Y * g22Y + f2Z * g22Z
        gbul1 = nu1 * g11 + nu2 * g21
        gbul2 = nu1 * g12 + nu2 * g22

        g11a1 = (nu1 * (f1X * g11X**2 + f1Y * g11Y**2 + f1Z * g11Z**2) +
                 nu2 * (f2X * g21X**2 + f2Y * g21Y**2 + f2Z * g21Z**2))
        g12a1 = (nu1 * (f1X * g12X * g11X + f1Y * g12Y * g11Y + f1Z * g12Z * g11Z) +
                 nu2 * (f2X * g22X * g21X + f2Y * g22Y * g21Y + f2Z * g22Z * g21Z))
        g21a1 = (nu1 * (f1X * g11X * g12X + f1Y * g11Y * g12Y + f1Z * g11Z * g12Z) +
                 nu2 * (f2X * g21X * g22X + f2Y * g21Y * g22Y + f2Z * g21Z * g22Z))

        g12b1 = gbul2 - g12a1
        g12c1 = gbul1 - g12a1
        g12d1 = 1 - gbul2 - gbul1 + g12a1
        g21b1 = gbul1 - g21a1
        g21c1 = gbul2 - g21a1
        g21d1 = 1 - gbul1 - gbul2 + g21a1

        return [
            g11X - (gbul1 * pgoodGC + (1 - gbul1) * pgoodBC),
            g12X - (gbul2 * pgoodGC + (1 - gbul2) * pgoodBC),
            g21X - (gbul1 * pgoodGC + (1 - gbul1) * pgoodBC),
            g22X - (gbul2 * pgoodGC + (1 - gbul2) * pgoodBC),

            g11Y - (gbul1 * pgoodGD + (1 - gbul1) * pgoodBD),
            g12Y - (gbul2 * pgoodGD + (1 - gbul2) * pgoodBD),
            g21Y - (gbul1 * pgoodGD + (1 - gbul1) * pgoodBD),
            g22Y - (gbul2 * pgoodGD + (1 - gbul2) * pgoodBD),

            g11Z - (gbul1 * pgoodGC + (1 - gbul1) * pgoodBD),
            g12Z - (g12a1 * pgoodGC + g12b1 * pgoodGD + g12c1 * pgoodBC + g12d1 * pgoodBD),
            g21Z - (g21a1 * pgoodGC + g21b1 * pgoodGD + g21c1 * pgoodBC + g21d1 * pgoodBD),
            g22Z - (gbul2 * pgoodGC + (1 - gbul2) * pgoodBD),
        ]

    sol = root(equations, guess, method="hybr")
    if not sol.success:
        raise RuntimeError(f"Root finding failed: {sol.message}")

    keys = [
        "g11X", "g12X", "g21X", "g22X",
        "g11Y", "g12Y", "g21Y", "g22Y",
        "g11Z", "g12Z", "g21Z", "g22Z",
    ]
    return dict(zip(keys, sol.x))


def fsoln(fX, fY, n, b, c, p, q, need_fc=False):
    """Compute derivatives (replicator + environmental feedback); optionally return fc."""
    fZ = 1.0 - fX - fY
    repsoln = nsoln(ua, up, fX, fY, fZ, p, q)

    f1X = f2X = fX
    f1Y = f2Y = fY
    f1Z = f2Z = fZ

    g11 = f1X * repsoln["g11X"] + f1Y * repsoln["g11Y"] + f1Z * repsoln["g11Z"]
    g12 = f1X * repsoln["g12X"] + f1Y * repsoln["g12Y"] + f1Z * repsoln["g12Z"]
    g21 = f2X * repsoln["g21X"] + f2Y * repsoln["g21Y"] + f2Z * repsoln["g21Z"]
    g22 = f2X * repsoln["g22X"] + f2Y * repsoln["g22Y"] + f2Z * repsoln["g22Z"]
    gbul1 = nu1 * g11 + nu2 * g21
    gbul2 = nu1 * g12 + nu2 * g22

    pi1X = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g11X"]) + nu2 * (f2X + f2Z * repsoln["g12X"])) - n * c)
    pi2X = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g21X"]) + nu2 * (f2X + f2Z * repsoln["g22X"])) - n * c)
    pi1Y = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g11Y"]) + nu2 * (f2X + f2Z * repsoln["g12Y"])) - (1 - n) * c)
    pi2Y = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g21Y"]) + nu2 * (f2X + f2Z * repsoln["g22Y"])) - (1 - n) * c)
    pi1Z = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g11Z"]) + nu2 * (f2X + f2Z * repsoln["g12Z"])) - n * c * gbul1 - (1 - n) * (1 - gbul1) * c)
    pi2Z = (1 - up) * (b * (nu1 * (f1X + f1Z * repsoln["g21Z"]) + nu2 * (f2X + f2Z * repsoln["g22Z"])) - n * c * gbul2 - (1 - n) * (1 - gbul2) * c)

    pi = (nu1 * (f1X * pi1X + f1Y * pi1Y + f1Z * pi1Z) +
          nu2 * (f2X * pi2X + f2Y * pi2Y + f2Z * pi2Z))
    piX = nu1 * pi1X + nu2 * pi2X
    piY = nu1 * pi1Y + nu2 * pi2Y
    piZ = nu1 * pi1Z + nu2 * pi2Z

    fXdot = fX * (piX - pi)
    fYdot = fY * (piY - pi)
    fZdot = fZ * (piZ - pi)

    fc = (1 - up) * (nu1 * f1X + nu2 * f2X + nu1 * f1Z * gbul1 + nu2 * f2Z * gbul2)
    ndot = epsilon * n * (1 - n) * ((theta + 1) * fc - 1)

    if need_fc:
        return fXdot, fYdot, fZdot, ndot, fc
    return fXdot, fYdot, fZdot, ndot


def ode_system(t, y, b, c, p, q):
    """ODE system for (fX, fY, n); returns zeros when leaving the feasible region."""
    fX, fY, n = y
    fZ = 1.0 - fX - fY
    if min(fX, fY, fZ) < 0 or not (0 <= n <= 1):
        return [0.0, 0.0, 0.0]
    try:
        fXdot, fYdot, _, ndot = fsoln(fX, fY, n, b, c, p, q)
    except Exception:
        return [0.0, 0.0, 0.0]
    return [fXdot, fYdot, ndot]


def _barycentric_to_cartesian(l, r, t):
    """Map barycentric coords (l,r,t) to 2D coords in an equilateral triangle."""
    x = r + 0.5 * t
    y = (sqrt(3) / 2.0) * t
    return x, y


def _plot_ternary_from_arrays(fX, fY, n, title=None):
    """Plot a ternary trajectory (ALLD–ALLC–DISC) colored by n."""
    fX = np.asarray(fX)
    fY = np.asarray(fY)
    n = np.asarray(n)
    fZ = 1.0 - fX - fY

    l, r, t = fY, fX, fZ
    x, y = _barycentric_to_cartesian(l, r, t)

    fig, ax = plt.subplots(figsize=(8, 8))

    # Remove the outer rectangular frame
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("none")
    ax.set_xticks([])
    ax.set_yticks([])

    # Triangle outline and vertex labels
    A = (0.0, 0.0)                 # ALLD
    B = (1.0, 0.0)                 # ALLC
    C = (0.5, sqrt(3) / 2.0)       # DISC
    ax.plot([A[0], B[0]], [A[1], B[1]], color="black", linewidth=1.5)
    ax.plot([B[0], C[0]], [B[1], C[1]], color="black", linewidth=1.5)
    ax.plot([C[0], A[0]], [C[1], A[1]], color="black", linewidth=1.5)
    ax.text(A[0] - 0.03, A[1] - 0.03, "ALLD", ha="right", va="top")
    ax.text(B[0] + 0.03, B[1] - 0.03, "ALLC", ha="left", va="top")
    ax.text(C[0], C[1] + 0.03, "DISC", ha="center", va="bottom")

    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(0, 1)

    # Color each line segment by n
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, norm=norm)
    lc.set_array(n)
    lc.set_linewidth(2.0)
    ax.add_collection(lc)

    sc = ax.scatter(x, y, c=n, s=14, cmap=cmap, vmin=0, vmax=1, zorder=3)

    # Endpoint marker
    ax.scatter([x[-1]], [y[-1]],
               s=120, c=[n[-1]], cmap=cmap, vmin=0, vmax=1,
               edgecolors="black", linewidths=0.9, zorder=6)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, sqrt(3) / 2.0 + 0.05)

    # If you want a compact colorbar, uncomment and adjust:
    # from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    # cax = inset_axes(ax, width="2.8%", height="55%", loc="center right", borderpad=1.2)
    # cbar = fig.colorbar(sc, cax=cax)
    # cbar.set_label("Environment n")
    # cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    # cbar.outline.set_linewidth(0.8)

    if title is not None:
        ax.set_title(title)

    return fig, ax


def plot_time_series_single_trajectory(b, c, p, q, y0=None, tmax=200):
    """Simulate a single initial condition and plot fX, fY, fZ, n, and fc over time."""
    if y0 is None:
        y0 = [0.3, 0.6, 0.1]

    sol = solve_ivp(
        ode_system, [0, tmax], y0,
        args=(b, c, p, q),
        max_step=0.01, rtol=1e-7, atol=1e-9
    )
    t = sol.t
    fX, fY, n = sol.y
    fZ = 1.0 - fX - fY

    # Compute fc along the trajectory
    fc = []
    for xi, yi, ni in zip(fX, fY, n):
        try:
            _, _, _, _, fc_val = fsoln(xi, yi, ni, b, c, p, q, need_fc=True)
        except Exception:
            fc_val = np.nan
        fc.append(fc_val)
    fc = np.asarray(fc)

    plt.figure(figsize=(12, 8))
    plt.plot(t, fX, label="$f_X$ (ALLC)", linewidth=4)
    plt.plot(t, fY, label="$f_Y$ (ALLD)", linewidth=4)
    plt.plot(t, fZ, label="$f_Z$ (DISC)", linewidth=4)
    plt.plot(t, fc, label="Cooperation rate $f_c$", linestyle="--", linewidth=4)
    plt.plot(t, n, label="Environment $n$", linestyle=":", linewidth=4)

    plt.xlabel("Generation", fontsize=14)
    plt.ylabel("Value", fontsize=14)
    plt.title("Numerical simulation", fontsize=16)
    plt.grid(True)
    plt.tight_layout()
    plt.ylim(-0.02, 1.02)

    _plot_ternary_from_arrays(fX, fY, n, title="Ternary trajectory (colored by n)")
    plt.show()


if __name__ == "__main__":
    # Adjust y0 for different initial conditions
    plot_time_series_single_trajectory(b=3, c=1, p=1, q=0, y0=[1/4, 1/2, 0.5], tmax=500)
