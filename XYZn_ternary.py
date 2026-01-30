#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from math import sqrt

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root
from scipy.integrate import solve_ivp
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection


# Parameters
up = 0.02
ua = 0.02
nu1 = 1.0
nu2 = 1.0 - nu1
epsilon = 0.1
theta = 3

SQ3_2 = sqrt(3) / 2.0


def compute_pgood(p, q, uaa, upp):
    eps_val = (1 - uaa) * (1 - upp) + uaa * upp
    pgoodGC = eps_val
    pgoodGD = uaa
    pgoodBC = p * (eps_val - uaa) + q * (1 - eps_val - uaa) + uaa
    pgoodBD = q * (1 - 2 * uaa) + uaa
    return pgoodGC, pgoodGD, pgoodBC, pgoodBD


def nsoln(uaa, upp, fXXX, fYYY, fZZZ, p, q):
    guess = [0.49] * 12
    f1X = f2X = fXXX
    f1Y = f2Y = fYYY
    f1Z = f2Z = fZZZ
    pgoodGC, pgoodGD, pgoodBC, pgoodBD = compute_pgood(p, q, uaa, upp)

    def equations(vars):
        (
            g11X, g12X, g21X, g22X,
            g11Y, g12Y, g21Y, g22Y,
            g11Z, g12Z, g21Z, g22Z
        ) = vars

        g11 = f1X * g11X + f1Y * g11Y + f1Z * g11Z
        g12 = f1X * g12X + f1Y * g12Y + f1Z * g12Z
        g21 = f2X * g21X + f2Y * g21Y + f2Z * g21Z
        g22 = f2X * g22X + f2Y * g22Y + f2Z * g22Z
        gbul1 = nu1 * g11 + nu2 * g21
        gbul2 = nu1 * g12 + nu2 * g22

        g11a1 = (
            nu1 * (f1X * g11X**2 + f1Y * g11Y**2 + f1Z * g11Z**2) +
            nu2 * (f2X * g21X**2 + f2Y * g21Y**2 + f2Z * g21Z**2)
        )
        g12a1 = (
            nu1 * (f1X * g12X * g11X + f1Y * g12Y * g11Y + f1Z * g12Z * g11Z) +
            nu2 * (f2X * g22X * g21X + f2Y * g22Y * g21Y + f2Z * g22Z * g21Z)
        )
        g21a1 = (
            nu1 * (f1X * g11X * g12X + f1Y * g11Y * g12Y + f1Z * g11Z * g12Z) +
            nu2 * (f2X * g21X * g22X + f2Y * g21Y * g22Y + f2Z * g21Z * g22Z)
        )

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
        "g11Z", "g12Z", "g21Z", "g22Z"
    ]
    return dict(zip(keys, sol.x))


def fsoln(fX, fY, n, b, c, p, q):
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

    fc = (1 - up) * (nu1 * f1X + nu2 * f2X + nu1 * f1Z * gbul1 + nu2 * f2Z * gbul2)
    ndot = epsilon * n * (1 - n) * ((theta + 1) * fc - 1)

    return fXdot, fYdot, ndot


def ode_system(t, y, b, c, p, q):
    fX, fY, n = y
    fZ = 1.0 - fX - fY
    if min(fX, fY, fZ) < 0 or not (0 <= n <= 1):
        return [0.0, 0.0, 0.0]
    try:
        return list(fsoln(fX, fY, n, b, c, p, q))
    except Exception:
        return [0.0, 0.0, 0.0]


def bary_to_xy(l, r, t):
    """Map barycentric coordinates (l,r,t) to 2D coordinates in an equilateral triangle."""
    x = r + 0.5 * t
    y = SQ3_2 * t
    return x, y


def draw_equilateral_prism(ax, face_color="#9E9E9E", edge_color="#555", alpha=0.06, lw=1.1):
    """Draw a triangular prism representing (simplex of strategies) × n."""
    Lx, Ly = bary_to_xy(1, 0, 0)   # ALLD
    Rx, Ry = bary_to_xy(0, 1, 0)   # ALLC
    Tx, Ty = bary_to_xy(0, 0, 1)   # DISC

    L, R, T = (Lx, Ly, 0.0), (Rx, Ry, 0.0), (Tx, Ty, 0.0)
    L2, R2, T2 = (Lx, Ly, 1.0), (Rx, Ry, 1.0), (Tx, Ty, 1.0)

    faces = [
        [L, R, T],
        [L2, R2, T2],
        [L, R, R2, L2],
        [R, T, T2, R2],
        [T, L, L2, T2],
    ]
    ax.add_collection3d(Poly3DCollection(
        faces, facecolors=face_color, edgecolors=edge_color, linewidths=lw, alpha=alpha
    ))

    edges = [(L, R), (R, T), (T, L), (L2, R2), (R2, T2), (T2, L2), (L, L2), (R, R2), (T, T2)]
    ax.add_collection3d(Line3DCollection(edges, colors=edge_color, linewidths=lw, alpha=0.9))

    ax.text(Lx - 0.03, Ly - 0.03, -0.03, "ALLD", ha="right", va="top")
    ax.text(Rx + 0.03, Ry - 0.03, -0.03, "ALLC", ha="left", va="top")
    ax.text(Tx, Ty + 0.03, -0.03, "DISC", ha="center", va="bottom")
    ax.text(Lx - 0.03, Ly - 0.03, 1.03, "$n$", ha="right", va="bottom")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, SQ3_2)
    ax.set_zlim(0, 1)


def plot_3d_trajectories_markers(b, c, p, q, initial_conditions=None):
    if initial_conditions is None:
        initial_conditions = [
            [1 / 4, 1 / 2, 0.5],
            [0.9, 0.05, 0.6],
            [1 / 3, 1 / 3, 0.8],
            [0.1, 0.2, 0.5],
            [0.2, 0.3, 0.3],
        ]

    fig = plt.figure(figsize=(9.5, 7.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass

    draw_equilateral_prism(ax, face_color="#9E9E9E", edge_color="#555", alpha=0.06, lw=1.1)

    n_traj = len(initial_conditions)
    cmap = plt.get_cmap("tab10" if n_traj <= 10 else "hsv")
    colors = [cmap(i / max(1, n_traj - 1)) for i in range(n_traj)]

    tmax = 500
    for idx, (fx0, fy0, n0) in enumerate(initial_conditions):
        y0 = [fx0, fy0, n0]
        sol = solve_ivp(
            ode_system, [0, tmax], y0,
            args=(b, c, p, q),
            max_step=0.1, rtol=1e-7, atol=1e-9
        )

        fX, fY, n = sol.y
        fZ = 1.0 - fX - fY
        mask = (fX >= 0) & (fY >= 0) & (fZ >= 0) & (n >= 0) & (n <= 1)
        if not np.any(mask):
            continue

        X = fX[mask] + 0.5 * fZ[mask]
        Y = SQ3_2 * fZ[mask]
        Z = n[mask]

        color = colors[idx]
        ax.plot(X, Y, Z, lw=2.2, alpha=0.95, color=color)

        tail = 30
        if len(X) > tail:
            xe, ye, ze = np.mean(X[-tail:]), np.mean(Y[-tail:]), np.mean(Z[-tail:])
        else:
            xe, ye, ze = X[-1], Y[-1], Z[-1]
        ax.scatter(xe, ye, ze, color=color, s=80, zorder=6)

    ax.view_init(elev=25, azim=-90)
    plt.tight_layout()
    plt.show()

    base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    p_tag = str(p).replace(".", "p")
    q_tag = str(q).replace(".", "p")
    out_png = os.path.join(base, f"XYZn_ternary_p{p_tag}q{q_tag}.png")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    print("Saved:", out_png)

    return fig, ax


if __name__ == "__main__":
    plot_3d_trajectories_markers(b=3, c=1, p=0, q=0)
