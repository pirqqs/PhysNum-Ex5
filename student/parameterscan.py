import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


fig_dir = Path(__file__).resolve().parent / "figures_a"

L = 20.0
u = 6.0
A = 1.0
omega = 5.0
beta = 0.9


def solve(nx, tfin, bc_r, stride=1):
    dx = L / nx
    dt = beta * dx / u
    x = np.linspace(0.0, L, nx + 1)
    fnow = np.zeros(nx + 1)
    fpast = np.zeros(nx + 1)
    frames = []
    times = []

    for n in range(int(np.ceil(tfin / dt)) + 1):
        t = n * dt
        if n % stride == 0:
            times.append(t)
            frames.append(fnow.copy())

        fnext = np.empty_like(fnow)
        fnext[1:-1] = (
            2.0 * (1.0 - beta * beta) * fnow[1:-1]
            - fpast[1:-1]
            + beta * beta * (fnow[2:] + fnow[:-2])
        )
        fnext[0] = A * np.sin(omega * (t + dt))

        if bc_r == "fixe":
            fnext[-1] = 0.0
        elif bc_r == "libre":
            fnext[-1] = fnext[-2]
        else:
            fnext[-1] = fnow[-1] - beta * (fnow[-1] - fnow[-2])

        fpast = fnow
        fnow = fnext

    return x, np.array(times), np.array(frames)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(fig_dir / name, dpi=200)
    plt.close(fig)


def plot_xt(bc_r):
    x, t, f = solve(400, 4.0 * L / u, bc_r, stride=4)
    vmax = np.max(np.abs(f))

    fig, ax = plt.subplots()
    im = ax.imshow(
        f,
        origin="lower",
        aspect="auto",
        extent=[x[0], x[-1], t[0], t[-1]],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    fig.colorbar(im, ax=ax, label="f(x,t)")
    save(fig, f"reflexion_{bc_r}.png")


def value_at(x, t, f, x0, t0):
    values = np.array([np.interp(x0, x, row) for row in f])
    return np.interp(t0, t, values)


def plot_convergence():
    x0 = 5.0
    t0 = 1.5
    exact = A * np.sin(omega * (t0 - x0 / u))
    nxs = np.array([50, 100, 200, 400, 800])
    dxs = L / nxs
    errors = []

    for nx in nxs:
        x, t, f = solve(int(nx), 1.6, "sortie")
        errors.append(abs(value_at(x, t, f, x0, t0) - exact))

    fig, ax = plt.subplots()
    ax.loglog(dxs, errors, "o-")
    ax.set_xlabel(r"$\Delta x$")
    ax.set_ylabel("erreur")
    save(fig, "convergence.png")


def main():
    fig_dir.mkdir(exist_ok=True)
    for bc_r in ["fixe", "libre", "sortie"]:
        plot_xt(bc_r)
    plot_convergence()


if __name__ == "__main__":
    main()
