"""
Lorenz Attractor Visualization
================================
The Lorenz system is a set of chaotic differential equations that describe
atmospheric convection. It's famous for producing a butterfly-shaped
"strange attractor" — a hallmark of chaos theory.

    dx/dt = σ(y - x)
    dy/dt = x(ρ - z) - y
    dz/dt = xy - βz

Classic parameters: σ=10, ρ=28, β=8/3
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def lorenz(x, y, z, sigma=10.0, rho=28.0, beta=8/3):
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return dx, dy, dz


def integrate(x0, y0, z0, dt=0.01, n_steps=10000):
    xs, ys, zs = [x0], [y0], [z0]
    x, y, z = x0, y0, z0
    for _ in range(n_steps):
        dx, dy, dz = lorenz(x, y, z)
        x += dx * dt
        y += dy * dt
        z += dz * dt
        xs.append(x)
        ys.append(y)
        zs.append(z)
    return np.array(xs), np.array(ys), np.array(zs)


def main():
    # Integrate two trajectories with nearly identical initial conditions
    xs1, ys1, zs1 = integrate(0.0, 1.0, 1.05)
    xs2, ys2, zs2 = integrate(0.0, 1.0, 1.05001)  # butterfly effect demo

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor('#0d0d0d')

    # --- 3D attractor ---
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.set_facecolor('#0d0d0d')

    n = len(xs1)
    colors = plt.cm.plasma(np.linspace(0, 1, n))
    for i in range(n - 1):
        ax1.plot(xs1[i:i+2], ys1[i:i+2], zs1[i:i+2],
                 color=colors[i], lw=0.4, alpha=0.8)

    ax1.set_title("Lorenz Strange Attractor", color='white', fontsize=12, pad=10)
    ax1.set_xlabel("X", color='grey', fontsize=8)
    ax1.set_ylabel("Y", color='grey', fontsize=8)
    ax1.set_zlabel("Z", color='grey', fontsize=8)
    for pane in [ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor('grey')
    ax1.tick_params(colors='grey', labelsize=6)

    # --- Butterfly effect: divergence of two close trajectories ---
    ax2 = fig.add_subplot(122)
    ax2.set_facecolor('#0d0d0d')

    t = np.arange(len(xs1)) * 0.01
    dist = np.sqrt((xs1 - xs2)**2 + (ys1 - ys2)**2 + (zs1 - zs2)**2)

    ax2.semilogy(t, dist, color='#ff6b6b', lw=1.2)
    ax2.set_title("Butterfly Effect: Trajectory Divergence", color='white', fontsize=12)
    ax2.set_xlabel("Time", color='grey')
    ax2.set_ylabel("Distance between trajectories (log)", color='grey')
    ax2.tick_params(colors='grey')
    ax2.spines[:].set_color('grey')
    ax2.grid(True, alpha=0.2, color='grey')

    plt.tight_layout()
    plt.savefig("lorenz_attractor.png", dpi=150, bbox_inches='tight',
                facecolor='#0d0d0d')
    print("Saved lorenz_attractor.png")

    # Print some chaos facts
    print("\n🦋 The Lorenz Attractor")
    print("=" * 40)
    print(f"σ (sigma) = 10   — Prandtl number")
    print(f"ρ (rho)   = 28   — Rayleigh number ratio")
    print(f"β (beta)  = 8/3  — geometric factor")
    print(f"\nLyapunov exponent ≈ 0.9056")
    print(f"Doubling time     ≈ {np.log(2) / 0.9056:.3f} time units")
    print(f"\nInitial separation: 1e-5  →  Final separation: {dist[-1]:.2f}")
    print("Chaos confirmed. 🌀")


if __name__ == "__main__":
    main()
