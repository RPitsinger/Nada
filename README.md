# Nada

A collection of scientific computing explorations — physics-informed neural networks, numerical PDE solvers, and a touch of beautiful chaos.

## Contents

| File | Description |
|------|-------------|
| `PDE Numerical Solution.ipynb` | Numerical methods for solving PDEs |
| `pinn_heat_pytorch.ipynb` | Physics-Informed Neural Network for the heat equation (PyTorch) |
| `pinns_burger.ipynb` | PINN solution to Burgers' equation |
| `lorenz_attractor.py` | Lorenz strange attractor visualization & butterfly effect demo |
| `Challenge/` | MATLAB challenge code |

## Lorenz Attractor

Run `python lorenz_attractor.py` to generate a visualization of the Lorenz strange attractor and a butterfly effect divergence plot.

The Lorenz system:

```
dx/dt = σ(y - x)
dy/dt = x(ρ - z) - y
dz/dt = xy - βz
```

With σ=10, ρ=28, β=8/3 — the system never repeats, yet never escapes. Pure chaos. 🦋