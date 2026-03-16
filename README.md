# Nada

A collection of numerical methods and Physics-Informed Neural Networks (PINNs) for solving partial differential equations (PDEs).

## Contents

| File | Description |
|------|-------------|
| `PDE Numerical Solution.ipynb` | Classical finite-difference solutions to PDEs |
| `pinn_heat_pytorch.ipynb` | PINN solving the heat equation with PyTorch |
| `pinns_burger.ipynb` | PINN solving Burgers' equation |
| `Challenge/HW3.m` | MATLAB homework — numerical methods challenge |
| `wave_sim.py` | ASCII terminal animation of the 1-D wave equation |

## Wave Simulator

Run a live ASCII animation of the 1-D wave equation right in your terminal:

```bash
python wave_sim.py
```

The simulator uses a leapfrog finite-difference scheme to solve:

```
u_tt = c² u_xx,   u(0,t) = u(L,t) = 0
u(x,0) = sin(πx/L),   u_t(x,0) = 0
```

Press **Ctrl-C** to stop.

## What are PINNs?

Physics-Informed Neural Networks embed the governing PDE directly into the neural network loss function:

```
Loss = Loss_data + λ · Loss_PDE
```

This means the network learns to satisfy the physics of the problem, not just fit data points — enabling solutions even in data-sparse regimes.
