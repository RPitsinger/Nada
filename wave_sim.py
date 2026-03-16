"""
wave_sim.py — ASCII terminal animation of the 1-D wave equation.

  u_tt = c² u_xx,  u(0,t)=u(L,t)=0
  u(x,0) = sin(πx/L),  u_t(x,0) = 0

Run:  python wave_sim.py
Press Ctrl-C to quit.
"""

import math
import os
import time

# ── simulation parameters ────────────────────────────────────────────────────
L      = 1.0        # domain length
c      = 1.0        # wave speed
nx     = 79         # spatial grid points (fits most terminals)
nt     = 2_000      # max time steps
dt     = 0.005      # time step  (CFL: c*dt/dx < 1)
dx     = L / (nx - 1)

CHARS  = " ·:;+=xX$&#@"   # density ramp (dark → bright)
HEIGHT = 20                # terminal rows used for the wave

# ── initial conditions ───────────────────────────────────────────────────────
def make_grid():
    u = [math.sin(math.pi * i * dx / L) for i in range(nx)]
    return u

def step(u_prev, u_curr, r2):
    """Leapfrog finite-difference update."""
    u_next = [0.0] * nx
    for i in range(1, nx - 1):
        u_next[i] = (2 * u_curr[i] - u_prev[i]
                     + r2 * (u_curr[i+1] - 2*u_curr[i] + u_curr[i-1]))
    return u_next

def render(u, t):
    """Map the 1-D field to a 2-D ASCII canvas."""
    rows = [[" "] * nx for _ in range(HEIGHT)]
    mid  = HEIGHT // 2

    for col, val in enumerate(u):
        # map val in [-1,1] → row index
        row = mid - int(val * (HEIGHT // 2 - 1))
        row = max(0, min(HEIGHT - 1, row))

        # intensity drives char choice
        intensity = int(abs(val) * (len(CHARS) - 1))
        char = CHARS[intensity]
        rows[row][col] = char

    lines = ["".join(row) for row in rows]
    header = f"  1-D Wave Equation   c={c}   t={t*dt:.3f}s   (Ctrl-C to quit)"
    separator = "─" * nx
    return "\n".join([header, separator] + lines + [separator])

# ── main loop ────────────────────────────────────────────────────────────────
def main():
    r2 = (c * dt / dx) ** 2

    u_curr = make_grid()
    # first step: u_prev ≈ u_curr (zero initial velocity)
    u_prev = u_curr[:]

    os.system("clear")
    try:
        for t in range(nt):
            u_next = step(u_prev, u_curr, r2)
            frame  = render(u_curr, t)

            # move cursor to top-left without clearing (flicker-free)
            print("\033[H" + frame, end="", flush=True)

            u_prev = u_curr
            u_curr = u_next
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\n\nStopped. Physics was fun while it lasted. 🌊")

if __name__ == "__main__":
    main()
