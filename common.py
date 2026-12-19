"""
Shared helpers for train_pinn.py, train_deeponet.py and train_fno.py.

Problem (identical for all three methods):
    u_t + u u_x = nu u_xx,   x in [-1, 1],  t in [0, 1],  nu = 0.01/pi
    u(x, 0) = -sin(pi x),    u(-1, t) = u(1, t) = 0

Every method is evaluated on the same grid and saves one .npz file in runs/,
which compare_results.py then reads.
"""
import os
import time

import numpy as np

NU = 0.01 / np.pi
L = 2.0                                   # domain length
NX = 256                                  # evaluation grid (also the number of DeepONet sensors)
NT = 21                                   # time snapshots between 0 and 1
X_GRID = np.linspace(-1, 1, NX, endpoint=False)
T_GRID = np.linspace(0, 1, NT)
RUNS = "runs"


def solve_burgers(u0, nu=NU, t_out=T_GRID, length=L, dt=5e-4):
    """Pseudo-spectral solver (FFT in space, integrating-factor RK4 in time, 2/3 dealiasing).
    u0: (n, nx) -> (n, len(t_out), nx).  Used ONLY to create training data for DeepONet/FNO."""
    n, nx = u0.shape
    modes = np.fft.rfftfreq(nx, d=1.0 / nx)
    k = 2 * np.pi * modes / length
    lin = -nu * k ** 2
    dealias = (modes < (2.0 / 3.0) * modes.max()).astype(float)

    def nonlin(v):
        u = np.fft.irfft(v, n=nx, axis=1)
        return -0.5j * k * np.fft.rfft(u * u, axis=1) * dealias

    E = np.exp(lin * dt / 2)
    E2 = E ** 2
    v = np.fft.rfft(u0, axis=1)
    out = np.zeros((n, len(t_out), nx))
    out[:, 0] = u0
    steps = int(round((t_out[1] - t_out[0]) / dt))
    for i in range(1, len(t_out)):
        for _ in range(steps):
            a = dt * nonlin(v)
            b = dt * nonlin(E * (v + a / 2))
            c = dt * nonlin(E * v + b / 2)
            d = dt * nonlin(E2 * v + E * c)
            v = E2 * v + (E2 * a + 2 * E * (b + c) + d) / 6
        out[:, i] = np.fft.irfft(v, n=nx, axis=1)
    return out


def random_initial_conditions(n, rng):
    """Smooth random periodic functions on [-1, 1) with max |u0| between 0.5 and 1."""
    m = np.arange(NX // 2 + 1)
    spectrum = (1.0 + (m / 3.0) ** 2) ** (-1.5)
    spectrum[0] = 0.0
    coef = (rng.standard_normal((n, m.size)) + 1j * rng.standard_normal((n, m.size))) * spectrum
    u0 = np.fft.irfft(coef, n=NX, axis=1)
    u0 /= np.abs(u0).max(axis=1, keepdims=True)
    u0 *= rng.uniform(0.5, 1.0, size=(n, 1))
    return u0


def load_or_make_dataset(n_train=1000, n_test=200, seed=0):
    """DeepONet and FNO train on the SAME data. It is generated once and cached in runs/data.npz,
    together with the time it took (so data-generation time is reported consistently)."""
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"data_{n_train}_{n_test}_{seed}.npz")
    if os.path.exists(path):
        d = np.load(path)
        print(f"Loaded cached dataset {path} (generation took {float(d['gen_time']):.1f} s)")
        return d["u0_tr"], d["y_tr"], d["u0_te"], d["y_te"], float(d["gen_time"])
    rng = np.random.default_rng(seed)
    print(f"Generating {n_train} training + {n_test} test solutions with the numerical solver...", flush=True)
    u0_tr = random_initial_conditions(n_train, rng)
    t0 = time.perf_counter()
    y_tr = solve_burgers(u0_tr)
    gen_time = time.perf_counter() - t0
    u0_te = random_initial_conditions(n_test, rng)
    y_te = solve_burgers(u0_te)
    np.savez(path, u0_tr=u0_tr, y_tr=y_tr, u0_te=u0_te, y_te=y_te, gen_time=gen_time)
    print(f"  done: training data took {gen_time:.1f} s")
    return u0_tr, y_tr, u0_te, y_te, gen_time


def save_run(name, pred, train_time, infer_time, data_time, operator, params, test_rel_l2=None):
    """pred: (NT, NX) prediction for u0 = -sin(pi x) on (T_GRID, X_GRID)."""
    os.makedirs(RUNS, exist_ok=True)
    extra = {} if test_rel_l2 is None else {"test_rel_l2": test_rel_l2}
    path = os.path.join(RUNS, f"{name.lower()}.npz")
    np.savez(path, name=name, pred=pred, x=X_GRID, t=T_GRID, train_time=train_time, infer_time=infer_time,
             data_time=data_time, operator=int(operator), params=params, **extra)
    print(f"Saved {path}  (train {train_time:.1f} s, data {data_time:.1f} s, inference {infer_time * 1000:.2f} ms)")


def time_it(fn, reps=50):
    for _ in range(3):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps
