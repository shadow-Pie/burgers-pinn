"""
Compare PINN / DeepONet / FNO results on the 1D viscous Burgers' equation
    u_t + u u_x = nu u_xx,  x in [-1, 1],  t in [0, 1],  nu = 0.01/pi
    u(x, 0) = -sin(pi x),   u(-1, t) = u(1, t) = 0

Part 1: ACCURACY and COMPUTATIONAL TIME.   (needs only numpy + matplotlib)

You do NOT retrain anything here. Each of your training scripts saves one .npz file
(see the snippet in the README comment below) and this script does the rest:

    python compare_results.py runs/pinn.npz runs/deeponet.npz runs/fno.npz
    python compare_results.py --demo         # test the tool with fake data first

----------------------------------------------------------------------------
WHAT EACH .npz FILE MUST CONTAIN
    pred        predicted solution for u0 = -sin(pi x), shape (n_t, n_x)
    x           x-grid of the prediction, shape (n_x,)    e.g. np.linspace(-1, 1, 256)
    t           time grid of the prediction, shape (n_t,) e.g. np.linspace(0, 1, 21)
    train_time  training wall-clock time in seconds (float)
    infer_time  seconds to produce the prediction for ONE initial condition (float)
OPTIONAL
    name        "PINN", "DeepONet", "FNO", ...  (default: file name)
    data_time   seconds spent generating training data (default 0; PINN = 0)
    operator    1 if the model handles new initial conditions without retraining
                (DeepONet, FNO), 0 if it must be retrained (PINN).
                Default: 0 if the name contains "pinn", else 1.
    params      number of trainable parameters
    test_rel_l2 mean relative L2 error on unseen random initial conditions (operators only)

SNIPPET TO PUT AT THE END OF EACH OF YOUR TRAINING SCRIPTS
    import time, numpy as np
    t0 = time.perf_counter();  ...training...;  train_time = time.perf_counter() - t0
    t0 = time.perf_counter();  pred = <model prediction on the (t, x) grid>;  infer_time = time.perf_counter() - t0
    np.savez("runs/fno.npz", name="FNO", pred=pred, x=x, t=t, train_time=train_time,
             infer_time=infer_time, data_time=data_time, operator=1,
             params=sum(p.numel() for p in model.parameters()))
----------------------------------------------------------------------------
"""
import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NU = 0.01 / np.pi
L = 2.0
PALETTE = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#a6761d"]
SOLVER_COLOR = "#666666"


# ------------------------- numerical solver --------------------------
def solve_burgers(u0, nu, t_out, length=L, dt=5e-4):
    """FFT in space + integrating-factor RK4 in time + 2/3 dealiasing.
    u0: (n, nx) -> (n, len(t_out), nx). t_out must be uniformly spaced."""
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


def fine_reference():
    """High-resolution reference: 1024 points, dt = 2.5e-4, 201 snapshots."""
    xf = np.linspace(-1, 1, 1024, endpoint=False)
    tf = np.linspace(0, 1, 201)
    uf = solve_burgers(-np.sin(np.pi * xf)[None, :], NU, tf, dt=2.5e-4)[0]
    return xf, tf, uf


def reference_on(ref, x, t):
    """Interpolate the fine reference onto any (t, x) grid (linear in t, periodic linear in x)."""
    xf, tf, uf = ref
    idx = np.interp(t, tf, np.arange(len(tf)))
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, len(tf) - 1)
    w = (idx - i0)[:, None]
    ut = (1 - w) * uf[i0] + w * uf[i1]
    return np.array([np.interp(x, xf, row, period=2.0) for row in ut])


def time_solver():
    """Time the standard 256-point solver: one IC at a time, and batched."""
    x = np.linspace(-1, 1, 256, endpoint=False)
    t = np.linspace(0, 1, 21)
    u0 = -np.sin(np.pi * x)[None, :]
    single, sol = [], None
    for _ in range(3):
        t0 = time.perf_counter()
        sol = solve_burgers(u0, NU, t)[0]
        single.append(time.perf_counter() - t0)
    batch = np.repeat(u0, 100, axis=0) * np.random.uniform(0.5, 1.0, (100, 1))
    t0 = time.perf_counter()
    solve_burgers(batch, NU, t)
    batched = (time.perf_counter() - t0) / 100
    return x, t, sol, float(np.mean(single)), float(batched)


# ------------------------------ metrics ------------------------------
def metrics(pred, ref):
    e = pred - ref
    return dict(
        rel_l2=float(np.linalg.norm(e) / np.linalg.norm(ref)),
        max_abs=float(np.abs(e).max()),
        rel_l2_final=float(np.linalg.norm(e[-1]) / np.linalg.norm(ref[-1])),
        per_time=(np.linalg.norm(e, axis=1) / np.linalg.norm(ref, axis=1)),
    )


def load_run(path):
    d = np.load(path, allow_pickle=True)
    name = str(d["name"]) if "name" in d else os.path.splitext(os.path.basename(path))[0]
    pred, x, t = np.asarray(d["pred"], float), np.asarray(d["x"], float).ravel(), np.asarray(d["t"], float).ravel()
    if pred.shape == (len(x), len(t)) and pred.shape != (len(t), len(x)):
        pred = pred.T                                           # accept (n_x, n_t) too
    if pred.shape != (len(t), len(x)):
        raise ValueError(f"{path}: pred has shape {pred.shape}, expected ({len(t)}, {len(x)}) = (n_t, n_x)")
    opt = lambda k, default=None: (float(d[k]) if k in d else default)
    operator = bool(opt("operator", 0.0 if "pinn" in name.lower() else 1.0))
    return dict(name=name, pred=pred, x=x, t=t, train=opt("train_time", np.nan), infer=opt("infer_time", np.nan),
                data=opt("data_time", 0.0), params=opt("params"), test=opt("test_rel_l2"), operator=operator)


def make_demo(folder):
    """Fake results (reference + smoothing/noise) just to test the pipeline."""
    os.makedirs(folder, exist_ok=True)
    ref = fine_reference()
    x, t = np.linspace(-1, 1, 256), np.linspace(0, 1, 21)
    truth = reference_on(ref, x, t)
    rng = np.random.default_rng(0)
    specs = [("PINN", 0.04, 0, 300.0, 0.002, False), ("DeepONet", 0.02, 25.0, 150.0, 0.004, True),
             ("FNO", 0.008, 25.0, 90.0, 0.006, True)]
    for name, err, data_t, train_t, inf_t, op in specs:
        noise = rng.standard_normal(truth.shape)
        noise = np.fft.irfft(np.fft.rfft(noise, axis=1) * (np.arange(129) < 10), n=256, axis=1)
        pred = truth + err * np.abs(truth).max() * noise / np.abs(noise).max()
        np.savez(os.path.join(folder, name.lower() + ".npz"), name=name, pred=pred, x=x, t=t, train_time=train_t,
                 infer_time=inf_t, data_time=data_t, operator=int(op), params=50000,
                 **({"test_rel_l2": err} if op else {}))
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npz"))


# ------------------------------ plotting -----------------------------
def bar(ax, names, vals, colors, title, ylabel, log=False, fmt="{:.2e}"):
    b = ax.bar(range(len(names)), vals, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    if log:
        ax.set_yscale("log")
    for r, v in zip(b, vals):
        if np.isfinite(v) and v > 0:
            ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.2)


def figures(rows, solver, timing, out):
    names = [r["name"] for r in rows]
    cols = {r["name"]: PALETTE[i % len(PALETTE)] for i, r in enumerate(rows)}
    cols["Solver"] = SOLVER_COLOR

    # ---- Figure 1: accuracy + time ----
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    allnames = names + ["Solver (256 pts)"]
    allcols = [cols[n] for n in names] + [SOLVER_COLOR]
    bar(ax[0, 0], allnames, [r["m"]["rel_l2"] for r in rows] + [solver["rel_l2"]], allcols,
        "Relative L2 error, $-\\sin(\\pi x)$ case", "relative L2", log=True)
    bar(ax[0, 1], allnames, [r["m"]["max_abs"] for r in rows] + [solver["max_abs"]], allcols,
        "Maximum absolute error", "max |error|", log=True)

    data_t = [r["data"] for r in rows]
    train_t = [r["train"] for r in rows]
    ax[1, 0].bar(range(len(rows)), data_t, color="#bbbbbb", label="data generation")
    ax[1, 0].bar(range(len(rows)), train_t, bottom=data_t, color=[cols[n] for n in names], label="training")
    for i, (d, t) in enumerate(zip(data_t, train_t)):
        ax[1, 0].text(i, d + t, f"{d + t:.0f} s", ha="center", va="bottom", fontsize=8)
    ax[1, 0].set_xticks(range(len(rows)))
    ax[1, 0].set_xticklabels(names, fontsize=8)
    ax[1, 0].set_title("One-off cost to get a usable model", fontsize=10)
    ax[1, 0].set_ylabel("seconds")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].margins(y=0.2)

    new_ic = [(r["infer"] if r["operator"] else r["train"]) for r in rows] + [timing["solver_single"]]
    labels = [f"{r['name']}\n({'inference' if r['operator'] else 'retrain'})" for r in rows] + ["Solver\n(1 run)"]
    bar(ax[1, 1], labels, new_ic, allcols, "Time to get the solution for ONE NEW initial condition", "seconds", log=True)
    fig.suptitle("Burgers' equation: accuracy and computational time", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_accuracy_time.png"), dpi=160)
    plt.close(fig)

    # ---- Figure 2: error growth and total cost ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in rows:
        ax[0].semilogy(r["t"], np.maximum(r["m"]["per_time"], 1e-12), "-o", ms=3, color=cols[r["name"]], label=r["name"])
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("relative L2 error at time t")
    ax[0].set_title("Error growth in time", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")

    K = np.logspace(0, 5, 200)
    ax[1].loglog(K, K * timing["solver_single"], color=SOLVER_COLOR, label="Solver, one IC at a time")
    ax[1].loglog(K, K * timing["solver_batched"], color=SOLVER_COLOR, ls="--", label="Solver, batched")
    for r in rows:
        c = r["data"] + r["train"] + K * r["infer"] if r["operator"] else K * r["train"]
        lab = r["name"] + ("" if r["operator"] else " (retrain each IC)")
        ax[1].loglog(K, c, color=cols[r["name"]], label=lab)
    ax[1].set_xlabel("number of different initial conditions solved")
    ax[1].set_ylabel("total time (s)")
    ax[1].set_title("Total cost vs number of problems", fontsize=10)
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_error_growth_cost.png"), dpi=160)
    plt.close(fig)

    # ---- Figure 3: absolute error maps (shared colour scale) ----
    vmax = max(np.abs(r["err"]).max() for r in rows)
    fig, ax = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 4), squeeze=False)
    for a, r in zip(ax[0], rows):
        im = a.imshow(np.abs(r["err"]).T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax,
                      extent=[r["t"][0], r["t"][-1], r["x"][0], r["x"][-1]])
        a.set_title(f"{r['name']}: |error|", fontsize=10)
        a.set_xlabel("t")
        a.set_ylabel("x")
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.9, label="absolute error")
    fig.savefig(os.path.join(out, "fig3_error_maps.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


# -------------------------------- main -------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="one .npz per method")
    ap.add_argument("--out", default="comparison")
    ap.add_argument("--demo", action="store_true", help="run on fake data to test the tool")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = make_demo(os.path.join(args.out, "demo_runs")) if args.demo else args.files
    if not files:
        ap.error("give at least one .npz file (or use --demo)")

    print("Computing reference solution (1024-point spectral solver)...", flush=True)
    ref = fine_reference()
    print("Timing the standard numerical solver...", flush=True)
    xs, ts, sol, t_single, t_batched = time_solver()
    timing = dict(solver_single=t_single, solver_batched=t_batched)
    solver_m = metrics(sol, reference_on(ref, xs, ts))

    rows = []
    for f in files:
        r = load_run(f)
        truth = reference_on(ref, r["x"], r["t"])
        r["m"], r["err"] = metrics(r["pred"], truth), r["pred"] - truth
        rows.append(r)

    figures(rows, solver_m, timing, args.out)

    # ---- break-even ----
    def breakeven(setup, t_inf, t_ref):
        return setup / (t_ref - t_inf) if t_ref > t_inf else None

    summary = []
    for r in rows:
        be1 = be2 = None
        if r["operator"]:
            be1 = breakeven(r["data"] + r["train"], r["infer"], t_single)
            be2 = breakeven(r["data"] + r["train"], r["infer"], t_batched)
        summary.append(dict(
            method=r["name"], rel_l2=r["m"]["rel_l2"], max_abs=r["m"]["max_abs"], rel_l2_final=r["m"]["rel_l2_final"],
            test_rel_l2=r["test"], data_s=r["data"], train_s=r["train"], infer_s=r["infer"],
            new_ic_s=r["infer"] if r["operator"] else r["train"], params=r["params"],
            breakeven_vs_single_solver=be1, breakeven_vs_batched_solver=be2))
    summary.append(dict(method="Solver (256 pts)", rel_l2=solver_m["rel_l2"], max_abs=solver_m["max_abs"],
                        rel_l2_final=solver_m["rel_l2_final"], new_ic_s=t_single, infer_s=t_single))

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(dict(summary=summary, solver_timing=timing), fh, indent=2, default=float)
    keys = ["method", "rel_l2", "max_abs", "rel_l2_final", "test_rel_l2", "data_s", "train_s", "infer_s", "new_ic_s",
            "params", "breakeven_vs_single_solver", "breakeven_vs_batched_solver"]
    with open(os.path.join(args.out, "comparison_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for s in summary:
            w.writerow({k: s.get(k) for k in keys})

    # ---- console table ----
    f = lambda v, p=3: "n/a" if v is None else f"{v:.{p}%}"
    g = lambda v: "n/a" if v is None else f"{v:.4g}"
    print("\n" + "=" * 86)
    print("ACCURACY on u0 = -sin(pi x)   (reference: 1024-point spectral solution)")
    print(f"{'method':<18}{'rel L2':>10}{'max |err|':>12}{'rel L2 t=1':>13}{'test-set mean':>16}")
    for s in summary:
        print(f"{s['method']:<18}{f(s['rel_l2']):>10}{s['max_abs']:>12.4f}{f(s['rel_l2_final']):>13}{f(s.get('test_rel_l2')):>16}")
    print("-" * 86)
    print("TIME (seconds)")
    print(f"{'method':<18}{'data gen':>11}{'training':>11}{'inference':>12}{'new IC':>12}{'params':>10}")
    for s in summary:
        print(f"{s['method']:<18}{g(s.get('data_s')):>11}{g(s.get('train_s')):>11}{g(s.get('infer_s')):>12}"
              f"{g(s.get('new_ic_s')):>12}{g(s.get('params')):>10}")
    print(f"(batched solver: {t_batched * 1000:.1f} ms per initial condition)")
    for s in summary[:-1]:
        if s.get("breakeven_vs_single_solver") is not None or s.get("breakeven_vs_batched_solver") is not None:
            a, b = s["breakeven_vs_single_solver"], s["breakeven_vs_batched_solver"]
            print(f"break-even {s['method']}: {'never' if a is None else f'{a:.0f}'} ICs vs one-at-a-time solver, "
                  f"{'never' if b is None else f'{b:.0f}'} ICs vs batched solver")
    print("=" * 86)
    print(f"Saved in ./{args.out}/ : comparison_table.csv, results.json, fig1_accuracy_time.png, "
          "fig2_error_growth_cost.png, fig3_error_maps.png")
    print("Note: the solver is timed on THIS computer; run this on the same machine you trained on.")


if __name__ == "__main__":
    main()
