# Solving Burgers' equation with a PINN, DeepONet and FNO

A physics-informed neural network (PINN) and two neural operators (DeepONet, Fourier Neural Operator)
solve the same 1D viscous Burgers' problem. All three are compared with a pseudo-spectral numerical
solver for accuracy and computational cost.

$$u_t + u\,u_x = \nu\,u_{xx},\qquad x\in[-1,1],\ t\in[0,1],\ \nu = 0.01/\pi$$
$$u(x,0) = -\sin(\pi x),\qquad u(-1,t) = u(1,t) = 0$$

A steep shock forms at x = 0 around t ≈ 0.3, which makes this a standard hard test case for
machine-learning PDE solvers.

![Accuracy and computational time](comparison/fig1_accuracy_time.png)

## Methods

| | PINN | DeepONet | FNO |
|---|---|---|---|
| Learns | one solution, from the equation itself | the operator u(x,0) → u(x,t) | the operator u(x,0) → u(x,t) |
| Training data | none (PDE residual at 10,000 collocation points) | 1,000 solver solutions | the same 1,000 solutions |
| Architecture | 5 × 64 tanh MLP, hard-constrained IC/BC: u = −sin(πx) + t(1−x²)·N(x,t) | branch + trunk MLPs, 100-dim latent, periodic trunk features | 4 Fourier layers, 24 modes, width 64 |
| Optimiser | Adam 5,000 steps + L-BFGS 500 | Adam, cosine schedule, 400 epochs | Adam, cosine schedule, 200 epochs |
| Parameters | 16,897 | 125,257 | 421,077 |

The reference solution is a 1024-point Fourier spectral solver with integrating-factor RK4
time stepping and 2/3 dealiasing.

## Results

Case u(x,0) = −sin(πx), evaluated on a 256 × 21 grid:

| Method | Relative L2 error | Max abs. error | Error on 200 unseen ICs | Setup time | Time for a new IC |
|---|---|---|---|---|---|
| **PINN** | **0.75 %** | 0.102 | n/a (retrain) | 174 s | 174 s (retrain) |
| FNO | 3.49 % | 0.318 | 1.41 % | 32 s data + 73 s train | 1.5 ms |
| DeepONet | 29.0 % | 0.909 | 32.9 % | 32 s data + 7 s train | 0.4 ms |
| Spectral solver (256 pts) | 0.69 % | 0.038 | n/a | n/a | 174 ms |

- With hard-constrained boundary and initial conditions, the PINN comes close to the numerical solver's
  accuracy and captures the shock without any training data. It must be retrained for every new
  initial condition, though.
- The FNO generalises well to unseen initial conditions (1.4 % error) and answers in milliseconds.
  It becomes cheaper than the solver after about 600 problems.
- The DeepONet smears the shock at this training budget (see the error maps below).

![Error growth and total cost](comparison/fig2_error_growth_cost.png)
![Absolute error maps](comparison/fig3_error_maps.png)

The full write-up of the methods is in [`docs/burgers_methods_report.pdf`](docs/burgers_methods_report.pdf).

## Running it

```bash
pip install -r requirements.txt
python train_pinn.py              # hard-constraint PINN (add --mode soft for the classic IC/BC loss version)
python train_deeponet.py          # generates and caches the 1,000 + 200 training/test solutions on first run
python train_fno.py
python compare_results.py runs/pinn.npz runs/deeponet.npz runs/fno.npz
```

Each training script saves its prediction and timings to `runs/`. `compare_results.py` computes the
high-resolution reference and writes the figures, `comparison_table.csv` and `results.json` to
`comparison/`. The saved runs in `runs/` let you regenerate the comparison without retraining.
Timings depend on the machine, so run everything on the same computer.

| File | Purpose |
|---|---|
| `common.py` | problem definition, spectral solver, dataset generation and caching, result saving |
| `train_pinn.py` | PINN (hard or soft constraints) |
| `train_deeponet.py` | DeepONet |
| `train_fno.py` | Fourier Neural Operator |
| `compare_results.py` | reference solution, metrics, break-even analysis, figures |
