"""
PINN for Burgers' equation (x in [-1,1], nu = 0.01/pi, u0 = -sin(pi x)).

Training points: 256 on the initial condition, 100 on each boundary (x = -1 and x = 1), 10,000 collocation points.

    python train_pinn.py                 # hard-constraint PINN (recommended)
    python train_pinn.py --mode soft     # the classic version: IC + BC + PDE loss terms

Hard mode builds the initial and boundary conditions into the network:
    u(x,t) = -sin(pi x) + t (1 - x^2) N(x,t)
so only the PDE residual has to be learned. This usually trains far better on Burgers.
Result is saved to runs/pinn.npz for compare_results.py.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from common import NU, T_GRID, X_GRID, save_run, time_it

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["hard", "soft"], default="hard")
ap.add_argument("--adam", type=int, default=5000, help="Adam iterations")
ap.add_argument("--lbfgs", type=int, default=500, help="L-BFGS iterations after Adam")
ap.add_argument("--nf", type=int, default=10000, help="collocation points")
ap.add_argument("--resample", type=int, default=500, help="resample collocation points every N Adam steps")
ap.add_argument("--w_ic", type=float, default=10.0, help="soft mode: weight of initial-condition loss")
ap.add_argument("--w_bc", type=float, default=10.0, help="soft mode: weight of boundary loss")
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--depth", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="PINN")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
np.random.seed(args.seed)


def now():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


# --------------------------------- training data ----------------------------------
def create_training_data(n_ic=256, n_bc=100, n_f=10000):
    x = np.linspace(-1, 1, n_ic).reshape(-1, 1)                  # initial condition
    t = np.zeros_like(x)
    u = -np.sin(np.pi * x)

    t_boundary = np.linspace(0, 1, n_bc).reshape(-1, 1)          # boundary condition
    x_left = -np.ones_like(t_boundary)                           # left boundary at x = -1
    x_right = np.ones_like(t_boundary)
    u_left = np.zeros_like(t_boundary)
    u_right = np.zeros_like(t_boundary)

    x_f = np.random.uniform(-1, 1, (n_f, 1))                     # collocation points
    t_f = np.random.uniform(0, 1, (n_f, 1))

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return (to_t(t), to_t(x), to_t(u), to_t(t_boundary), to_t(x_left), to_t(x_right),
            to_t(u_left), to_t(u_right), to_t(t_f), to_t(x_f))


# --------------------------------- model ------------------------------------------
class PINN(nn.Module):
    def __init__(self, width, depth, hard):
        super().__init__()
        self.hard = hard
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        raw = self.net(torch.cat([x, t], dim=1))
        if self.hard:
            return -torch.sin(np.pi * x) + t * (1 - x ** 2) * raw
        return raw


def pde_residual(model, x, t):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    ones = torch.ones_like(u)
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    return u_t + u * u_x - NU * u_xx


def total_loss(model, data):
    t_u, x_u, u_ic, t_b, x_l, x_r, u_l, u_r, t_f, x_f = data
    pde = (pde_residual(model, x_f, t_f) ** 2).mean()
    if model.hard:
        return pde, pde.item(), 0.0, 0.0
    ic = ((model(x_u, t_u) - u_ic) ** 2).mean()
    bc = ((model(x_l, t_b) - u_l) ** 2).mean() + ((model(x_r, t_b) - u_r) ** 2).mean()
    return pde + args.w_ic * ic + args.w_bc * bc, pde.item(), ic.item(), bc.item()


def predict(model):
    xx = torch.tensor(np.tile(X_GRID, len(T_GRID)), dtype=torch.float32, device=device).reshape(-1, 1)
    tt = torch.tensor(np.repeat(T_GRID, len(X_GRID)), dtype=torch.float32, device=device).reshape(-1, 1)
    with torch.no_grad():
        return model(xx, tt).reshape(len(T_GRID), len(X_GRID)).cpu().numpy()


# --------------------------------- training ---------------------------------------
model = PINN(args.width, args.depth, hard=(args.mode == "hard")).to(device)
data = create_training_data(n_f=args.nf)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / max(1, args.adam)))
train_time = 0.0
print(f"PINN ({args.mode} constraints) | device {device} | Adam {args.adam} + L-BFGS {args.lbfgs}", flush=True)

for it in range(1, args.adam + 1):
    t0 = now()
    if it > 1 and (it - 1) % args.resample == 0:                  # fresh collocation points
        fresh = create_training_data(n_f=args.nf)
        data = data[:8] + fresh[8:]
    loss, pde, ic, bc = total_loss(model, data)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    train_time += now() - t0
    if it % max(1, args.adam // 10) == 0:
        print(f"  Adam it {it:5d} | loss {loss.item():.3e} | pde {pde:.2e} ic {ic:.2e} bc {bc:.2e} | {train_time:.0f} s", flush=True)

if args.lbfgs > 0:
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=args.lbfgs, history_size=50,
                              line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)

    def closure():
        lbfgs.zero_grad()
        l = total_loss(model, data)[0]
        l.backward()
        return l

    t0 = now()
    lbfgs.step(closure)
    train_time += now() - t0
    print(f"  L-BFGS done | loss {total_loss(model, data)[0].item():.3e} | total {train_time:.0f} s", flush=True)

pred = predict(model)
print(f"max |u| = {np.abs(pred).max():.3f}   (must be <= 1 for Burgers' equation with this initial condition)")
infer = time_it(lambda: predict(model))
save_run(args.name, pred, train_time, infer, data_time=0.0, operator=False,
         params=sum(p.numel() for p in model.parameters()))
