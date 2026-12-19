"""
DeepONet for Burgers' equation (x in [-1,1], nu = 0.01/pi).
Learns  u(x, 0) -> u(x, t)  from solver-generated examples, then is tested on u0 = -sin(pi x).

    python train_deeponet.py
Result is saved to runs/deeponet.npz for compare_results.py.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from common import NT, NX, T_GRID, X_GRID, load_or_make_dataset, save_run, time_it

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--batch", type=int, default=100)
ap.add_argument("--q", type=int, default=1024, help="random (x,t) query points used per training step")
ap.add_argument("--width", type=int, default=128)
ap.add_argument("--p", type=int, default=100, help="latent dimension of branch and trunk outputs")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n_train", type=int, default=1000)
ap.add_argument("--n_test", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="DeepONet")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
np.random.seed(args.seed)


def now():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class DeepONet(nn.Module):
    def __init__(self, n_sensors, p, width):
        super().__init__()
        self.branch = mlp([n_sensors, width, width, width, p])   # reads the initial condition
        self.trunk = mlp([3, width, width, width, p])            # reads the query point (x, t)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u0, xt):                                   # u0: (B, NX), xt: (Q, 2) -> (B, Q)
        x, t = xt[:, :1], xt[:, 1:]
        trunk_in = torch.cat([torch.sin(np.pi * x), torch.cos(np.pi * x), t], dim=1)   # periodic in x on [-1,1]
        return self.branch(u0) @ self.trunk(trunk_in).T + self.bias


# ---------------------------------- data ------------------------------------------
u0_tr, y_tr, u0_te, y_te, data_time = load_or_make_dataset(args.n_train, args.n_test, args.seed)
f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
u0_tr, y_tr = f32(u0_tr), f32(y_tr).reshape(len(u0_tr), NT * NX)
u0_te, y_te = f32(u0_te), f32(y_te)
xt = f32(np.stack([np.tile(X_GRID, NT), np.repeat(T_GRID, NX)], axis=1))     # (NT*NX, 2)
u0_sin = f32(-np.sin(np.pi * X_GRID)[None, :])

# --------------------------------- training ---------------------------------------
model = DeepONet(NX, args.p, args.width).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
n = u0_tr.shape[0]
train_time = 0.0
print(f"DeepONet | device {device} | {args.epochs} epochs", flush=True)

for ep in range(1, args.epochs + 1):
    t0 = now()
    perm = torch.randperm(n, device=device)
    for i in range(0, n, args.batch):
        idx = perm[i:i + args.batch]
        q = torch.randperm(xt.shape[0], device=device)[:args.q]
        loss = ((model(u0_tr[idx], xt[q]) - y_tr[idx][:, q]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sched.step()
    train_time += now() - t0
    if ep % max(1, args.epochs // 10) == 0 or ep == 1:
        print(f"  epoch {ep:4d} | loss {loss.item():.3e} | {train_time:.0f} s", flush=True)


# -------------------------------- evaluation --------------------------------------
def predict(u0):
    with torch.no_grad():
        return model(u0, xt).reshape(-1, NT, NX)


pred = predict(u0_sin)[0].cpu().numpy()
te = predict(u0_te)
test_err = (torch.linalg.norm((te - y_te).flatten(1), dim=1) / torch.linalg.norm(y_te.flatten(1), dim=1)).mean().item()
print(f"max |u| = {np.abs(pred).max():.3f}   (must be <= 1)   | mean relative L2 on {len(u0_te)} unseen ICs: {test_err:.3%}")
infer = time_it(lambda: predict(u0_sin))
save_run(args.name, pred, train_time, infer, data_time=data_time, operator=True,
         params=sum(p.numel() for p in model.parameters()), test_rel_l2=test_err)
