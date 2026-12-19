"""
Fourier Neural Operator for Burgers' equation (x in [-1,1], nu = 0.01/pi).
Learns  u(x, 0) -> u(x, t) for all saved times at once, then is tested on u0 = -sin(pi x).

    python train_fno.py
Result is saved to runs/fno.npz for compare_results.py.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from common import NT, NX, X_GRID, load_or_make_dataset, save_run, time_it

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--batch", type=int, default=50)
ap.add_argument("--modes", type=int, default=24)
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n_train", type=int, default=1000)
ap.add_argument("--n_test", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="FNO")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
np.random.seed(args.seed)


def now():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


class SpectralConv1d(nn.Module):
    """Multiply the lowest `modes` Fourier coefficients by learned weights."""
    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter((1.0 / (in_ch * out_ch)) * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x):
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(x.size(0), self.weights.size(1), x_ft.size(-1), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.weights)
        return torch.fft.irfft(out_ft, n=x.size(-1), dim=-1)


class FNO1d(nn.Module):
    def __init__(self, modes, width, n_layers, n_out):
        super().__init__()
        self.lift = nn.Linear(2, width)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, n_out)
        self.act = nn.GELU()

    def forward(self, u0, x_grid):                                # u0: (B, NX) -> (B, NT, NX)
        h = self.lift(torch.stack([u0, x_grid.expand_as(u0)], dim=-1)).permute(0, 2, 1)
        for s, c in zip(self.spec, self.skip):
            h = self.act(s(h) + c(h))
        return self.proj2(self.act(self.proj1(h.permute(0, 2, 1)))).permute(0, 2, 1)


def rel_l2(pred, true):
    return torch.linalg.norm((pred - true).flatten(1), dim=1) / torch.linalg.norm(true.flatten(1), dim=1)


# ---------------------------------- data ------------------------------------------
u0_tr, y_tr, u0_te, y_te, data_time = load_or_make_dataset(args.n_train, args.n_test, args.seed)
f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
u0_tr, y_tr, u0_te, y_te = f32(u0_tr), f32(y_tr), f32(u0_te), f32(y_te)
x_t = f32(X_GRID)
u0_sin = f32(-np.sin(np.pi * X_GRID)[None, :])

# --------------------------------- training ---------------------------------------
model = FNO1d(args.modes, args.width, args.layers, NT).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
n = u0_tr.shape[0]
train_time = 0.0
print(f"FNO | device {device} | {args.epochs} epochs | {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

for ep in range(1, args.epochs + 1):
    t0 = now()
    model.train()
    perm = torch.randperm(n, device=device)
    for i in range(0, n, args.batch):
        idx = perm[i:i + args.batch]
        loss = rel_l2(model(u0_tr[idx], x_t), y_tr[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sched.step()
    train_time += now() - t0
    if ep % max(1, args.epochs // 10) == 0 or ep == 1:
        print(f"  epoch {ep:4d} | train rel L2 {loss.item():.3%} | {train_time:.0f} s", flush=True)

# -------------------------------- evaluation --------------------------------------
model.eval()


def predict(u0):
    with torch.no_grad():
        return model(u0, x_t)


pred = predict(u0_sin)[0].cpu().numpy()
test_err = rel_l2(predict(u0_te), y_te).mean().item()
print(f"max |u| = {np.abs(pred).max():.3f}   (must be <= 1)   | mean relative L2 on {len(u0_te)} unseen ICs: {test_err:.3%}")
infer = time_it(lambda: predict(u0_sin))
save_run(args.name, pred, train_time, infer, data_time=data_time, operator=True,
         params=sum(p.numel() for p in model.parameters()), test_rel_l2=test_err)
