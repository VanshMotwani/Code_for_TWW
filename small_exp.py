"""Single-experiment PL verification for a deep neural min-max game.

This script runs one clean experiment intended for a paper figure:

    x-axis: objective gap  L(theta, phi) - L*
    y-axis: squared parameter-gradient norm  ||∇_theta L||^2 + ||∇_phi L||^2

The goal is to check whether the empirical relationship looks PL-like:

    ||∇L||^2 ≈ c · (L - L*)

where L* is the exact saddle value of the latent quadratic min-max game.

What the script does
--------------------
- creates a synthetic latent strongly convex-concave game over network outputs
- trains two deep MLPs with alternating gradient descent/ascent (AltGDA)
- logs loss gap and gradient-norm squared every few steps
- fits a line through the origin to the scatter plot
- reports slope, implied PL constant, and R^2
- saves a CSV and a single publication-style figure

This is intentionally minimal and fast compared with the earlier diagnostic-heavy version.

Typical use
-----------
CPU:
    python pl_experiment.py --device cpu --steps 1000 --width 128 --depth 4

Colab GPU:
    python pl_experiment.py --device cuda --steps 1000 --width 256 --depth 6

Outputs
-------
- outputs/pl_data.csv
- outputs/pl_fit.png
- outputs/pl_summary.txt
"""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------
# Model
# -----------------------------

class DeepMLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, output_dim: int, activation: str = "gelu") -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")

        layers: List[nn.Module] = []
        if depth == 2:
            layers.append(nn.Linear(input_dim, output_dim, bias=True))
        else:
            layers.append(nn.Linear(input_dim, width, bias=True))
            for _ in range(depth - 2):
                layers.append(nn.Linear(width, width, bias=True))
            layers.append(nn.Linear(width, output_dim, bias=True))
        self.layers = nn.ModuleList(layers)

        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "softplus":
            self.act = nn.Softplus(beta=1.0)
        elif activation == "tanh":
            self.act = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=1.0 / math.sqrt(layer.in_features))
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = self.act(h)
        return h


# -----------------------------
# Synthetic latent game
# -----------------------------


def make_game(n: int, input_dim: int, output_dim: int, alpha: float, target_scale: float, seed: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    X = torch.randn(n, input_dim, generator=g, device=device)
    a = target_scale * torch.randn(n, output_dim, generator=g, device=device)
    b = target_scale * torch.randn(n, output_dim, generator=g, device=device)

    B = torch.randn(n, n, generator=g, device=device)
    smax = torch.linalg.svdvals(B)[0].clamp_min(1e-12)
    B = B / smax

    # Keep the latent game well-conditioned.
    # The exact saddle exists for each output coordinate when alpha is small enough.
    if alpha >= 0.95:
        raise ValueError("alpha too large; choose something < 1 for a well-conditioned quadratic game")

    return X, a, b, B


def latent_loss(f: torch.Tensor, g: torch.Tensor, a: torch.Tensor, b: torch.Tensor, B: torch.Tensor, alpha: float) -> torch.Tensor:
    # f, g have shape [n, out_dim]
    diff_f = f - a
    diff_g = g - b
    quad_f = 0.5 * diff_f.pow(2).sum()
    quad_g = 0.5 * diff_g.pow(2).sum()
    coupling = 0.0
    for k in range(f.shape[1]):
        coupling = coupling + torch.sum(f[:, k].unsqueeze(1) * (B @ g[:, k].unsqueeze(1)))
    return quad_f + alpha * coupling - quad_g


def exact_saddle_outputs(a: torch.Tensor, b: torch.Tensor, B: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    n, out_dim = a.shape
    I = torch.eye(n, device=a.device, dtype=a.dtype)
    A = I - (alpha ** 2) * (B @ B.T)
    A = A + 1e-8 * I
    f_star = torch.empty_like(a)
    g_star = torch.empty_like(b)
    for k in range(out_dim):
        rhs = a[:, k] - alpha * (B @ b[:, k])
        f_k = torch.linalg.solve(A, rhs)
        g_k = b[:, k] + alpha * (B.T @ f_k)
        f_star[:, k] = f_k
        g_star[:, k] = g_k
    return f_star, g_star


# -----------------------------
# Metrics
# -----------------------------


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector([p.detach() for p in model.parameters()])


def parameter_grad_norm_sq(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum().item())
    return total


# -----------------------------
# Training
# -----------------------------


def run_experiment(
    seed: int,
    width: int,
    depth: int,
    n: int,
    input_dim: int,
    output_dim: int,
    alpha: float,
    target_scale: float,
    steps: int,
    eta_theta: float,
    eta_phi: float,
    activation: str,
    device: torch.device,
    log_every: int,
) -> pd.DataFrame:
    set_seed(seed)
    X, a, b, B = make_game(n, input_dim, output_dim, alpha, target_scale, seed, device)
    f_star, g_star = exact_saddle_outputs(a, b, B, alpha)
    saddle_loss = float(latent_loss(f_star, g_star, a, b, B, alpha).item())

    model_f = DeepMLP(input_dim, width, depth, output_dim, activation=activation).to(device)
    model_g = DeepMLP(input_dim, width, depth, output_dim, activation=activation).to(device)

    theta0 = flat_params(model_f)
    phi0 = flat_params(model_g)

    rows: List[Dict[str, float]] = []

    print("\n=== PL experiment setup ===")
    print(f"seed={seed} | device={device} | width={width} | depth={depth} | n={n} | output_dim={output_dim}")
    print(f"steps={steps} | eta_theta={eta_theta:.3e} | eta_phi={eta_phi:.3e} | alpha={alpha}")
    print(f"exact saddle loss: {saddle_loss:.6f}")
    print("Starting AltGDA...")

    pbar = tqdm(range(steps), desc="training", dynamic_ncols=True)
    for t in pbar:
        # max step for g
        model_f.zero_grad(set_to_none=True)
        model_g.zero_grad(set_to_none=True)
        f = model_f(X)
        g = model_g(X)
        loss = latent_loss(f, g, a, b, B, alpha)
        loss.backward()

        g_grad_sq = parameter_grad_norm_sq(model_g)
        with torch.no_grad():
            for p in model_g.parameters():
                if p.grad is not None:
                    p.add_(eta_phi * p.grad)

        # min step for f
        model_f.zero_grad(set_to_none=True)
        model_g.zero_grad(set_to_none=True)
        f = model_f(X)
        g = model_g(X)
        loss = latent_loss(f, g, a, b, B, alpha)
        loss.backward()

        f_grad_sq = parameter_grad_norm_sq(model_f)
        with torch.no_grad():
            for p in model_f.parameters():
                if p.grad is not None:
                    p.sub_(eta_theta * p.grad)

        # recompute after the update so the logged gap matches the logged gradients closely
        if (t % log_every == 0) or (t == steps - 1):
            with torch.no_grad():
                f = model_f(X)
                g = model_g(X)
                cur_loss = latent_loss(f, g, a, b, B, alpha)
                gap = float(cur_loss.item() - saddle_loss)
                total_grad_sq = float(f_grad_sq + g_grad_sq)

                theta_dist = float((flat_params(model_f) - theta0).norm().item())
                phi_dist = float((flat_params(model_g) - phi0).norm().item())
                path_proxy = theta_dist + phi_dist

            rows.append(
                {
                    "step": t,
                    "loss": float(cur_loss.item()),
                    "objective_gap": gap,
                    "grad_sq": total_grad_sq,
                    "f_grad_sq": float(f_grad_sq),
                    "g_grad_sq": float(g_grad_sq),
                    "theta_dist": theta_dist,
                    "phi_dist": phi_dist,
                    "path_proxy": path_proxy,
                }
            )

            pbar.set_postfix(
                {
                    "gap": f"{gap:.3e}",
                    "grad_sq": f"{total_grad_sq:.3e}",
                }
            )
            print(
                f"[step {t:05d}] loss={cur_loss.item():.6f} | gap={gap:.3e} | "
                f"||grad||^2={total_grad_sq:.3e} | theta_dist={theta_dist:.3e} | phi_dist={phi_dist:.3e}"
            )

    df = pd.DataFrame(rows)
    return df


# -----------------------------
# Fit and plotting
# -----------------------------


def fit_pl(df: pd.DataFrame) -> Dict[str, float]:
    x = df["objective_gap"].to_numpy(dtype=float)
    y = df["grad_sq"].to_numpy(dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return {
            "slope_through_origin": float("nan"),
            "pl_mu_hat": float("nan"),
            "r2": float("nan"),
            "n_points": float(len(x)),
        }

    slope = float(np.dot(x, y) / np.dot(x, x))
    yhat = slope * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # For the PL form ||grad||^2 >= 2 mu (f - f*)
    mu_hat = 0.5 * slope
    return {
        "slope_through_origin": slope,
        "pl_mu_hat": mu_hat,
        "r2": r2,
        "n_points": float(len(x)),
    }


def save_plot(df: pd.DataFrame, fit: Dict[str, float], outpath: Path) -> None:
    x = df["objective_gap"].to_numpy(dtype=float)
    y = df["grad_sq"].to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    yhat = fit["slope_through_origin"] * x

    plt.figure(figsize=(7, 5))
    plt.scatter(x, y, s=18, alpha=0.75, label="logged points")
    if np.isfinite(fit["slope_through_origin"]):
        plt.plot(x, yhat, linewidth=2, label=f"fit through origin (R^2={fit['r2']:.3f})")
    plt.xlabel("Objective gap  L - L*")
    plt.ylabel("Squared gradient norm  $||\\nabla L||^2$")
    plt.title("Empirical PL diagnostic")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--input-dim", type=int, default=16)
    p.add_argument("--output-dim", type=int, default=12)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--target-scale", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--eta-theta", type=float, default=1e-3)
    p.add_argument("--eta-phi", type=float, default=1e-3)
    p.add_argument("--activation", type=str, default="gelu", choices=["gelu", "softplus", "tanh"])
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--outdir", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[info] Starting single PL experiment")
    print(f"[info] device requested: {args.device} | device used: {device}")
    if device.type == "cpu":
        print("[info] Running on CPU. This is fine for a single experiment; it will just be slower.")
    else:
        print("[info] Running on GPU.")

    df = run_experiment(
        seed=args.seed,
        width=args.width,
        depth=args.depth,
        n=args.n,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        alpha=args.alpha,
        target_scale=args.target_scale,
        steps=args.steps,
        eta_theta=args.eta_theta,
        eta_phi=args.eta_phi,
        activation=args.activation,
        device=device,
        log_every=args.log_every,
    )

    fit = fit_pl(df)
    csv_path = outdir / "pl_data.csv"
    fig_path = outdir / "pl_fit.png"
    txt_path = outdir / "pl_summary.txt"

    df.to_csv(csv_path, index=False)
    save_plot(df, fit, fig_path)

    summary = (
        f"seed={args.seed}"
        f"width={args.width}"
        f"depth={args.depth}"
        f"steps={args.steps}"
        f"device={device}"
        f"points_logged={len(df)}"
        f"slope_through_origin={fit['slope_through_origin']:.8e}"
        f"pl_mu_hat={fit['pl_mu_hat']:.8e}"
        f"r2={fit['r2']:.6f}"
    )
    txt_path.write_text(summary)

    print("\n=== Final summary ===")
    print(summary)
    print(f"Saved CSV: {csv_path}")
    print(f"Saved plot: {fig_path}")
    print(f"Saved summary: {txt_path}")


if __name__ == "__main__":
    main()