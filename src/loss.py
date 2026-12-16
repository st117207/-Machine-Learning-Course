"""Hybrid loss with a differentiable PR fugacity penalty.

Total loss (Iben et al. style multi-task weighting)::

    L = (1 - lambda) * MSE(params) + lambda * CE(domain)
        + lambda_pinn * L_physics

``L_physics`` is evaluated for two-phase samples only.  It penalises the
deviation from the equilibrium conditions

    ln f_i^L = ln f_i^V,  i = CH4, C7H16,

where the fugacity coefficients are computed with a differentiable PyTorch
implementation of the Peng-Robinson EOS.  The phase compositions x, y are taken
from the (exact) dataset labels; the penalty therefore constrains the predicted
P and T to be thermodynamically consistent with those equilibrium compositions.

The physics term is differentiable with respect to the network output, unlike a
direct call to the NumPy ``eos_pr`` module.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .eos_pr import COMPONENTS, K_IJ, R
except ImportError:  # script-style import
    from eos_pr import COMPONENTS, K_IJ, R

SQRT2 = math.sqrt(2.0)


class DifferentiablePR(nn.Module):
    """Vectorised, differentiable Peng-Robinson fugacity coefficients.

    Only the binary CH4 + n-C7H16 mixture is supported.
    """

    def __init__(self, root_solver: str = "bracketed") -> None:
        super().__init__()
        names = ("CH4", "C7H16")
        comps = [COMPONENTS[name] for name in names]
        Tc = torch.tensor([c.Tc for c in comps], dtype=torch.float64)
        Pc = torch.tensor([c.Pc for c in comps], dtype=torch.float64)
        omega = torch.tensor([c.omega for c in comps], dtype=torch.float64)

        if root_solver not in ("legacy", "bracketed"):
            raise ValueError(
                "root_solver must be 'legacy' or 'bracketed', "
                f"got {root_solver!r}"
            )
        self.root_solver = root_solver

        self.register_buffer("Tc", Tc)
        self.register_buffer("Pc", Pc)
        self.register_buffer("omega", omega)
        self.register_buffer(
            "ac", 0.45724 * R * R * Tc * Tc / Pc
        )
        self.register_buffer("b", 0.07780 * R * Tc / Pc)
        self.register_buffer(
            "m", 0.37464 + 1.54226 * omega - 0.26992 * omega**2
        )
        self.register_buffer("kij", torch.as_tensor(K_IJ, dtype=torch.float64))

    def _mixture(self, T: torch.Tensor, P: torch.Tensor, x: torch.Tensor):
        """Return A, B, a, b, sum_a and the b_i/b ratios for a batch."""
        # T: (B,), P: (B,), x: (B, 2)
        q = 1.0 + self.m[None, :] * (1.0 - torch.sqrt(T[:, None] / self.Tc[None, :]))
        alpha = q * q
        ai = self.ac[None, :] * alpha  # (B, 2)
        aij = torch.sqrt(ai[:, :, None] * ai[:, None, :]) * (
            1.0 - self.kij[None, :, :]
        )  # (B, 2, 2)
        a = torch.einsum("bi,bij,bj->b", x, aij, x)
        b = torch.sum(x * self.b[None, :], dim=1)
        A = a * P / (R * R * T * T)
        B = b * P / (R * T)
        sum_a = torch.einsum("bi,bij->bj", x, aij) / a[:, None]
        bij = self.b[None, :] / b[:, None]
        return A, B, a, b, sum_a, bij

    @staticmethod
    def _solve_Z_legacy(A: torch.Tensor, B: torch.Tensor, root: str) -> torch.Tensor:
        """Legacy Newton solver with a fixed start (byte-for-byte behaviour).

        ``liquid`` starts at ``Z = B + 0.05`` and ``vapour`` at ``Z = 1`` and
        runs 30 clamped Newton iterations.  It is kept unchanged so that the
        historical p90 = 3.111 reproduction is bit-identical.  It is *not*
        guaranteed to land on the thermodynamically correct root: for small
        liquid compositions (three real roots) the liquid start converges to
        the largest root instead of the smallest.
        """
        if root == "liquid":
            Z = B + 0.05
        elif root == "vapour":
            Z = torch.ones_like(B)
        else:
            raise ValueError("root must be 'liquid' or 'vapour'")

        for _ in range(30):
            Z2 = Z * Z
            Z3 = Z2 * Z
            F = (
                Z3
                - (1.0 - B) * Z2
                + (A - 3.0 * B * B - 2.0 * B) * Z
                - (A * B - B * B - B * B * B)
            )
            dF = 3.0 * Z2 - 2.0 * (1.0 - B) * Z + (A - 3.0 * B * B - 2.0 * B)
            dF = torch.where(
                torch.abs(dF) < 1.0e-12,
                torch.full_like(dF, 1.0e-12),
                dF,
            )
            Z_new = Z - F / dF
            Z_new = torch.clamp(
                Z_new, min=B + 1.0e-9, max=torch.full_like(B, 20.0)
            )
            Z = Z_new
        return Z

    @staticmethod
    def _solve_Z_bracketed(A: torch.Tensor, B: torch.Tensor, root: str) -> torch.Tensor:
        """Guaranteed root selection with a differentiable gradient.

        The PR cubic ``Z^3 + p2 Z^2 + p1 Z + p0 = 0`` (depressed form) is solved
        in closed form (trigonometric / Cardano), exactly as
        ``eos_pr.PengRobinson._roots_from_params`` does, but vectorised in
        torch.  From the (up to three) real admissible roots (``Z > B``) the
        **smallest** (liquid) or **largest** (vapour) is selected.  The
        closed-form root formula and the ``min``/``max`` selection are both
        differentiable, so autograd propagates through the root.

        A single admissible root (single phase / supercritical) is returned for
        both modes, matching ``eos_pr.select_root``.
        """
        if root not in ("liquid", "vapour"):
            raise ValueError("root must be 'liquid' or 'vapour'")

        Bc = torch.clamp(B, min=1.0e-30)
        # Depressed cubic Z^3 + a Z^2 + b Z + c = 0 (PR form).
        a = -(1.0 - B)
        b = A - 3.0 * B * B - 2.0 * B
        c = -(A * B - B * B - B * B * B)

        third_a = a / 3.0
        p = b - a * a / 3.0
        q = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c
        disc = 0.25 * q * q + (p / 3.0) ** 3

        # Three distinct real roots when disc < 0 (trigonometric form).
        three = disc < 0.0
        # One real root when disc > 0 (Cardano); disc == 0 is a repeated root.
        # We build all three candidate roots for the trigonometric branch and a
        # single Cardano root for the other branch, then select with torch.where.

        # --- SAFE-PATTERN constants (T12b) --------------------------------
        # Gradients of sqrt/acos/pow at their singular points (0, +-1) are
        # +-inf.  Even when a downstream clamp/where zeroes them, autograd can
        # still materialise the intermediate inf/NaN and autograd.detect_anomaly
        # flags SqrtBackward0/AcosBackward0.  We keep every quantity strictly
        # inside its differentiable domain so no inf/NaN is ever produced:
        #   * sqrt arguments are floored at a small POSITIVE eps (not 0);
        #   * acos argument is kept strictly inside (-1+eps, 1-eps);
        #   * |t|**(1/3) has its |t| floored at eps;
        #   * every where() branch is finite in BOTH branches.
        _SQRT_EPS = torch.as_tensor(1.0e-30, dtype=disc.dtype, device=disc.device)
        _CUBE_EPS = torch.as_tensor(1.0e-30, dtype=disc.dtype, device=disc.device)
        _ACOS_ONE = 1.0 - 1.0e-9
        _ACOS_MINUS_ONE = -1.0 + 1.0e-9
        _ARG_EPS = torch.as_tensor(1.0e-30, dtype=disc.dtype, device=disc.device)

        # --- trigonometric branch (disc < 0) ------------------------------
        # p_safe: trig branch needs p < 0.  For p >= 0 (Cardano region) use a
        # fixed negative constant so the sqrt argument stays positive.  The
        # torch.where keeps the (finite) gradient of the selected branch only.
        p_safe = torch.where(p < 0.0, p, torch.full_like(p, -1.0e-30))
        # -(p_safe/3)**3 > 0 by construction; floor at a POSITIVE eps so the
        # sqrt derivative is finite (never inf at the 0 boundary).
        r_trig_sq = torch.clamp(-(p_safe / 3.0) ** 3, min=_SQRT_EPS)
        r_trig = torch.sqrt(r_trig_sq)
        r_trig = torch.clamp(r_trig, min=_SQRT_EPS)
        # arg_raw = -0.5*q/r_trig is finite here (r_trig >= eps).  Clamp it to a
        # STRICTLY interior interval so acos' = -1/sqrt(1-arg^2) is finite.
        arg_raw = -0.5 * q / r_trig
        arg = torch.clamp(arg_raw, _ACOS_MINUS_ONE, _ACOS_ONE)
        # Recompute from a strictly interior argument to avoid the acos'(+-1)
        # singularity entirely.
        arg_safe = torch.clamp(arg, _ACOS_MINUS_ONE, _ACOS_ONE)
        phi = torch.acos(arg_safe)
        # m = 2*sqrt(-p_safe/3); floor the sqrt argument at a positive eps.
        m = 2.0 * torch.sqrt(torch.clamp(-p_safe / 3.0, min=_SQRT_EPS))
        two_pi = 2.0 * math.pi
        trig_roots = [
            m * torch.cos(phi / 3.0 + k * two_pi / 3.0) - third_a for k in range(3)
        ]

        # --- Cardano branch (disc >= 0) -----------------------------------
        # sqrt(disc): floor at a POSITIVE eps so sqrt'(eps) is finite; points
        # with disc <= 0 use the trig branch anyway (three == True).
        sqrt_disc = torch.sqrt(torch.clamp(disc, min=_SQRT_EPS))
        t1 = -0.5 * q + sqrt_disc
        t2 = -0.5 * q - sqrt_disc
        # sign(t)*|t|**(1/3): at t == 0 the derivative is +inf.  Floor |t| at a
        # positive eps and use the (safe) sign of t; the value stays 0.
        t1_abs = torch.clamp(torch.abs(t1), min=_CUBE_EPS)
        t2_abs = torch.clamp(torch.abs(t2), min=_CUBE_EPS)
        u = torch.sign(t1) * t1_abs ** (1.0 / 3.0)
        v = torch.sign(t2) * t2_abs ** (1.0 / 3.0)
        cardano = u + v - third_a

        # Assemble candidate roots.  In the Cardano branch all three trig
        # candidates collapse to ``cardano`` (the only real root).  Both r and
        # cardano are finite, so where() never carries a non-finite branch.
        roots = [torch.where(three, r, cardano) for r in trig_roots]

        # Admissible roots satisfy Z > B; push inadmissible candidates far away
        # so min/max ignore them.
        big = torch.full_like(A, 1.0e6)
        adm = [torch.where(r > Bc, r, big) for r in roots]
        if root == "liquid":
            Z = torch.minimum(torch.minimum(adm[0], adm[1]), adm[2])
        else:
            neg = torch.full_like(A, -1.0e6)
            adm_neg = [torch.where(r > Bc, r, neg) for r in roots]
            Z = torch.maximum(torch.maximum(adm_neg[0], adm_neg[1]), adm_neg[2])
        # Numerical safety: a real root above B always exists for B > 0; if the
        # selection failed (should not happen), fall back to Cardano and clamp.
        fallback = torch.clamp(cardano, min=Bc + 1.0e-12)
        Z = torch.where(torch.isfinite(Z) & (Z > Bc) & (Z < 1.0e5), Z, fallback)
        return torch.clamp(Z, min=Bc + 1.0e-12, max=torch.full_like(B, 20.0))

    @staticmethod
    def _solve_Z(
        A: torch.Tensor,
        B: torch.Tensor,
        root: str,
        solver: str = "bracketed",
    ) -> torch.Tensor:
        """Dispatch to the legacy or the guaranteed bracketed root solver."""
        if solver == "legacy":
            return DifferentiablePR._solve_Z_legacy(A, B, root)
        if solver == "bracketed":
            return DifferentiablePR._solve_Z_bracketed(A, B, root)
        raise ValueError(f"unknown solver {solver!r}")


    def ln_phi(
        self, T: torch.Tensor, P: torch.Tensor, x1: torch.Tensor, root: str
    ) -> torch.Tensor:
        """Log fugacity coefficients, shape (B, 2).

        ``x1`` is the methane mole fraction in the phase; the second component is
        n-heptane.  The compressibility root is selected with the solver chosen
        at construction time (``root_solver``, default ``"bracketed"``).
        """
        x1 = torch.clamp(x1, 1.0e-9, 1.0 - 1.0e-9)
        x = torch.stack([x1, 1.0 - x1], dim=1)
        T = torch.clamp(T, min=50.0, max=1500.0)
        P = torch.clamp(P, min=1.0, max=1.0e10)

        A, B, a, b, sum_a, bij = self._mixture(T, P, x)
        Z = self._solve_Z(A, B, root, solver=self.root_solver)

        # --- SAFE-PATTERN log/division (T12b) ----------------------------
        # Z is guaranteed > Bc (Bc >= 1e-30) by _solve_Z, so Z - B > 0, but we
        # floor the denominators and log arguments at a positive eps to keep
        # every derivative finite even at the boundary (avoids 1/0 and log(0)).
        eps = torch.as_tensor(1.0e-30, dtype=Z.dtype, device=Z.device)
        B_safe = torch.clamp(B, min=eps)
        Z_minus_B = torch.clamp(Z - B, min=eps)
        # logterm argument: (Z + (1+sqrt2)B) / (Z + (1-sqrt2)B).  The
        # denominator can be tiny/negative near the liquid root; floor its
        # magnitude and the ratio at a positive eps so log/ is finite.
        num = Z + (1.0 + SQRT2) * B
        den = Z + (1.0 - SQRT2) * B
        den_safe = torch.where(
            den.abs() < eps, torch.full_like(den, eps), den
        )
        ratio = torch.clamp(num / den_safe, min=eps)
        logterm = torch.log(ratio)
        # A/(2*sqrt2*B): B floored above, so this is finite.
        lnphi = (
            bij * (Z - 1.0)[:, None]
            - torch.log(Z_minus_B)[:, None]
            - (A / (2.0 * SQRT2 * B_safe))[:, None]
            * (2.0 * sum_a - bij)
            * logterm[:, None]
        )
        return lnphi


class HybridLoss(nn.Module):
    """Multi-task loss with a two-phase fugacity physics penalty."""

    def __init__(
        self,
        normalizer: Any,
        lambda_cls: float = 0.01,
        lambda_pinn: float = 1.0e-3,
        use_physics: bool = True,
        max_residual: float = 20.0,
        root_solver: str = "bracketed",
    ) -> None:
        super().__init__()
        self.lambda_cls = float(lambda_cls)
        self.lambda_pinn = float(lambda_pinn)
        self.use_physics = bool(use_physics)
        self.max_residual = float(max_residual)

        target_min = torch.as_tensor(
            normalizer.target_min, dtype=torch.float64
        )
        target_max = torch.as_tensor(
            normalizer.target_max, dtype=torch.float64
        )
        self.register_buffer("target_min", target_min)
        self.register_buffer("target_max", target_max)
        self.eos = DifferentiablePR(root_solver=root_solver)

    def set_normalizer(self, normalizer: Any) -> None:
        """Replace the target scaling (the CLI builds the loss before the data)."""
        self.target_min.copy_(
            torch.as_tensor(normalizer.target_min, dtype=torch.float64)
        )
        self.target_max.copy_(
            torch.as_tensor(normalizer.target_max, dtype=torch.float64)
        )

    def _physics_penalty(
        self,
        params: torch.Tensor,
        domain: torch.Tensor,
        physics: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if not self.use_physics:
            return params.new_zeros(())
        mask = domain == 2
        if not bool(mask.any()):
            return params.new_zeros(())

        p = params[mask].to(torch.float64).clamp(0.0, 1.0)
        span = (self.target_max - self.target_min).to(p.device)
        low = self.target_min.to(p.device)
        logP = p[:, 0] * span[0] + low[0]
        T = p[:, 1] * span[1] + low[1]
        P = torch.exp(logP)

        x1 = physics["x1"][mask].to(torch.float64).clamp(1.0e-7, 1.0 - 1.0e-7)
        y1 = physics["y1"][mask].to(torch.float64).clamp(1.0e-7, 1.0 - 1.0e-7)

        lnphiL = self.eos.ln_phi(T, P, x1, "liquid")
        lnphiV = self.eos.ln_phi(T, P, y1, "vapour")

        res1 = torch.log(x1) + lnphiL[:, 0] - torch.log(y1) - lnphiV[:, 0]
        res2 = (
            torch.log(1.0 - x1)
            + lnphiL[:, 1]
            - torch.log(1.0 - y1)
            - lnphiV[:, 1]
        )
        res = torch.cat([res1, res2])
        res = torch.clamp(res, -self.max_residual, self.max_residual)
        penalty = torch.mean(res * res)
        return torch.nan_to_num(penalty, nan=0.0, posinf=1.0e6, neginf=1.0e6)

    def forward(
        self,
        params_pred: torch.Tensor,
        logits: torch.Tensor,
        params_target: torch.Tensor,
        domain: torch.Tensor,
        physics: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mse = F.mse_loss(params_pred, params_target)
        ce = F.cross_entropy(logits, domain)
        physics_value = params_pred.new_zeros(())
        if physics is not None:
            if self.lambda_pinn == 0.0:
                # T12b: at lambda_pinn == 0 the physics term does not enter the
                # loss (0.0 * physics).  Computing it under no_grad means its
                # gradient (which can contain inf at singular PR points) never
                # enters the autograd graph, so 0.0 * d(physics) can never turn
                # into NaN.  The scalar value is still logged.
                with torch.no_grad():
                    physics_value = self._physics_penalty(
                        params_pred, domain, physics
                    )
            else:
                physics_value = self._physics_penalty(params_pred, domain, physics)

        total = (
            (1.0 - self.lambda_cls) * mse
            + self.lambda_cls * ce
            + self.lambda_pinn * physics_value
        )
        with torch.no_grad():
            accuracy = (logits.argmax(dim=1) == domain).float().mean()
        parts = {
            "mse": float(mse.detach()),
            "ce": float(ce.detach()),
            "physics": float(physics_value.detach()),
            "domain_acc": float(accuracy),
        }
        return total, parts


if __name__ == "__main__":
    # Quick numerical check of the torch fugacity coefficients against NumPy.
    import numpy as np
    from eos_pr import PengRobinson

    pr = PengRobinson()
    state = pr.flash(400.0, 50.0e5, np.array([0.7, 0.3]))
    torch_eos = DifferentiablePR()
    for solver in ("legacy", "bracketed"):
        torch_eos.root_solver = solver
        T = torch.tensor([state.T], dtype=torch.float64)
        P = torch.tensor([state.P], dtype=torch.float64)
        x1 = torch.tensor([state.x[0]], dtype=torch.float64)
        y1 = torch.tensor([state.y[0]], dtype=torch.float64)
        with torch.no_grad():
            lnphiL = torch_eos.ln_phi(T, P, x1, "liquid").numpy()[0]
            lnphiV = torch_eos.ln_phi(T, P, y1, "vapour").numpy()[0]
        lnphiL_ref = pr.ln_phi(state.T, state.P, state.x, state.ZL)[0]
        lnphiV_ref = pr.ln_phi(state.T, state.P, state.y, state.ZV)[0]
        print(f"[{solver}] torch L:", lnphiL)
        print(f"[{solver}] numpy L:", lnphiL_ref)
        print(f"[{solver}] torch V:", lnphiV)
        print(f"[{solver}] numpy V:", lnphiV_ref)
        print(
            f"[{solver}] max abs diff:",
            max(np.max(np.abs(lnphiL - lnphiL_ref)), np.max(np.abs(lnphiV - lnphiV_ref))),
        )
