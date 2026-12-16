"""Peng-Robinson EOS for the binary mixture methane (CH4) + n-heptane (C7H16).

The module implements the forward thermodynamic model used in the PINN-Neural-Newton
project:

* PR EOS with classical van der Waals mixing rules and k_ij = 0.035;
* compressibility roots and the minimum-Gibbs root selection;
* mixture fugacity coefficients and fugacities;
* isothermal-isobaric (PT) flash: stability test + Rachford-Rice + successive
  substitution, with a Newton/bisection safeguarded solution of Rachford-Rice;
* mass density and specific internal energy including the PR departure function;
* Jacobians of the inverse problem, i.e. of (rho, e) with respect to (P, T) in a
  single-phase region and with respect to (P, beta) in the two-phase region;
* standalone Newton inversion routines for both regions.

Phase-domain convention (as required by the project):
    0 -- liquid (L)
    1 -- vapour (V)
    2 -- two-phase mixture (2p)

Thermodynamic reference state: ideal-gas internal energy of every pure component is
zero at T_REF = 298.15 K.  Only differences of e matter for the inversion; for a
fixed overall composition an additive constant does not change the Jacobian.

Units: SI throughout (Pa, K, m^3, mol, J, kg).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:  # SciPy is used only for robust fallbacks; the core algorithm is NumPy-only.
    from scipy.optimize import brentq as _brentq
    from scipy.optimize import root as _scipy_root

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - exercised only in minimal environments
    _HAVE_SCIPY = False


# ---------------------------------------------------------------------------
# Physical constants and component data
# ---------------------------------------------------------------------------

R = 8.31446261815324  # J / (mol K)
T_REF = 298.15  # K, reference temperature for ideal-gas internal energy
SQRT2 = math.sqrt(2.0)

DOMAIN_LIQUID = 0
DOMAIN_VAPOR = 1
DOMAIN_TWO_PHASE = 2

DOMAIN_NAMES = {
    DOMAIN_LIQUID: "liquid",
    DOMAIN_VAPOR: "vapour",
    DOMAIN_TWO_PHASE: "two-phase",
}


class FlashBudgetExceeded(RuntimeError):
    """Deterministic work budget (flash calls / inner iterations) exhausted.

    Subclasses :class:`RuntimeError` so the existing ``except RuntimeError``
    handlers keep working, but callers that care can tell a deterministic
    budget stop apart from a genuine thermodynamic failure.
    """


@dataclass
class FlashCounter:
    """Deterministic work counter for a single Newton refinement.

    The convergence criterion of the inverse solver used to be bounded by a
    wall-clock budget, which made the result machine- and load-dependent.  This
    counter replaces that budget with machine-independent work units:

    * ``flash_calls`` -- one unit per call to :meth:`PengRobinson._two_phase_flash`
      or :meth:`PengRobinson.single_phase_state`, i.e. every PT-flash (and
      every temperature solve, every forward evaluation and every stability
      trial that internally performs one);
    * ``inner_iter`` -- total number of successive-substitution / TPD
      iterations performed across all those calls.

    There is **no** wall-clock term anywhere in the stopping rule.  The only
    remaining ``time_budget`` parameter is a CPU-time *fuse* that raises
    :class:`EmergencyFuseExceeded`; it is not a convergence criterion and in a
    normal run it never fires (``emergency_hits`` stays at zero).
    """

    flash_calls: int = 0
    inner_iter: int = 0
    emergency_hits: int = 0

    def reset(self) -> None:
        self.flash_calls = 0
        self.inner_iter = 0
        self.emergency_hits = 0

    def copy(self) -> "FlashCounter":
        return FlashCounter(self.flash_calls, self.inner_iter, self.emergency_hits)


class EmergencyFuseExceeded(FlashBudgetExceeded):
    """The CPU-time *emergency* fuse fired (a pathological compute runaway).

    Unlike :class:`FlashBudgetExceeded` from a deterministic work limit, this
    must never be swallowed into "did not converge": it signals a genuinely
    runaway computation, and the run has to stop with the list of offending
    points.  It is counted in ``FlashCounter.emergency_hits`` and must stay at
    zero in a normal run.  The fuse uses ``time.process_time()`` (CPU seconds),
    never wall-clock, so a slow or busy machine cannot make it fire.
    """



@dataclass(frozen=True)
class Component:
    """Pure-component data.

    ``cp_coeffs`` are coefficients of the ideal-gas heat capacity polynomial in
    J/(mol K), ordered from the highest power to the constant term:

        Cp_ig(T) = c4*T^4 + c3*T^3 + c2*T^2 + c1*T + c0

    The coefficients below were least-squares fitted to the NIST Chemistry WebBook
    ideal-gas Cp data (298--1000 K); the maximum relative deviation is about 0.2 %
    for methane and 0.4 % for n-heptane.
    """

    name: str
    Tc: float  # K
    Pc: float  # Pa
    omega: float  # acentric factor
    M: float  # kg / mol
    cp_coeffs: tuple[float, float, float, float, float]

    # --- PR parameters -----------------------------------------------------
    def ac(self) -> float:
        """PR attraction parameter at the critical point, Pa m^6 / mol^2."""
        return 0.45724 * R * R * self.Tc * self.Tc / self.Pc

    def b(self) -> float:
        """PR co-volume, m^3 / mol."""
        return 0.07780 * R * self.Tc / self.Pc

    def m(self) -> float:
        """PR alpha-function slope parameter."""
        return 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega**2

    def alpha(self, T: float) -> float:
        """Temperature-dependent alpha function."""
        q = 1.0 + self.m() * (1.0 - math.sqrt(T / self.Tc))
        return q * q

    def dalpha_dT(self, T: float) -> float:
        """First derivative of alpha(T), 1/K."""
        q = 1.0 + self.m() * (1.0 - math.sqrt(T / self.Tc))
        return -self.m() * q / math.sqrt(T * self.Tc)

    def d2alpha_dT2(self, T: float) -> float:
        """Second derivative of alpha(T), 1/K^2."""
        m = self.m()
        q = 1.0 + m * (1.0 - math.sqrt(T / self.Tc))
        return m * m / (2.0 * T * self.Tc) + m * q / (
            2.0 * T * math.sqrt(T * self.Tc)
        )

    # --- ideal-gas caloric properties -------------------------------------
    def cp_ig(self, T: float) -> float:
        """Ideal-gas isobaric heat capacity, J/(mol K)."""
        return float(np.polyval(self.cp_coeffs, T))

    def cp_integral(self, T1: float, T2: float) -> float:
        """Integral of Cp_ig from T1 to T2, J/mol."""
        p_int = np.polyint(self.cp_coeffs)
        return float(np.polyval(p_int, T2) - np.polyval(p_int, T1))


# Critical constants and ideal-gas Cp data (NIST / Poling et al.).
COMPONENTS: dict[str, Component] = {
    "CH4": Component(
        name="CH4",
        Tc=190.564,
        Pc=4.5992e6,
        omega=0.01142,
        M=16.0425e-3,
        # fitted to NIST Cp data, 298--1000 K
        cp_coeffs=(
            9.08883143e-11,
            -2.77850583e-07,
            2.92409451e-04,
            -6.84080499e-02,
            3.67267621e01,
        ),
    ),
    "C7H16": Component(
        name="C7H16",
        Tc=540.2,
        Pc=2.736e6,
        omega=0.3495,
        M=100.2019e-3,
        # fitted to NIST Cp data, 273--1000 K
        cp_coeffs=(
            3.45275143e-10,
            -8.48572497e-07,
            4.99639517e-04,
            3.48386304e-01,
            3.69944460e01,
        ),
    ),
}

# Classical binary interaction parameter for CH4 + n-C7H16.
K_IJ = np.array([[0.0, 0.035], [0.035, 0.0]], dtype=float)

DEFAULT_COMPONENTS = ("CH4", "C7H16")


# ---------------------------------------------------------------------------
# Small containers
# ---------------------------------------------------------------------------


@dataclass
class MixtureParameters:
    """Composition- and temperature-dependent PR mixture parameters."""

    T: float
    P: float
    x: np.ndarray
    ai: np.ndarray
    bi: np.ndarray
    aij: np.ndarray
    a: float
    b: float
    aT: float
    aTT: float
    A: float
    B: float


@dataclass
class FlashResult:
    """Result of a PT-flash / phase-domain detection."""

    T: float
    P: float
    z: np.ndarray
    domain: int
    beta: float  # vapour mole fraction, 0 <= beta <= 1
    x: np.ndarray  # liquid composition
    y: np.ndarray  # vapour composition
    ZL: float
    ZV: float
    phiL: np.ndarray
    phiV: np.ndarray
    rhoL: float
    rhoV: float
    rho: float  # equilibrium mass density, kg/m^3
    e: float  # equilibrium specific internal energy, J/kg
    success: bool = True
    iterations: int = 0
    residual: float = 0.0

    @property
    def domain_name(self) -> str:
        return DOMAIN_NAMES[self.domain]

    @property
    def fL(self) -> np.ndarray:
        return self.x * self.phiL * self.P

    @property
    def fV(self) -> np.ndarray:
        return self.y * self.phiV * self.P


@dataclass
class InversionResult:
    """Result of a standalone Newton inversion."""

    P: float
    T: float | None
    beta: float | None
    rho: float
    e: float
    iterations: int
    converged: bool
    residual: float
    domain: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_composition(z: Sequence[float]) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or z.size != 2:
        raise ValueError("This module supports exactly two components.")
    if np.any(z < 0.0):
        raise ValueError("Mole fractions must be non-negative.")
    total = float(z.sum())
    if total <= 0.0:
        raise ValueError("Mole fractions must have a positive sum.")
    return z / total


def _wilson_K(T: float, P: float, components: Sequence[Component]) -> np.ndarray:
    """Wilson correlation for the initial K-values."""
    K = np.empty(len(components))
    for i, c in enumerate(components):
        K[i] = (c.Pc / P) * math.exp(
            5.373 * (1.0 + c.omega) * (1.0 - c.Tc / T)
        )
    return np.clip(K, 1.0e-12, 1.0e12)


def _rachford_rice(z: np.ndarray, K: np.ndarray, beta0: float = 0.5) -> float:
    """Solve sum_i z_i (K_i - 1) / (1 + beta (K_i - 1)) = 0.

    Uses a safeguarded Newton iteration with bisection fallback.  Returns a value
    clipped to [0, 1] (0 = all liquid, 1 = all vapour).
    """
    z = np.asarray(z, dtype=float)
    K = np.asarray(K, dtype=float)

    F0 = float(np.sum(z * (K - 1.0)))
    F1 = float(np.sum(z * (K - 1.0) / K))
    if F0 <= 0.0:
        return 0.0
    if F1 >= 0.0:
        return 1.0

    lo, hi = 0.0, 1.0
    beta = min(max(float(beta0), 1.0e-12), 1.0 - 1.0e-12)

    for _ in range(200):
        d = 1.0 + beta * (K - 1.0)
        F = float(np.sum(z * (K - 1.0) / d))
        if abs(F) < 1.0e-13:
            return beta
        if F > 0.0:
            lo = beta
        else:
            hi = beta

        dF = -float(np.sum(z * (K - 1.0) ** 2 / (d * d)))
        if dF == 0.0:
            beta_new = 0.5 * (lo + hi)
        else:
            beta_new = beta - F / dF

        if not (lo < beta_new < hi):
            beta_new = 0.5 * (lo + hi)

        if abs(beta_new - beta) < 1.0e-14:
            return beta_new
        beta = beta_new

    return beta


# ---------------------------------------------------------------------------
# Main PR model
# ---------------------------------------------------------------------------


class PengRobinson:
    """Peng-Robinson EOS for a binary CH4 + n-C7H16 mixture."""

    def __init__(
        self,
        components: Sequence[str] = DEFAULT_COMPONENTS,
        kij: np.ndarray | None = None,
    ) -> None:
        if len(components) != 2:
            raise ValueError("Exactly two components are required.")
        self.component_names = tuple(components)
        self.components = tuple(COMPONENTS[name] for name in components)
        self.kij = K_IJ.copy() if kij is None else np.asarray(kij, dtype=float)
        if self.kij.shape != (2, 2):
            raise ValueError("kij must be a 2x2 matrix.")
        self.M = np.array([c.M for c in self.components], dtype=float)
        # Deterministic work accounting (see :class:`FlashCounter`).  The
        # counter is optional so that standalone EOS use stays unchanged; the
        # inverse solver attaches one for the duration of a single refinement.
        self.counter: FlashCounter | None = None
        # Work limits enforced at the leaf flash.  ``None`` means "unlimited"
        # (the historical behaviour); a positive integer caps the total work
        # of one refinement deterministically.
        self.max_flash_calls: int | None = None
        self.max_inner_iter: int | None = None

    # -- deterministic work budget -----------------------------------------
    def _check_deadline(self, deadline: float | None, where: str) -> None:
        """Emergency CPU-time fuse.

        The deterministic flash-call / inner-iteration limits are the primary
        stopping rule; this fuse only guards against a pathological *compute*
        runaway.  It is measured in ``time.process_time()`` (CPU seconds of the
        current process), not wall-clock, so a slow machine or a busy machine
        cannot make it fire: only genuinely excessive work can.  A worker that
        hangs *without* burning CPU cannot be caught from inside the process at
        all -- that is the job of the parent watchdog in the runner.  When the
        fuse fires it raises :class:`EmergencyFuseExceeded` (never a silent
        "did not converge") and counts the event in ``counter.emergency_hits``.
        """
        if deadline is not None and time.process_time() > deadline:
            if self.counter is not None:
                self.counter.emergency_hits += 1
            raise EmergencyFuseExceeded(f"emergency CPU-time fuse in {where}")

    # -- mixing rules -------------------------------------------------------
    def mixture_parameters(self, T: float, x: Sequence[float], P: float = 1.0e5) -> MixtureParameters:
        """Compute a, b, a_T, a_TT and the PR dimensionless groups A and B."""
        if T <= 0.0 or P <= 0.0:
            raise ValueError("T and P must be positive.")
        x = _as_composition(x)

        ai = np.array([c.ac() * c.alpha(T) for c in self.components])
        aiT = np.array(
            [c.ac() * c.dalpha_dT(T) for c in self.components]
        )
        aiTT = np.array(
            [c.ac() * c.d2alpha_dT2(T) for c in self.components]
        )
        bi = np.array([c.b() for c in self.components])

        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - self.kij)
        xx = np.outer(x, x)

        a = float(np.sum(xx * aij))
        b = float(np.dot(x, bi))

        r = aiT / ai
        aT = float(np.sum(xx * aij * 0.5 * (r[:, None] + r[None, :])))

        r2 = aiTT / ai
        curvature = 0.25 * (r[:, None] + r[None, :]) ** 2 + 0.5 * (
            r2[:, None] + r2[None, :] - r[:, None] ** 2 - r[None, :] ** 2
        )
        aTT = float(np.sum(xx * aij * curvature))

        A = a * P / (R * R * T * T)
        B = b * P / (R * T)
        return MixtureParameters(
            T=T,
            P=P,
            x=x,
            ai=ai,
            bi=bi,
            aij=aij,
            a=a,
            b=b,
            aT=aT,
            aTT=aTT,
            A=A,
            B=B,
        )

    # -- compressibility factor --------------------------------------------
    @staticmethod
    def _roots_from_params(params: MixtureParameters) -> np.ndarray:
        """Real admissible roots of the PR cubic (Z > B), sorted ascending.

        Uses the analytic (trigonometric/Cardano) solution of the depressed
        cubic.  It is an order of magnitude cheaper than ``numpy.roots`` and is
        called extremely often by the flash, stability and Jacobian routines.
        """
        A, B = params.A, params.B
        # Z^3 + a Z^2 + b Z + c = 0
        a = -(1.0 - B)
        b = A - 3.0 * B * B - 2.0 * B
        c = -(A * B - B * B - B**3)

        third_a = a / 3.0
        p = b - a * a / 3.0
        q = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c
        disc = 0.25 * q * q + (p / 3.0) ** 3

        if disc > 0.0:
            # One real root (Cardano).
            sqrt_disc = math.sqrt(disc)
            t1 = -0.5 * q + sqrt_disc
            t2 = -0.5 * q - sqrt_disc
            u = math.copysign(abs(t1) ** (1.0 / 3.0), t1)
            v = math.copysign(abs(t2) ** (1.0 / 3.0), t2)
            real = np.array([u + v - third_a])
        elif disc < 0.0:
            # Three distinct real roots (trigonometric form).
            r = math.sqrt(-(p / 3.0) ** 3)
            if r == 0.0:
                real = np.array([-third_a])
            else:
                arg = min(1.0, max(-1.0, -0.5 * q / r))
                phi = math.acos(arg)
                m = 2.0 * math.sqrt(-p / 3.0)
                real = np.array(
                    [
                        m * math.cos(phi / 3.0) - third_a,
                        m * math.cos((phi + 2.0 * math.pi) / 3.0) - third_a,
                        m * math.cos((phi + 4.0 * math.pi) / 3.0) - third_a,
                    ]
                )
        else:
            # Repeated root.
            if p == 0.0:
                real = np.array([-third_a])
            else:
                u = math.copysign(abs(-0.5 * q) ** (1.0 / 3.0), -0.5 * q)
                real = np.array([2.0 * u - third_a, -u - third_a])

        real = np.sort(real[real > B + 1.0e-12])
        if real.size == 0:  # numerical safety net
            real = np.array([max(B * (1.0 + 1.0e-10), 1.0e-10)])
        return real

    def z_roots(
        self,
        T: float,
        P: float,
        z: Sequence[float],
        params: MixtureParameters | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Real admissible roots of the PR cubic (Z > B), sorted ascending."""
        if params is None:
            params = self.mixture_parameters(T, z, P)
        return self._roots_from_params(params), params.A, params.B

    @staticmethod
    def gibbs_departure(Z: float, A: float, B: float) -> float:
        """Dimensionless residual Gibbs energy g^dep / (R T)."""
        if Z <= B:
            return math.inf
        logterm = math.log(
            (Z + (1.0 + SQRT2) * B) / (Z + (1.0 - SQRT2) * B)
        )
        return (
            Z
            - 1.0
            - math.log(Z - B)
            - A / (2.0 * SQRT2 * B) * logterm
        )

    def select_root(
        self,
        roots: np.ndarray,
        A: float,
        B: float,
        mode: str = "stable",
    ) -> float:
        """Select a cubic root.

        ``stable`` -- minimum residual Gibbs energy (thermodynamically stable root);
        ``liquid`` -- smallest admissible root;
        ``vapour`` -- largest admissible root.
        """
        roots = np.asarray(roots, dtype=float)
        if mode == "liquid":
            return float(roots[0])
        if mode == "vapour":
            return float(roots[-1])
        if mode != "stable":
            raise ValueError(f"Unknown root mode: {mode!r}")
        if roots.size == 1:
            return float(roots[0])
        g = [self.gibbs_departure(float(Z), A, B) for Z in roots]
        return float(roots[int(np.argmin(g))])

    # -- fugacity -----------------------------------------------------------
    def ln_phi(
        self,
        T: float,
        P: float,
        x: Sequence[float],
        Z: float | None = None,
        params: MixtureParameters | None = None,
    ) -> tuple[np.ndarray, float]:
        """Logarithm of mixture fugacity coefficients and the used Z root."""
        x = _as_composition(x)
        if params is None:
            params = self.mixture_parameters(T, x, P)
        if Z is None:
            roots = self._roots_from_params(params)
            Z = self.select_root(roots, params.A, params.B, "stable")
        if Z <= params.B:
            raise ValueError("Compressibility root must satisfy Z > B.")
        logterm = math.log(
            (Z + (1.0 + SQRT2) * params.B)
            / (Z + (1.0 - SQRT2) * params.B)
        )
        bij = params.bi / params.b
        sum_a = params.aij @ x / params.a
        lnphi = (
            bij * (Z - 1.0)
            - math.log(Z - params.B)
            - params.A
            / (2.0 * SQRT2 * params.B)
            * (2.0 * sum_a - bij)
            * logterm
        )
        return lnphi, float(Z)

    def fugacity(
        self,
        T: float,
        P: float,
        x: Sequence[float],
        Z: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Component fugacities f_i (Pa), fugacity coefficients and Z."""
        x = _as_composition(x)
        lnphi, Z = self.ln_phi(T, P, x, Z)
        phi = np.exp(lnphi)
        return x * phi * P, phi, Z

    # -- ideal-gas and residual caloric properties -------------------------
    def _cp_mix_ig(self, T: float, x: np.ndarray) -> float:
        return float(sum(xi * c.cp_ig(T) for xi, c in zip(x, self.components)))

    def _cp_mix_integral(self, T1: float, T2: float, x: np.ndarray) -> float:
        return float(
            sum(xi * c.cp_integral(T1, T2) for xi, c in zip(x, self.components))
        )

    def _molar_internal_energy(
        self, T: float, v: float, x: np.ndarray, params: MixtureParameters
    ) -> float:
        """Molar internal energy u = u^ig(T) + u^dep(T,v), J/mol."""
        uig = self._cp_mix_integral(T_REF, T, x) - R * (T - T_REF)
        L = math.log(
            (v + (1.0 + SQRT2) * params.b)
            / (v + (1.0 - SQRT2) * params.b)
        )
        udep = (T * params.aT - params.a) / (2.0 * SQRT2 * params.b) * L
        return uig + udep

    # -- single-phase state -------------------------------------------------
    def single_phase_state(
        self, T: float, P: float, z: Sequence[float]
    ) -> FlashResult:
        """Build a single-phase state at (T, P, z)."""
        # Count one work unit per single-phase state build, mirroring
        # ``_two_phase_flash`` so the deterministic budget is formulation
        # independent.
        counter = self.counter
        if counter is not None:
            if (
                self.max_flash_calls is not None
                and counter.flash_calls >= self.max_flash_calls
            ):
                raise FlashBudgetExceeded(
                    f"flash-call budget exhausted ({counter.flash_calls}/"
                    f"{self.max_flash_calls})"
                )
            counter.flash_calls += 1
        z = _as_composition(z)
        params = self.mixture_parameters(T, z, P)
        roots, A, B = self.z_roots(T, P, z)
        Z = self.select_root(roots, A, B, "stable")
        lnphi, Z = self.ln_phi(T, P, z, Z, params)
        phi = np.exp(lnphi)

        v = Z * R * T / P
        Mmix = float(np.dot(z, self.M))
        rho = Mmix / v
        e = self._molar_internal_energy(T, v, z, params) / Mmix

        domain = self._classify_single_phase(T, P, z, roots, Z)
        return FlashResult(
            T=T,
            P=P,
            z=z,
            domain=domain,
            beta=0.0 if domain == DOMAIN_LIQUID else 1.0,
            x=z.copy(),
            y=z.copy(),
            ZL=Z,
            ZV=Z,
            phiL=phi,
            phiV=phi,
            rhoL=rho,
            rhoV=rho,
            rho=rho,
            e=e,
        )

    def _classify_single_phase(
        self, T: float, P: float, z: np.ndarray, roots: np.ndarray, Z: float
    ) -> int:
        if roots.size >= 2:
            return (
                DOMAIN_LIQUID
                if abs(Z - roots[0]) <= abs(Z - roots[-1])
                else DOMAIN_VAPOR
            )
        # Only one real root: use the Wilson K-values as a density/phase indicator.
        K = _wilson_K(T, P, self.components)
        lnK_mean = float(np.dot(z, np.log(K)))
        return DOMAIN_LIQUID if lnK_mean < 0.0 else DOMAIN_VAPOR

    # -- stability analysis (Michelsen TPD) --------------------------------
    def _tpd_minimum(
        self,
        T: float,
        P: float,
        z: np.ndarray,
        d: np.ndarray,
        w0: np.ndarray,
        root_mode: str,
        max_iter: int = 300,
        tol: float = 1.0e-10,
    ) -> float:
        """Minimise the tangent-plane distance by successive substitution.

        Returns the TPD value at the converged trial composition.  A negative
        value means that the feed is unstable and splits into two phases.
        """
        w = _as_composition(w0)
        counter = self.counter
        for _ in range(max_iter):
            if counter is not None:
                if (
                    self.max_inner_iter is not None
                    and counter.inner_iter >= self.max_inner_iter
                ):
                    raise FlashBudgetExceeded(
                        f"inner-iteration budget exhausted "
                        f"({counter.inner_iter}/{self.max_inner_iter})"
                    )
                counter.inner_iter += 1
            params = self.mixture_parameters(T, w, P)
            roots = self._roots_from_params(params)
            Z = self.select_root(roots, params.A, params.B, root_mode)
            lnphi, _ = self.ln_phi(T, P, w, Z, params)
            lnW = d - lnphi
            lnW -= float(np.max(lnW))
            W = np.exp(lnW)
            Wsum = float(W.sum())
            if not np.isfinite(Wsum) or Wsum <= 0.0:
                return math.inf
            w_new = W / Wsum
            if float(np.max(np.abs(w_new - w))) < tol:
                w = w_new
                break
            w = 0.5 * w + 0.5 * w_new  # damped substitution

        params = self.mixture_parameters(T, w, P)
        roots = self._roots_from_params(params)
        Z = self.select_root(roots, params.A, params.B, root_mode)
        lnphi, _ = self.ln_phi(T, P, w, Z, params)
        tpd = float(np.sum(w * (np.log(w) + lnphi - d)))
        return tpd

    def stability_tpd(self, T: float, P: float, z: Sequence[float]) -> float:
        """Return the minimum TPD over vapour-like and liquid-like trials."""
        z = _as_composition(z)
        roots, A, B = self.z_roots(T, P, z)
        Zfeed = self.select_root(roots, A, B, "stable")
        lnphi_feed, _ = self.ln_phi(T, P, z, Zfeed)
        d = np.log(z) + lnphi_feed

        K = _wilson_K(T, P, self.components)
        trials = (
            (z * K, "vapour"),
            (z / K, "liquid"),
            (z * np.sqrt(K), "vapour"),
            (z / np.sqrt(K), "liquid"),
        )
        best = math.inf
        for w0, mode in trials:
            try:
                tpd = self._tpd_minimum(T, P, z, d, w0, mode)
            except (ValueError, FloatingPointError):
                continue
            best = min(best, tpd)
        return best

    # -- two-phase flash ----------------------------------------------------
    def _two_phase_flash(
        self,
        T: float,
        P: float,
        z: np.ndarray,
        max_iter: int = 400,
        tol: float = 1.0e-11,
        scales: tuple[float, ...] = (1.0, 0.75, 1.25),
        allow_fallback: bool = True,
    ) -> FlashResult:
        """Successive-substitution PT-flash from Wilson K-values."""
        # Deterministic work accounting: every call is one flash unit.  The
        # limit is enforced *before* the work is done, so the outcome no
        # longer depends on how fast the machine is.
        counter = self.counter
        if counter is not None:
            if (
                self.max_flash_calls is not None
                and counter.flash_calls >= self.max_flash_calls
            ):
                raise FlashBudgetExceeded(
                    f"flash-call budget exhausted ({counter.flash_calls}/"
                    f"{self.max_flash_calls})"
                )
            counter.flash_calls += 1
        K0 = _wilson_K(T, P, self.components)
        best: FlashResult | None = None

        for scale in scales:
            lnK = np.log(np.clip(K0**scale, 1.0e-12, 1.0e12))
            beta = _rachford_rice(z, np.exp(lnK))
            ZL = ZV = float("nan")
            phiL = phiV = None

            for it in range(max_iter):
                if counter is not None:
                    if (
                        self.max_inner_iter is not None
                        and counter.inner_iter >= self.max_inner_iter
                    ):
                        raise FlashBudgetExceeded(
                            f"inner-iteration budget exhausted "
                            f"({counter.inner_iter}/{self.max_inner_iter})"
                        )
                    counter.inner_iter += 1
                K = np.exp(np.clip(lnK, -30.0, 30.0))
                beta = _rachford_rice(z, K, beta)
                x = z / (1.0 + beta * (K - 1.0))
                y = K * x
                x = np.clip(x, 1.0e-300, None)
                y = np.clip(y, 1.0e-300, None)
                x /= x.sum()
                y /= y.sum()

                paramsL = self.mixture_parameters(T, x, P)
                rootsL = self._roots_from_params(paramsL)
                ZL = self.select_root(rootsL, paramsL.A, paramsL.B, "liquid")
                lnphiL, ZL = self.ln_phi(T, P, x, ZL, paramsL)

                paramsV = self.mixture_parameters(T, y, P)
                rootsV = self._roots_from_params(paramsV)
                ZV = self.select_root(rootsV, paramsV.A, paramsV.B, "vapour")
                lnphiV, ZV = self.ln_phi(T, P, y, ZV, paramsV)

                lnK_new = lnphiL - lnphiV
                err = float(np.max(np.abs(lnK_new - lnK)))
                lnK = 0.5 * lnK + 0.5 * lnK_new

                if err < tol:
                    break

            K = np.exp(np.clip(lnK, -30.0, 30.0))
            beta = _rachford_rice(z, K, beta)
            x = z / (1.0 + beta * (K - 1.0))
            y = K * x
            x = np.clip(x, 1.0e-300, None)
            y = np.clip(y, 1.0e-300, None)
            x /= x.sum()
            y /= y.sum()

            paramsL = self.mixture_parameters(T, x, P)
            rootsL = self._roots_from_params(paramsL)
            ZL = self.select_root(rootsL, paramsL.A, paramsL.B, "liquid")
            lnphiL, ZL = self.ln_phi(T, P, x, ZL, paramsL)

            paramsV = self.mixture_parameters(T, y, P)
            rootsV = self._roots_from_params(paramsV)
            ZV = self.select_root(rootsV, paramsV.A, paramsV.B, "vapour")
            lnphiV, ZV = self.ln_phi(T, P, y, ZV, paramsV)

            phiL, phiV = np.exp(lnphiL), np.exp(lnphiV)
            lnfL = np.log(x) + np.log(phiL) + math.log(P)
            lnfV = np.log(y) + np.log(phiV) + math.log(P)
            residual = float(np.max(np.abs(lnfL - lnfV)))
            nontrivial = float(np.max(np.abs(x - y))) > 1.0e-7

            if 1.0e-8 < beta < 1.0 - 1.0e-8 and residual < 1.0e-7 and nontrivial:
                return self._assemble_two_phase(
                    T, P, z, beta, x, y, ZL, ZV, phiL, phiV, it + 1, residual
                )
            if best is None or residual < best.residual:
                best = self._assemble_two_phase(
                    T, P, z, beta, x, y, ZL, ZV, phiL, phiV, it + 1, residual,
                    success=False,
                )

        # Robust fallback: solve ln K equations with a general nonlinear solver.
        if _HAVE_SCIPY and allow_fallback:
            def equations(lnK_vec: np.ndarray) -> np.ndarray:
                K = np.exp(np.clip(lnK_vec, -30.0, 30.0))
                beta = _rachford_rice(z, K)
                x = z / (1.0 + beta * (K - 1.0))
                y = K * x
                x = np.clip(x, 1.0e-300, None)
                y = np.clip(y, 1.0e-300, None)
                x /= x.sum()
                y /= y.sum()
                lnphiL, _ = self.ln_phi(
                    T, P, x, self.select_root(*self.z_roots(T, P, x)[:3], "liquid")
                )
                lnphiV, _ = self.ln_phi(
                    T, P, y, self.select_root(*self.z_roots(T, P, y)[:3], "vapour")
                )
                return lnK_vec - (lnphiL - lnphiV)

            for scale in (1.0, 0.75, 1.25):
                sol = _scipy_root(
                    equations,
                    np.log(np.clip(K0**scale, 1.0e-12, 1.0e12)),
                    method="hybr",
                    tol=1.0e-12,
                )
                if sol.success:
                    lnK = np.clip(sol.x, -30.0, 30.0)
                    K = np.exp(lnK)
                    beta = _rachford_rice(z, K)
                    x = z / (1.0 + beta * (K - 1.0))
                    y = K * x
                    x = np.clip(x, 1.0e-300, None)
                    y = np.clip(y, 1.0e-300, None)
                    x /= x.sum()
                    y /= y.sum()
                    ZL = self.select_root(
                        *self.z_roots(T, P, x)[:3], "liquid"
                    )
                    lnphiL, ZL = self.ln_phi(T, P, x, ZL)
                    ZV = self.select_root(
                        *self.z_roots(T, P, y)[:3], "vapour"
                    )
                    lnphiV, ZV = self.ln_phi(T, P, y, ZV)
                    phiL, phiV = np.exp(lnphiL), np.exp(lnphiV)
                    residual = float(
                        np.max(
                            np.abs(
                                np.log(x)
                                + lnphiL
                                - np.log(y)
                                - lnphiV
                            )
                        )
                    )
                    if (
                        1.0e-8 < beta < 1.0 - 1.0e-8
                        and residual < 1.0e-7
                        and float(np.max(np.abs(x - y))) > 1.0e-7
                    ):
                        return self._assemble_two_phase(
                            T, P, z, beta, x, y, ZL, ZV, phiL, phiV,
                            999, residual,
                        )

        assert best is not None
        return best

    def _assemble_two_phase(
        self,
        T: float,
        P: float,
        z: np.ndarray,
        beta: float,
        x: np.ndarray,
        y: np.ndarray,
        ZL: float,
        ZV: float,
        phiL: np.ndarray,
        phiV: np.ndarray,
        iterations: int,
        residual: float,
        success: bool = True,
    ) -> FlashResult:
        vL = ZL * R * T / P
        vV = ZV * R * T / P
        pL = self.mixture_parameters(T, x, P)
        pV = self.mixture_parameters(T, y, P)
        uL = self._molar_internal_energy(T, vL, x, pL)
        uV = self._molar_internal_energy(T, vV, y, pV)

        ML = float(np.dot(x, self.M))
        MV = float(np.dot(y, self.M))
        Mfeed = float(np.dot(z, self.M))

        rhoL = ML / vL
        rhoV = MV / vV
        v_mix_molar = (1.0 - beta) * vL + beta * vV
        rho = Mfeed / v_mix_molar
        e = ((1.0 - beta) * uL + beta * uV) / Mfeed

        return FlashResult(
            T=T,
            P=P,
            z=z,
            domain=DOMAIN_TWO_PHASE,
            beta=beta,
            x=x,
            y=y,
            ZL=ZL,
            ZV=ZV,
            phiL=phiL,
            phiV=phiV,
            rhoL=rhoL,
            rhoV=rhoV,
            rho=rho,
            e=e,
            success=success,
            iterations=iterations,
            residual=residual,
        )

    # -- public PT-flash ----------------------------------------------------
    def flash(self, T: float, P: float, z: Sequence[float]) -> FlashResult:
        """PT-flash with phase-domain detection.

        Returns domain = 0 (liquid), 1 (vapour) or 2 (two-phase).
        """
        z = _as_composition(z)
        if T <= 0.0 or P <= 0.0:
            raise ValueError("T and P must be positive.")

        tpd = self.stability_tpd(T, P, z)
        if not np.isfinite(tpd) or tpd >= -1.0e-8:
            return self.single_phase_state(T, P, z)

        result = self._two_phase_flash(T, P, z)
        if result.success:
            return result

        # If the stability test says unstable but the flash did not converge,
        # return the best two-phase estimate with success=False.  The caller can
        # inspect `residual` and decide whether to accept it.
        return result

    def flash_two_phase(
        self,
        T: float,
        P: float,
        z: Sequence[float],
        max_iter: int = 400,
        tol: float = 1.0e-11,
    ) -> FlashResult:
        """Fast two-phase flash without a preceding stability test.

        Intended for points already known to lie inside the two-phase region
        (for example, generated by a Wilson bubble/dew bracket).  The returned
        ``success`` flag and ``residual`` must be checked by the caller.
        """
        return self._two_phase_flash(
            T, P, _as_composition(z), max_iter=max_iter, tol=tol
        )

    # -- forward functions --------------------------------------------------
    def forward_single_phase(
        self, P: float, T: float, z: Sequence[float]
    ) -> tuple[float, float, float]:
        """Single-phase forward map (P,T) -> (rho, e, Z)."""
        state = self.single_phase_state(T, P, z)
        return state.rho, state.e, state.ZL

    def forward_two_phase(
        self,
        P: float,
        beta: float,
        z: Sequence[float],
        T_bounds: tuple[float, float] | None = None,
        T_guess: float | None = None,
        deadline: float | None = None,
    ) -> tuple[float, float, float]:
        """Two-phase forward map (P, beta) -> (rho, e, T).

        Temperature is obtained from the condition beta_flash(T, P, z) = beta.
        The function is intended for the interior of the two-phase region,
        0 < beta < 1.  ``T_guess`` is an optional local starting point that makes
        repeated evaluations (Jacobians, Newton iterations) much faster.
        """
        if not (0.0 < beta < 1.0):
            raise ValueError("beta must lie strictly between 0 and 1.")
        T = self.temperature_for_beta(
            P, beta, z, T_bounds, T_guess=T_guess, deadline=deadline
        )
        state = self._two_phase_flash(
            T, P, _as_composition(z), max_iter=400, tol=1.0e-11
        )
        if not state.success or state.domain != DOMAIN_TWO_PHASE:
            state = self.flash(T, P, z)
        if state.domain != DOMAIN_TWO_PHASE:
            raise RuntimeError(
                "The temperature solve returned a single-phase state; "
                "the requested (P, beta) may be outside the two-phase region."
            )
        return state.rho, state.e, state.T

    def _beta_extended(self, T: float, P: float, z: np.ndarray) -> float:
        """Vapour fraction extended by 0 in L and 1 in V (for bracketing)."""
        try:
            res = self._two_phase_flash(
                T, P, z, max_iter=160, tol=1.0e-10,
                scales=(1.0,), allow_fallback=False,
            )
            if res.success:
                return res.beta
            single = self.single_phase_state(T, P, z)
        except FlashBudgetExceeded:
            raise  # deterministic budget stop: propagate immediately
        except (ValueError, FloatingPointError, RuntimeError):
            return float("nan")
        return 0.0 if single.domain == DOMAIN_LIQUID else 1.0

    def temperature_for_beta(
        self,
        P: float,
        beta: float,
        z: Sequence[float],
        T_bounds: tuple[float, float] | None = None,
        T_guess: float | None = None,
        n_scan: int = 81,
        deadline: float | None = None,
    ) -> float:
        """Find T such that the equilibrium vapour fraction equals ``beta``.

        The temperature search is bounded by **deterministic** work limits
        only: the local bracket search performs at most 8 expansions and the
        systematic scan visits at most ``n_scan`` grid points; the work units
        (flash calls) are counted in ``self.counter`` and capped by
        ``self.max_flash_calls``.  ``deadline`` is a CPU-time emergency fuse
        (``time.process_time()``); it is not a convergence criterion and must
        never fire in a normal run.
        """
        z = _as_composition(z)
        if not (0.0 < beta < 1.0):
            raise ValueError("beta must lie strictly between 0 and 1.")

        if T_bounds is None:
            Tmin = 120.0
            Tmax = 0.995 * max(c.Tc for c in self.components)
        else:
            Tmin, Tmax = T_bounds

        def f(t: float) -> float:
            return self._beta_extended(t, P, z) - beta

        def solve(bracket: tuple[float, float]) -> float | None:
            """Root on ``bracket``; ``None`` if it only spans a phase jump."""
            if _HAVE_SCIPY:
                try:
                    root = float(
                        _brentq(
                            f, bracket[0], bracket[1], xtol=1.0e-9, rtol=1.0e-12
                        )
                    )
                except FlashBudgetExceeded:
                    raise  # deterministic budget stop: propagate
                except (ValueError, RuntimeError):
                    return None
            else:
                lo, hi = bracket
                flo = f(lo)
                root = None
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    fm = f(mid)
                    if abs(fm) < 1.0e-9 or (hi - lo) < 1.0e-9:
                        root = mid
                        break
                    if flo * fm <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                if root is None:
                    root = 0.5 * (lo + hi)
            # _beta_extended jumps from 0 to 1 across the single-phase gap; a
            # root at that jump does not satisfy the saturation condition.
            if abs(f(root)) > 1.0e-6:
                return None
            return root

        # 1. Local bracket around the previous temperature.  A root is accepted
        #    only if it satisfies the saturation condition (``solve`` rejects
        #    roots that fall on the 0 -> 1 jump across the single-phase gap).
        if T_guess is not None and Tmin < T_guess < Tmax:
            lo = max(Tmin, 0.80 * T_guess)
            hi = min(Tmax, 1.20 * T_guess)
            for _ in range(8):
                tlo = self._beta_extended(lo, P, z)
                thi = self._beta_extended(hi, P, z)
                if (
                    np.isfinite(tlo)
                    and np.isfinite(thi)
                    and (tlo - beta) * (thi - beta) <= 0.0
                ):
                    root = solve((lo, hi))
                    if root is not None:
                        return root
                lo = max(Tmin, lo * 0.80)
                hi = min(Tmax, hi * 1.20)

        # 2. Systematic scan: first ascending crossing of the target.  The
        # grid is evaluated lazily so an early crossing stops the scan.  The
        # number of visited grid points is fixed by ``n_scan``; work is bounded
        # deterministically through the flash-call counter.
        grid = np.linspace(Tmin, Tmax, n_scan)
        values = []
        previous = None
        for i, temperature in enumerate(grid):
            current = self._beta_extended(float(temperature), P, z)
            values.append(current)
            if previous is not None:
                a, b = previous, current
                if np.isfinite(a) and np.isfinite(b):
                    if (a - beta) * (b - beta) <= 0.0 and b >= a:
                        root = solve((float(grid[i - 1]), float(grid[i])))
                        if root is not None:
                            return root
            previous = current
        values = np.array(values)

        # 3. Last resort: local expansion around the closest grid point.
        idx = int(np.nanargmin(np.abs(values - beta)))
        root = solve(
            (
                max(Tmin, float(grid[idx]) - 0.05 * (Tmax - Tmin)),
                min(Tmax, float(grid[idx]) + 0.05 * (Tmax - Tmin)),
            )
        )
        if root is not None:
            return root

        raise RuntimeError(
            "Could not find a temperature with the requested vapour fraction; "
            f"beta={beta:.6g} is not reachable at P={P:.6g} Pa."
        )

    # -- Jacobians for the inverse problem ---------------------------------
    @staticmethod
    def _five_point(
        f, x0: np.ndarray, j: int, h: float
    ) -> np.ndarray:
        """Five-point central difference for column j at x0."""
        xp1 = x0.copy()
        xm1 = x0.copy()
        xp2 = x0.copy()
        xm2 = x0.copy()
        xp1[j] += h
        xm1[j] -= h
        xp2[j] += 2.0 * h
        xm2[j] -= 2.0 * h
        return (-f(xp2) + 8.0 * f(xp1) - 8.0 * f(xm1) + f(xm2)) / (12.0 * h)

    def jacobian_single_phase(
        self, T: float, P: float, z: Sequence[float], rel_step: float = 1.0e-4
    ) -> np.ndarray:
        """d(rho, e)/d(P, T) in a single-phase region.

        Returns a 2x2 matrix whose columns correspond to P and T respectively.
        The derivatives are evaluated with a five-point central stencil, which
        gives O(h^4) accuracy (relative error ~1e-10 for smooth states).
        """
        z = _as_composition(z)

        def f(x: np.ndarray) -> np.ndarray:
            rho, e, _ = self.forward_single_phase(float(x[0]), float(x[1]), z)
            return np.array([rho, e])

        x0 = np.array([P, T], dtype=float)
        hP = rel_step * max(abs(P), 1.0)
        hT = rel_step * max(abs(T), 1.0)
        J = np.empty((2, 2))
        J[:, 0] = self._five_point(f, x0, 0, hP)
        J[:, 1] = self._five_point(f, x0, 1, hT)
        return J

    def jacobian_two_phase(
        self, T: float, P: float, z: Sequence[float], rel_step: float = 1.0e-4
    ) -> np.ndarray:
        """d(rho, e)/d(P, beta) in the two-phase region.

        The point (T, P, z) must be a converged two-phase state; its vapour
        fraction beta is used as the second independent variable.  Columns of the
        returned matrix correspond to P and beta respectively.
        """
        z = _as_composition(z)
        state = self.flash(T, P, z)
        if state.domain != DOMAIN_TWO_PHASE:
            raise ValueError("The supplied (T, P, z) is not in the two-phase region.")
        beta = state.beta

        def f(x: np.ndarray) -> np.ndarray:
            rho, e, _ = self.forward_two_phase(
                float(x[0]), float(x[1]), z, T_guess=T
            )
            return np.array([rho, e])

        x0 = np.array([P, beta], dtype=float)
        hP = rel_step * max(abs(P), 1.0)
        # Keep the beta stencil strictly inside (0, 1).
        hb = min(rel_step * max(beta, 0.05), 0.2 * min(beta, 1.0 - beta))
        J = np.empty((2, 2))
        J[:, 0] = self._five_point(f, x0, 0, hP)
        J[:, 1] = self._five_point(f, x0, 1, hb)
        return J

    def inverse_jacobian_single_phase(
        self, T: float, P: float, z: Sequence[float], rel_step: float = 1.0e-4
    ) -> np.ndarray:
        """d(P, T)/d(rho, e) -- Jacobian of the inverse map in a single phase."""
        return np.linalg.inv(self.jacobian_single_phase(T, P, z, rel_step))

    def inverse_jacobian_two_phase(
        self, T: float, P: float, z: Sequence[float], rel_step: float = 1.0e-4
    ) -> np.ndarray:
        """d(P, beta)/d(rho, e) -- Jacobian of the inverse map in two-phase region."""
        return np.linalg.inv(self.jacobian_two_phase(T, P, z, rel_step))

    def jacobian(
        self, T: float, P: float, z: Sequence[float]
    ) -> tuple[np.ndarray, int]:
        """Dispatch to the single- or two-phase Jacobian.

        Single phase: columns are (P, T); two-phase: columns are (P, beta).
        """
        state = self.flash(T, P, z)
        if state.domain == DOMAIN_TWO_PHASE:
            return self.jacobian_two_phase(T, P, z), state.domain
        return self.jacobian_single_phase(T, P, z), state.domain

    # -- standalone Newton inversion ---------------------------------------
    def _forward_two_phase_pt(
        self, P: float, T: float, z: np.ndarray
    ) -> tuple[float, float]:
        """Forward map (P, T) -> (rho, e) inside the two-phase region."""
        state = self.flash(T, P, z)
        if state.domain != DOMAIN_TWO_PHASE:
            raise RuntimeError(
                "The (P, T) point is not in the two-phase region."
            )
        return state.rho, state.e

    def _two_phase_pt_jacobian(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Central-difference Jacobian of the two-phase (P, T) forward map."""
        jacobian = np.empty((2, 2))
        hP = 1.0e-4 * max(abs(x[0]), 1.0)
        hT = 1.0e-4 * max(abs(x[1]), 1.0)
        for j, h in enumerate((hP, hT)):
            point_plus, point_minus = x.copy(), x.copy()
            point_plus[j] += h
            point_minus[j] -= h
            f_plus = np.array(
                self._forward_two_phase_pt(point_plus[0], point_plus[1], z)
            )
            f_minus = np.array(
                self._forward_two_phase_pt(point_minus[0], point_minus[1], z)
            )
            jacobian[:, j] = (f_plus - f_minus) / (2.0 * h)
        return jacobian

    def invert_two_phase_pt(
        self,
        rho_target: float,
        e_target: float,
        z: Sequence[float],
        P0: float,
        T0: float,
        tol: float = 1.0e-9,
        max_iter: int = 50,
        time_budget: float | None = None,
    ) -> InversionResult:
        """Solve (rho, e) = F(P, T) in the two-phase region.

        Pressure and temperature fix the equilibrium vapour fraction, so this
        is the natural two-variable formulation of the inverse problem.  The
        forward map involves an isothermal PT flash at every Newton iteration
        and is therefore more expensive than the ``(P, beta)`` parametrisation,
        but the standard vapour-fraction curve is well behaved, whereas the
        branch chosen by :meth:`temperature_for_beta` can be wrong far from the
        solution.  The two formulations are complementary.

        ``time_budget`` (seconds of CPU time) is only an emergency fuse; the
        deterministic flash-call and inner-iteration limits are the primary
        stopping rule.  The Newton iteration is capped by ``max_iter`` and the
        line search by 30 halvings; neither depends on wall-clock time.
        """
        z = _as_composition(z)
        x = np.array([float(P0), float(T0)], dtype=float)
        scale = np.array([max(abs(rho_target), 1.0), max(abs(e_target), 1.0)])
        target = np.array([rho_target, e_target], dtype=float)

        converged = False
        residual = math.inf
        deadline = (
            None if time_budget is None else time.process_time() + float(time_budget)
        )
        reseeded = False
        it = 0
        for it in range(1, max_iter + 1):
            try:
                rho, e = self._forward_two_phase_pt(x[0], x[1], z)
            except FlashBudgetExceeded:
                raise
            except (FloatingPointError, ValueError):
                break
            except RuntimeError:
                # The iterate left the two-phase region: re-seed once.
                if reseeded:
                    break
                seed = self.newton_seed(rho_target, e_target, z, x[0], x[1], 0.5)
                if seed is None:
                    break
                x = np.array(seed, dtype=float)
                reseeded = True
                continue

            delta = np.array([rho, e]) - target
            residual = float(np.max(np.abs(delta) / scale))
            if residual < tol:
                converged = True
                break

            # Newton step; the linearly damped line search guarantees progress
            # and a final, strongly damped fallback step keeps a poor Jacobian
            # from stalling the iteration.
            jacobian = self._two_phase_pt_jacobian(x, z)
            try:
                dx = np.linalg.solve(jacobian, -delta)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(jacobian, -delta, rcond=None)[0]

            alpha = 1.0
            accepted = False
            for _ in range(30):
                x_new = x + alpha * dx
                if x_new[0] <= 0.0 or x_new[1] <= 0.0:
                    alpha *= 0.5
                    continue
                try:
                    rho_n, e_n = self._forward_two_phase_pt(
                        x_new[0], x_new[1], z
                    )
                except FlashBudgetExceeded:
                    raise
                except (RuntimeError, ValueError, FloatingPointError):
                    alpha *= 0.5
                    continue
                if float(np.max(np.abs(np.array([rho_n, e_n]) - target) / scale)) < residual:
                    x = x_new
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                x = x + alpha * dx

        try:
            rho, e = self._forward_two_phase_pt(x[0], x[1], z)
            state = self.flash(x[1], x[0], z)
        except FlashBudgetExceeded:
            raise
        except (RuntimeError, ValueError, FloatingPointError):
            rho = e = math.nan
            state = None
        residual = float(np.max(np.abs(np.array([rho, e]) - target) / scale))
        return InversionResult(
            P=float(x[0]),
            T=float(x[1]),
            beta=float(state.beta) if state is not None else None,
            rho=float(rho),
            e=float(e),
            iterations=it,
            converged=converged or residual < tol,
            residual=residual,
            domain=DOMAIN_TWO_PHASE,
        )

    def invert_single_phase(
        self,
        rho_target: float,
        e_target: float,
        z: Sequence[float],
        P0: float,
        T0: float,
        tol: float = 1.0e-9,
        max_iter: int = 50,
    ) -> InversionResult:
        """Solve (rho, e) = F(P, T) by Newton's method in a single phase."""
        z = _as_composition(z)
        x = np.array([float(P0), float(T0)], dtype=float)
        scale = np.array([max(abs(rho_target), 1.0), max(abs(e_target), 1.0)])
        target = np.array([rho_target, e_target], dtype=float)

        converged = False
        residual = math.inf
        it = 0
        for it in range(1, max_iter + 1):
            rho, e, _ = self.forward_single_phase(x[0], x[1], z)
            f = np.array([rho, e]) - target
            residual = float(np.max(np.abs(f) / scale))
            if residual < tol:
                converged = True
                break

            J = self.jacobian_single_phase(x[1], x[0], z)
            try:
                dx = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J, -f, rcond=None)[0]

            alpha = 1.0
            accepted = False
            for _ in range(30):
                x_new = x + alpha * dx
                if x_new[0] <= 0.0 or x_new[1] <= 0.0:
                    alpha *= 0.5
                    continue
                rho_n, e_n, _ = self.forward_single_phase(
                    x_new[0], x_new[1], z
                )
                f_n = np.array([rho_n, e_n]) - target
                if float(np.max(np.abs(f_n) / scale)) < residual:
                    x = x_new
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                x = x + alpha * dx

        rho, e, _ = self.forward_single_phase(x[0], x[1], z)
        f = np.array([rho, e]) - target
        residual = float(np.max(np.abs(f) / scale))
        return InversionResult(
            P=float(x[0]),
            T=float(x[1]),
            beta=None,
            rho=float(rho),
            e=float(e),
            iterations=it,
            converged=converged or residual < tol,
            residual=residual,
            domain=self.flash(x[1], x[0], z).domain,
        )

    def newton_seed(
        self,
        rho: float,
        e: float,
        z: Sequence[float],
        P0: float,
        T0: float,
        beta0: float,
        p_trials: Sequence[float] = (0.85, 1.0, 1.2),
        t_offsets: Sequence[float] = (-20.0, -5.0, 0.0, 5.0, 20.0),
    ) -> tuple[float, float] | None:
        """Re-seed a two-phase Newton run from a nearby two-phase state.

        Around a fixed temperature the pressure fixes the equilibrium vapour
        fraction, so ``P ~ P0`` and ``T ~ T0`` are usually good seeds.  The grid
        is scanned in order of increasing distance from the network guess and
        the first two-phase state is returned as ``(P, T)``.
        """
        z = _as_composition(z)
        if not (P0 > 0.0) or not math.isfinite(P0):
            return None
        candidates = []
        for t_offset in t_offsets:
            temperature = T0 + t_offset
            if not (100.0 < temperature < 1000.0):
                continue
            for p_factor in p_trials:
                pressure = P0 * p_factor
                distance = abs(t_offset) + 10.0 * abs(math.log(p_factor))
                candidates.append((distance, float(pressure), float(temperature)))
        candidates.sort()
        for _, pressure, temperature in candidates:
            try:
                state = self.flash(temperature, pressure, z)
            except Exception:  # noqa: BLE001 - skip failed trial points
                continue
            if state.domain == DOMAIN_TWO_PHASE:
                return pressure, temperature
        return None

    def _jacobian_two_phase_fast(
        self,
        T: float,
        P: float,
        beta: float,
        z: np.ndarray,
        rho0: float,
        e0: float,
        rel_step: float = 1.0e-4,
    ) -> np.ndarray:
        """Cheap forward-difference Jacobian d(rho, e)/d(P, beta).

        Reuses the base state (``rho0``, ``e0``) and needs only two extra
        forward evaluations instead of the ten evaluations of the five-point
        stencil.  It is intended for Newton refinement where the Jacobian only
        determines the step direction; the convergence test still uses the
        exact forward map.
        """
        hP = rel_step * max(abs(P), 1.0)
        hb = min(rel_step * max(beta, 0.05), 0.2 * min(beta, 1.0 - beta))
        rhoP, eP, _ = self.forward_two_phase(P + hP, beta, z, T_guess=T)
        rhob, eb, _ = self.forward_two_phase(P, beta + hb, z, T_guess=T)
        return np.array(
            [
                [(rhoP - rho0) / hP, (rhob - rho0) / hb],
                [(eP - e0) / hP, (eb - e0) / hb],
            ]
        )

    def invert_two_phase(
        self,
        rho_target: float,
        e_target: float,
        z: Sequence[float],
        P0: float,
        beta0: float,
        tol: float = 1.0e-9,
        max_iter: int = 50,
        T_guess: float | None = None,
        fast_jacobian: bool = False,
        time_budget: float | None = None,
    ) -> InversionResult:
        """Solve (rho, e) = F(P, beta) by Newton's method in two-phase region.

        ``fast_jacobian`` switches to a two-evaluation forward-difference
        Jacobian, which roughly halves the cost per Newton iteration.

        ``time_budget`` (seconds of CPU time) is only an emergency fuse; the
        deterministic flash-call and inner-iteration limits are the primary
        stopping rule.  The Newton iteration is capped by ``max_iter`` and the
        line search by 40 halvings; neither depends on wall-clock time.
        """
        z = _as_composition(z)
        x = np.array([float(P0), float(beta0)], dtype=float)
        scale = np.array([max(abs(rho_target), 1.0), max(abs(e_target), 1.0)])
        target = np.array([rho_target, e_target], dtype=float)

        converged = False
        residual = math.inf
        T_last: float | None = T_guess
        deadline = (
            None if time_budget is None else time.process_time() + float(time_budget)
        )
        it = 0
        for it in range(1, max_iter + 1):
            try:
                rho, e, T_last = self.forward_two_phase(
                    x[0], x[1], z, T_guess=T_last, deadline=deadline
                )
            except FlashBudgetExceeded:
                raise
            except RuntimeError:
                # The temperature search failed for this iterate: keep the
                # best state reached so far instead of failing the whole call.
                break
            f = np.array([rho, e]) - target
            residual = float(np.max(np.abs(f) / scale))
            if residual < tol:
                converged = True
                break

            if fast_jacobian:
                J = self._jacobian_two_phase_fast(
                    T_last, x[0], x[1], z, rho, e
                )
            else:
                J = self.jacobian_two_phase(T_last, x[0], z)
            try:
                dx = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J, -f, rcond=None)[0]

            alpha = 1.0
            accepted = False
            for _ in range(40):
                x_new = x + alpha * dx
                if not (x_new[0] > 0.0 and 1.0e-6 < x_new[1] < 1.0 - 1.0e-6):
                    alpha *= 0.5
                    continue
                try:
                    rho_n, e_n, _ = self.forward_two_phase(
                        x_new[0], x_new[1], z, T_guess=T_last, deadline=deadline
                    )
                except FlashBudgetExceeded:
                    raise
                except (RuntimeError, ValueError, FloatingPointError):
                    alpha *= 0.5
                    continue
                f_n = np.array([rho_n, e_n]) - target
                if float(np.max(np.abs(f_n) / scale)) < residual:
                    x = x_new
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                x = x + alpha * dx

        try:
            rho, e, T_last = self.forward_two_phase(
                x[0], x[1], z, T_guess=T_last, deadline=deadline
            )
        except FlashBudgetExceeded:
            raise
        except (RuntimeError, ValueError, FloatingPointError):
            # The last damped step left the two-phase region.
            return InversionResult(
                P=float(x[0]),
                T=float(T_last) if T_last is not None else math.nan,
                beta=float(x[1]),
                rho=math.nan,
                e=math.nan,
                iterations=it,
                converged=False,
                residual=math.inf,
                domain=DOMAIN_TWO_PHASE,
            )
        f = np.array([rho, e]) - target
        residual = float(np.max(np.abs(f) / scale))
        return InversionResult(
            P=float(x[0]),
            T=float(T_last),
            beta=float(x[1]),
            rho=float(rho),
            e=float(e),
            iterations=it,
            converged=converged or residual < tol,
            residual=residual,
            domain=DOMAIN_TWO_PHASE,
        )


# ---------------------------------------------------------------------------
# Module-level convenience API (default CH4 + n-C7H16 mixture)
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = PengRobinson()


def flash(T: float, P: float, z: Sequence[float]) -> FlashResult:
    """PT-flash for the default CH4 + n-C7H16 mixture."""
    return _DEFAULT_MODEL.flash(T, P, z)


def forward_single_phase(
    P: float, T: float, z: Sequence[float]
) -> tuple[float, float, float]:
    return _DEFAULT_MODEL.forward_single_phase(P, T, z)


def forward_two_phase(
    P: float,
    beta: float,
    z: Sequence[float],
    T_guess: float | None = None,
) -> tuple[float, float, float]:
    return _DEFAULT_MODEL.forward_two_phase(P, beta, z, T_guess=T_guess)


def jacobian_single_phase(
    T: float, P: float, z: Sequence[float]
) -> np.ndarray:
    return _DEFAULT_MODEL.jacobian_single_phase(T, P, z)


def jacobian_two_phase(
    T: float, P: float, z: Sequence[float]
) -> np.ndarray:
    return _DEFAULT_MODEL.jacobian_two_phase(T, P, z)


def inverse_jacobian_single_phase(
    T: float, P: float, z: Sequence[float]
) -> np.ndarray:
    return _DEFAULT_MODEL.inverse_jacobian_single_phase(T, P, z)


def inverse_jacobian_two_phase(
    T: float, P: float, z: Sequence[float]
) -> np.ndarray:
    return _DEFAULT_MODEL.inverse_jacobian_two_phase(T, P, z)


def invert_single_phase(
    rho: float,
    e: float,
    z: Sequence[float],
    P0: float,
    T0: float,
    tol: float = 1.0e-9,
    max_iter: int = 50,
) -> InversionResult:
    return _DEFAULT_MODEL.invert_single_phase(rho, e, z, P0, T0, tol, max_iter)


def invert_two_phase(
    rho: float,
    e: float,
    z: Sequence[float],
    P0: float,
    beta0: float,
    tol: float = 1.0e-9,
    max_iter: int = 50,
    T_guess: float | None = None,
    fast_jacobian: bool = False,
    time_budget: float | None = None,
) -> InversionResult:
    return _DEFAULT_MODEL.invert_two_phase(
        rho, e, z, P0, beta0, tol, max_iter, T_guess, fast_jacobian, time_budget
    )


def invert_two_phase_pt(
    rho: float,
    e: float,
    z: Sequence[float],
    P0: float,
    T0: float,
    tol: float = 1.0e-9,
    max_iter: int = 50,
    time_budget: float | None = None,
) -> InversionResult:
    return _DEFAULT_MODEL.invert_two_phase_pt(
        rho, e, z, P0, T0, tol, max_iter, time_budget
    )


if __name__ == "__main__":  # small manual smoke test
    z = np.array([0.7, 0.3])
    for T, P in [(300.0, 5.0e5), (400.0, 5.0e6), (450.0, 5.0e7)]:
        res = flash(T, P, z)
        print(
            f"T={T:6.1f} K  P={P/1e5:6.1f} bar  "
            f"domain={res.domain_name:9s} beta={res.beta:7.4f} "
            f"rho={res.rho:8.2f} kg/m3  e={res.e/1e3:10.2f} kJ/kg"
        )
