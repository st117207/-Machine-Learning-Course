"""Unit tests for src/eos_pr.py.

Run with either
    python src/test_eos.py -v
or
    python -m unittest discover -s src -p "test_*.py" -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eos_pr  # noqa: E402
from eos_pr import (  # noqa: E402
    COMPONENTS,
    DOMAIN_LIQUID,
    DOMAIN_TWO_PHASE,
    DOMAIN_VAPOR,
    R,
    PengRobinson,
)

Z = np.array([0.7, 0.3])  # overall composition: 70 % CH4, 30 % n-C7H16

# A well-conditioned two-phase state used by several tests.
TWO_PHASE_T = 400.0  # K
TWO_PHASE_P = 50.0e5  # Pa
TWO_PHASE_BETA = 0.7072675417360216  # equilibrium vapour mole fraction


class TestPureComponentData(unittest.TestCase):
    """Critical constants and PR parameter definitions."""

    def test_critical_constants(self) -> None:
        ch4 = COMPONENTS["CH4"]
        self.assertAlmostEqual(ch4.Tc, 190.564, places=3)
        self.assertAlmostEqual(ch4.Pc, 4.5992e6, delta=1.0)
        self.assertAlmostEqual(ch4.omega, 0.01142, places=5)
        self.assertAlmostEqual(ch4.M, 16.0425e-3, places=9)

        c7 = COMPONENTS["C7H16"]
        self.assertAlmostEqual(c7.Tc, 540.2, places=3)
        self.assertAlmostEqual(c7.Pc, 2.736e6, delta=1.0)
        self.assertAlmostEqual(c7.omega, 0.3495, places=4)
        self.assertAlmostEqual(c7.M, 100.2019e-3, places=9)

    def test_peng_robinson_parameter_definitions(self) -> None:
        """ac and b must reproduce the standard PR dimensionless constants."""
        for component in COMPONENTS.values():
            omega_a = component.ac() * component.Pc / (R * R * component.Tc**2)
            omega_b = component.b() * component.Pc / (R * component.Tc)
            self.assertAlmostEqual(omega_a, 0.45724, places=5)
            self.assertAlmostEqual(omega_b, 0.07780, places=5)

    def test_ideal_gas_cp_is_physical(self) -> None:
        """Cp_ig must be positive and close to NIST values in the working range."""
        # NIST reference values at 298.15 and 500 K, J/(mol K).
        references = {
            "CH4": ((298.15, 35.69), (500.0, 46.63)),
            "C7H16": ((298.15, 165.20), (500.0, 252.09)),
        }
        for name, points in references.items():
            component = COMPONENTS[name]
            for temperature, expected in points:
                self.assertAlmostEqual(
                    component.cp_ig(temperature), expected, delta=1.0
                )
                self.assertGreater(component.cp_ig(temperature), 0.0)


class TestFlashAndFugacity(unittest.TestCase):
    """PT-flash and phase-equilibrium conditions."""

    def setUp(self) -> None:
        self.pr = PengRobinson()

    def test_phase_domain_classification(self) -> None:
        liquid = self.pr.flash(450.0, 500.0e5, Z)
        self.assertEqual(liquid.domain, DOMAIN_LIQUID)

        vapour = self.pr.flash(400.0, 1.0e5, Z)
        self.assertEqual(vapour.domain, DOMAIN_VAPOR)

        two_phase = self.pr.flash(TWO_PHASE_T, TWO_PHASE_P, Z)
        self.assertEqual(two_phase.domain, DOMAIN_TWO_PHASE)

    def test_fugacity_equality_in_two_phase(self) -> None:
        """f_i^L must equal f_i^V for every component."""
        state = self.pr.flash(TWO_PHASE_T, TWO_PHASE_P, Z)
        self.assertEqual(state.domain, DOMAIN_TWO_PHASE)
        self.assertGreater(state.beta, 0.0)
        self.assertLess(state.beta, 1.0)
        self.assertTrue(state.success)

        # The stored fugacities are x_i phi_i^L P and y_i phi_i^V P.
        np.testing.assert_allclose(state.fL, state.fV, rtol=1.0e-8, atol=1.0e-3)

        # Recompute independently from the fugacity-coefficient routine.
        lnphi_l, zl = self.pr.ln_phi(
            TWO_PHASE_T, TWO_PHASE_P, state.x, state.ZL
        )
        lnphi_v, zv = self.pr.ln_phi(
            TWO_PHASE_T, TWO_PHASE_P, state.y, state.ZV
        )
        f_l = state.x * np.exp(lnphi_l) * TWO_PHASE_P
        f_v = state.y * np.exp(lnphi_v) * TWO_PHASE_P
        np.testing.assert_allclose(f_l, f_v, rtol=1.0e-8, atol=1.0e-3)

        # Material balance and normalisation.
        self.assertAlmostEqual(float(np.sum(state.x)), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(state.y)), 1.0, places=12)
        np.testing.assert_allclose(
            (1.0 - state.beta) * state.x + state.beta * state.y,
            Z,
            rtol=1.0e-10,
            atol=1.0e-12,
        )

    def test_fugacity_equality_second_state(self) -> None:
        """A second two-phase point guards against a lucky coincidence."""
        state = self.pr.flash(300.0, 1.0e5, Z)
        self.assertEqual(state.domain, DOMAIN_TWO_PHASE)
        np.testing.assert_allclose(state.fL, state.fV, rtol=1.0e-8, atol=1.0e-4)

    def test_single_phase_mass_density(self) -> None:
        """Ideal-gas limit: rho ~ P M / (R T) at low pressure."""
        state = self.pr.flash(400.0, 1.0e5, Z)
        m_mix = float(np.dot(Z, [COMPONENTS["CH4"].M, COMPONENTS["C7H16"].M]))
        rho_ideal = 1.0e5 * m_mix / (R * 400.0)
        self.assertAlmostEqual(state.rho / rho_ideal, 1.0, delta=2.0e-2)


class TestStandaloneNewton(unittest.TestCase):
    """Forward/inverse consistency of the standalone Newton solver."""

    def setUp(self) -> None:
        self.pr = PengRobinson()

    def _assert_roundtrip(self, result, P_expected, T_expected, beta_expected=None):
        self.assertTrue(result.converged)
        self.assertLess(result.residual, 1.0e-8)
        self.assertAlmostEqual(result.P / P_expected, 1.0, delta=1.0e-7)
        self.assertAlmostEqual(result.T / T_expected, 1.0, delta=1.0e-7)
        if beta_expected is not None:
            self.assertAlmostEqual(result.beta, beta_expected, delta=1.0e-7)

    def test_single_phase_liquid_roundtrip(self) -> None:
        T0, P0 = 450.0, 500.0e5
        state = self.pr.flash(T0, P0, Z)
        self.assertEqual(state.domain, DOMAIN_LIQUID)

        result = self.pr.invert_single_phase(
            state.rho,
            state.e,
            Z,
            P0 * 1.01,
            T0 * 0.99,
        )
        self._assert_roundtrip(result, P0, T0)

    def test_single_phase_vapour_roundtrip(self) -> None:
        T0, P0 = 400.0, 1.0e5
        state = self.pr.flash(T0, P0, Z)
        self.assertEqual(state.domain, DOMAIN_VAPOR)

        result = self.pr.invert_single_phase(
            state.rho,
            state.e,
            Z,
            P0 * 1.02,
            T0 * 1.01,
        )
        self._assert_roundtrip(result, P0, T0)

    def test_two_phase_roundtrip(self) -> None:
        state = self.pr.flash(TWO_PHASE_T, TWO_PHASE_P, Z)
        self.assertEqual(state.domain, DOMAIN_TWO_PHASE)

        # Also check that the (P, beta) forward map reproduces the flash state.
        rho, e, T = self.pr.forward_two_phase(
            TWO_PHASE_P, state.beta, Z, T_guess=TWO_PHASE_T
        )
        self.assertAlmostEqual(rho / state.rho, 1.0, delta=1.0e-8)
        self.assertAlmostEqual(e / state.e, 1.0, delta=1.0e-8)
        self.assertAlmostEqual(T / TWO_PHASE_T, 1.0, delta=1.0e-7)

        result = self.pr.invert_two_phase(
            state.rho,
            state.e,
            Z,
            TWO_PHASE_P * 1.01,
            state.beta + 0.005,
            T_guess=TWO_PHASE_T,
        )
        self._assert_roundtrip(result, TWO_PHASE_P, TWO_PHASE_T, state.beta)

    def test_jacobian_finite_and_well_conditioned(self) -> None:
        state = self.pr.flash(450.0, 500.0e5, Z)
        J = self.pr.jacobian_single_phase(450.0, 500.0e5, Z)
        self.assertTrue(np.all(np.isfinite(J)))
        self.assertGreater(abs(np.linalg.det(J)), 0.0)
        np.testing.assert_allclose(
            J @ self.pr.inverse_jacobian_single_phase(450.0, 500.0e5, Z),
            np.eye(2),
            atol=1.0e-6,
        )

        J2 = self.pr.jacobian_two_phase(TWO_PHASE_T, TWO_PHASE_P, Z)
        self.assertTrue(np.all(np.isfinite(J2)))
        self.assertGreater(abs(np.linalg.det(J2)), 0.0)
        np.testing.assert_allclose(
            J2 @ self.pr.inverse_jacobian_two_phase(TWO_PHASE_T, TWO_PHASE_P, Z),
            np.eye(2),
            atol=1.0e-5,
        )

    def test_two_phase_pt_roundtrip_and_consistency(self) -> None:
        """(P, T) two-phase inversion must reproduce the flash state exactly."""
        state = self.pr.flash(TWO_PHASE_T, TWO_PHASE_P, Z)
        result = self.pr.invert_two_phase_pt(
            state.rho, state.e, Z, TWO_PHASE_P * 0.98, TWO_PHASE_T + 15.0
        )
        self._assert_roundtrip(result, TWO_PHASE_P, TWO_PHASE_T, state.beta)
        self.assertEqual(result.domain, DOMAIN_TWO_PHASE)

        # The (P, T) forward map and the (P, beta) forward map describe the
        # same physical state.
        rho_pt, e_pt = self.pr._forward_two_phase_pt(
            TWO_PHASE_P, TWO_PHASE_T, np.asarray(Z)
        )
        rho_b, e_b, _ = self.pr.forward_two_phase(
            TWO_PHASE_P, state.beta, Z, T_guess=TWO_PHASE_T
        )
        self.assertAlmostEqual(rho_pt / rho_b, 1.0, delta=1.0e-9)
        self.assertAlmostEqual(e_pt / e_b, 1.0, delta=1.0e-9)

    def test_temperature_for_beta_rejects_phase_jump(self) -> None:
        """A beta that only exists across a 0 -> 1 gap must raise, not "solve"."""
        # This pressure/vapour fraction is measured on a realistic test point.
        z = np.array([0.545, 0.455])
        with self.assertRaises(RuntimeError):
            self.pr.temperature_for_beta(180.9e5 * 1.0001, 0.1203, z, T_guess=371.5)

        # Reachable values must still be found and satisfy the condition.
        state = self.pr.flash(TWO_PHASE_T, TWO_PHASE_P, Z)
        T_found = self.pr.temperature_for_beta(
            TWO_PHASE_P, state.beta, Z, T_guess=TWO_PHASE_T
        )
        self.assertAlmostEqual(T_found / TWO_PHASE_T, 1.0, delta=1.0e-6)

    def test_newton_seed_returns_two_phase_state(self) -> None:
        z = np.asarray(Z)
        seed = self.pr.newton_seed(
            100.0,
            1.0e5,
            z,
            TWO_PHASE_P,
            TWO_PHASE_T,
            0.5,
        )
        self.assertIsNotNone(seed)
        pressure, temperature = seed
        self.assertGreater(pressure, 0.0)
        self.assertEqual(
            self.pr.flash(temperature, pressure, z).domain, DOMAIN_TWO_PHASE
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
