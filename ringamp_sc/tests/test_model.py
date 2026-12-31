"""Textbook checks for the ringamp SC model. Run from the topic folder:
    python3 -m unittest discover -s tests"""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import (RingampParams, SCStage, simulate_ringamp, simulate_linear_ota,  # noqa: E402
                   closed_loop_gain_error, ota_output_noise_theory, rc_ktc_sim,
                   oscillation_flag, dead_zone_error_bound, output_current, KB)


class TestSCNetwork(unittest.TestCase):
    def setUp(self):
        self.sc = SCStage()

    def test_beta_and_gain(self):
        self.assertAlmostEqual(self.sc.gain, 4.0)
        self.assertAlmostEqual(self.sc.beta, 200 / 1100)

    def test_closed_loop_gain_error_finite_A(self):
        # single-stage OTA with A0 = gm*ro = 50: relative error 1/(1+A*beta)
        gm, A0 = 5e-3, 50.0
        vt = np.array([0.1, 0.2, -0.15])
        vo = simulate_linear_ota(gm, A0 / gm, self.sc, vt, t_end=8e-9)
        rel = 1 - vo / vt
        expect = closed_loop_gain_error(A0, self.sc.beta)
        np.testing.assert_allclose(rel, expect, rtol=0.02)

    def test_high_gain_reaches_ideal(self):
        vo = simulate_linear_ota(5e-3, 1e5 / 5e-3, self.sc, np.array([0.2]), t_end=10e-9)
        self.assertLess(abs(vo[0] - 0.2) / 0.2, 1e-4)

    def test_ota_noise_gamma_kT_over_beta_C(self):
        gm = 5e-3
        tgt = np.zeros(3000)
        vo = simulate_linear_ota(gm, 1e9, self.sc, tgt, t_end=6e-9, dt=1e-12, noise=True, seed=11)
        theory = ota_output_noise_theory(gm, self.sc)
        self.assertAlmostEqual(vo.var() / theory, 1.0, delta=0.1)

    def test_ktc(self):
        v = rc_ktc_sim(1e3, 1e-12, n_trials=6000)
        self.assertAlmostEqual(v / (KB * 300 / 1e-12), 1.0, delta=0.06)


class TestRingamp(unittest.TestCase):
    def setUp(self):
        self.p = RingampParams()
        self.sc = SCStage()

    def test_no_dead_zone_oscillates_large_dead_zone_stable(self):
        r = simulate_ringamp(self.p, self.sc, 0.2, VDZ=np.array([0.0, 0.05]), t_end=2e-9)
        osc = oscillation_flag(r["err"], r["t"])
        self.assertTrue(osc[0])
        self.assertFalse(osc[1])

    def test_final_error_inside_dead_zone_bound(self):
        steps = np.linspace(-0.3, 0.3, 13)
        for vdz in (0.02, 0.05):
            r = simulate_ringamp(self.p, self.sc, steps, VDZ=vdz, t_end=2e-9)
            self.assertFalse(oscillation_flag(r["err"], r["t"]).any())
            bound = vdz / (2 * self.p.A1 * self.sc.beta)
            self.assertLess(np.abs(r["err_final"]).max(), bound)

    def test_dead_zone_bound_formula(self):
        self.assertAlmostEqual(dead_zone_error_bound(self.p, self.sc),
                               self.p.VDZ / (2 * self.p.A1 * self.sc.beta))

    def test_slew_rate(self):
        # during slewing the drive is clipped at VDD/2: SR = I(VDD/2)/C_Leff
        r = simulate_ringamp(self.p, self.sc, 0.3, t_end=0.3e-9, n_save=3000)
        slope = np.diff(r["vo"].ravel()) / np.diff(r["t"])
        A1, A2, t1, t2, gm3, Imax = self.p.scaled()
        sr = output_current(self.p.VDD / 2, gm3, Imax, self.p.Vs) / self.sc.CLeff
        # rail and lambda factors at the start: (1 + lam*VDD/2)
        sr *= 1 + self.p.lam * (self.p.VDD / 2)
        self.assertAlmostEqual(slope.max() / sr, 1.0, delta=0.05)

    def test_default_settles_to_12b_in_1p2ns(self):
        steps = np.linspace(-0.3, 0.3, 13)
        r = simulate_ringamp(self.p, self.sc, steps, t_end=1.2e-9)
        self.assertLess(np.abs(r["err_final"]).max(), 0.29e-3)

    def test_noise_deterministic_seed(self):
        a = simulate_ringamp(self.p, self.sc, np.full(20, 0.1), t_end=0.5e-9, noise=True, seed=5)
        b = simulate_ringamp(self.p, self.sc, np.full(20, 0.1), t_end=0.5e-9, noise=True, seed=5)
        np.testing.assert_array_equal(a["err_final"], b["err_final"])


if __name__ == "__main__":
    unittest.main()
