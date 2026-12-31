"""Textbook checks for the inverter-OTA / delta-sigma model. Run from the
topic folder:  python3 -m unittest discover -s tests"""
import os
import sys
import unittest
from dataclasses import replace
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import (InvTech, DSMParams, ekv_id, inverter_params, sc_integrate,  # noqa: E402
                   integrator_pole_linear, ideal_mod_multibit, sqnr_theory, sndr_inband,
                   coherent_sine, run_dsm, thermal_snr_db, _gm_at_current,
                   noise_density_inverter, noise_density_diffpair)


class TestInverter(unittest.TestCase):
    def setUp(self):
        self.tk = InvTech()

    def test_symmetric_trip_point(self):
        p = inverter_params(self.tk)
        self.assertAlmostEqual(p["VM"], self.tk.VDD / 2, delta=1e-3)

    def test_gain_equals_gm_over_gds(self):
        tk = self.tk
        p = inverter_params(tk)
        VM, d = p["VM"], 1e-5
        f = lambda vgs, vds: ekv_id(vgs, vds, tk.betan, tk.vthn, tk.n, tk.Ut, tk.lam, tk.eta)
        gds_n = (f(VM, VM + d) - f(VM, VM - d)) / (2 * d)
        gp = lambda vsd: ekv_id(tk.VDD - VM, vsd, tk.betap, tk.vthp, tk.n, tk.Ut, tk.lam, tk.eta)
        gds_p = (gp(tk.VDD - VM + d) - gp(tk.VDD - VM - d)) / (2 * d)
        self.assertAlmostEqual(p["A0"] / (p["gm"] / (gds_n + gds_p)), 1.0, delta=0.01)

    def test_weak_inversion_gm_over_id(self):
        g = _gm_at_current(np.array([1e-9]), self.tk)[0]
        self.assertAlmostEqual(g / 1e-9 * self.tk.n * self.tk.Ut, 1.0, delta=0.03)

    def test_inverter_noise_advantage(self):
        # same current: inverter gm = gmn+gmp (~2x), no load noise -> lower PSD
        I = np.array([5e-6])
        self.assertLess(noise_density_inverter(I, self.tk)[0], noise_density_diffpair(I, self.tk)[0] / 2)


class TestSCIntegrator(unittest.TestCase):
    def test_linear_pole_and_gain(self):
        A, a, cp = 30.0, 0.25, 0.1
        Ci = 1.0
        Cs, Cp = a * Ci, cp * Ci
        vo, vx = 0.0, 0.0
        vo1, vx1 = sc_integrate(np.array([vo]), np.array([vx]), Cs * 1.0, Cs, Ci, Cp, 0.0, A, 1e4)
        vo2, _ = sc_integrate(vo1, vx1, 0.0, Cs, Ci, Cp, 0.0, A, 1e4)
        p, g = integrator_pole_linear(A, a, cp)
        self.assertAlmostEqual(vo1[0], g, places=6)
        self.assertAlmostEqual(vo2[0] / vo1[0], p, places=6)

    def test_ideal_cds_removes_leakage(self):
        A, a, cp = 10.0, 0.25, 0.1
        Ci, Cs, Cp = 1.0, a, cp
        vo, vx = sc_integrate(np.array([0.0]), np.array([0.0]), Cs * 1.0, Cs, Ci, Cp, 0.0, A, 1e4, az="cds")
        vo2, _ = sc_integrate(vo, vx, 0.0, Cs, Ci, Cp, 0.0, A, 1e4, az="cds")
        self.assertAlmostEqual(vo2[0], vo[0], places=9)      # no leak
        self.assertAlmostEqual(vo[0], Cs / (Ci + (Cs + Ci + Cp) / A), places=6)

    def test_high_gain_is_ideal(self):
        vo, _ = sc_integrate(np.array([0.0]), np.array([0.0]), 0.25 * 0.1, 0.25, 1.0, 0.1, 0.0, 1e7, 1e4)
        self.assertAlmostEqual(vo[0], 0.025, places=7)


class TestModulators(unittest.TestCase):
    def test_first_order_multibit_sqnr(self):
        N, osr, k, amp = 2 ** 14, 32, 37, 10 ** (-3 / 20)
        v = ideal_mod_multibit(coherent_sine(N, k, amp), order=1, bits=4)
        s, _ = sndr_inband(v, k, osr)
        th = sqnr_theory(1, osr, 4, -3) - 20 * np.log10(16 / 15)
        self.assertAlmostEqual(s, th, delta=2.0)

    def test_second_order_multibit_sqnr(self):
        N, osr, k, amp = 2 ** 14, 32, 37, 10 ** (-3 / 20)
        v = ideal_mod_multibit(coherent_sine(N, k, amp), order=2, bits=4)
        s, _ = sndr_inband(v, k, osr)
        th = sqnr_theory(2, osr, 4, -3) - 20 * np.log10(16 / 15)
        self.assertAlmostEqual(s, th, delta=2.0)

    def test_ideal_1bit_dsm_reference(self):
        tk, dp = InvTech(), DSMParams(ota="ideal")
        r = run_dsm(coherent_sine(2 ** 14, 23, 0.2), [(tk, dp)])
        s, _ = sndr_inband(r["v"][0], 23, dp.osr)
        self.assertGreater(s, 78.0)

    def test_thermal_noise_matches_prediction(self):
        tk = InvTech()
        dp0 = DSMParams(ota="ideal")
        ks = [17, 23]
        us = np.array([coherent_sine(2 ** 14, k, 0.2) for k in ks])
        cases = [(tk, dp0)] * 2 + [(tk, replace(dp0, noise=True))] * 2
        r = run_dsm(np.concatenate([us, us]), cases, seed=2)
        p = lambda i, k: 10 ** (-sndr_inband(r["v"][i], k, dp0.osr)[0] / 10)
        q = np.mean([p(0, 17), p(1, 23)])
        tot = np.mean([p(2, 17), p(3, 23)])
        pred = q + 10 ** (-thermal_snr_db(dp0, 0.2) / 10)
        self.assertAlmostEqual(10 * np.log10(tot / pred), 0.0, delta=1.5)

    def test_deterministic(self):
        tk, dp = InvTech(), DSMParams(ota="single", noise=True)
        a = run_dsm(coherent_sine(512, 5, 0.2), [(tk, dp)], seed=1)["v"]
        b = run_dsm(coherent_sine(512, 5, 0.2), [(tk, dp)], seed=1)["v"]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
