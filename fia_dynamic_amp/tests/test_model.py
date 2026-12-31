"""Textbook checks for the FIA / dynamic-amplifier model. Run from the topic
folder:  python3 -m unittest discover -s tests"""
import os
import sys
import unittest
from dataclasses import replace
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import (Tech, FIAParams, ekv_id, ekv_gm, ut, simulate_fia, fia_gain,  # noqa: E402
                   bias_gm_total, integrator_noise_theory, integrator_noise_from_gain,
                   fia_weak_inversion_gain, pipelined_sar_sndr, gain_error_sndr_theory,
                   ns_sar_sqnr, rc_ktc_sim, KB)


class TestDevice(unittest.TestCase):
    def test_square_law_strong_inversion(self):
        b, vth, n = 4e-3, 0.3, 1.3
        vgs = 1.0
        idd = ekv_id(vgs, 1.5, b, vth, n, ut(300), 0.0)
        self.assertAlmostEqual(idd / (b * (vgs - vth) ** 2 / (2 * n)), 1.0, delta=0.03)

    def test_weak_inversion_gm_over_id(self):
        b, vth, n, U = 4e-3, 0.5, 1.3, ut(300)
        g = ekv_gm(0.2, 0.5, b, vth, n, U, 0.0)
        i = ekv_id(0.2, 0.5, b, vth, n, U, 0.0)
        self.assertAlmostEqual(g / i * n * U, 1.0, delta=0.01)


class TestFIA(unittest.TestCase):
    def setUp(self):
        self.tk = Tech()

    def test_short_time_gain_equals_gm_T_over_CL(self):
        tk = replace(self.tk, lam=0.0)
        gm, _ = bias_gm_total(tk)
        T = 0.3e-9
        _, _, g, _ = fia_gain(tk, FIAParams(t_int=T, Cres=100e-12, dt=0.5e-12))
        self.assertAlmostEqual(float(g) / (gm * T / 100e-15), 1.0, delta=0.02)

    def test_weak_inversion_log_gain_formula(self):
        # deep weak inversion (Vth 0.55 V, vgs 0.45 V), no CLM, tiny Cpar
        tk = replace(self.tk, vthn=0.55, vthp=0.55, lam=0.0, betan=40e-3, betap=40e-3)
        Cres, CL = 200e-15, 100e-15
        d = tk.at_temp()
        I0 = ekv_id(0.45, 0.45, d["betan"], d["vthn"], tk.n, d["Ut"], 0.0)
        tau = tk.n * d["Ut"] * Cres / I0
        T = 5 * tau
        fp = FIAParams(t_int=T, Cres=Cres, CL=CL, Cpar_frac=0.01, dt=T / 6000)
        _, _, g, _ = fia_gain(tk, fp, vid=1e-3)
        self.assertAlmostEqual(float(g) / fia_weak_inversion_gain(Cres, CL, T, tau), 1.0, delta=0.05)

    def test_common_mode_self_regulation(self):
        fp = FIAParams(t_int=2e-9, Cpar_frac=0.01)
        r = simulate_fia(self.tk, fp, 0.0, vcm_off=0.05)
        rf = simulate_fia(self.tk, replace(fp, Cres=1e-9), 0.0, vcm_off=0.05, fixed_rails=True)
        self.assertLess(abs(float(r["vocm_final"])), 0.01)
        self.assertGreater(abs(float(rf["vocm_final"])), 0.2)

    def test_reservoir_charge_balance(self):
        # charge lost by the reservoir differential mode = 2 * (charge per
        # side drawn by the shoot-through current); with Cpar -> small the
        # plates move by equal and opposite amounts
        r = simulate_fia(self.tk, FIAParams(t_int=2e-9, Cpar_frac=0.01), 0.0)
        dVT = 0.9 - r["VT"][-1]
        dVB = r["VB"][-1]
        self.assertAlmostEqual(float(dVT / dVB), 1.0, delta=0.03)

    def test_integrator_noise_constant_gm(self):
        tk = replace(self.tk, lam=0.0)
        gm, _ = bias_gm_total(tk)
        T = 0.5e-9
        rn = simulate_fia(tk, FIAParams(t_int=T, Cres=100e-12), np.zeros(3000), noise=True,
                          seed=9, n_save=5)
        th, _ = integrator_noise_theory(gm, T, 100e-15, tk.Temp, tk.gamma)
        self.assertAlmostEqual(rn["vod_final"].var() / th, 1.0, delta=0.1)

    def test_noise_from_gain_formula_consistent(self):
        gm, T, CL = 1e-3, 1e-9, 100e-15
        _, vin2 = integrator_noise_theory(gm, T, CL)
        self.assertAlmostEqual(integrator_noise_from_gain(gm * T / CL, CL) / vin2, 1.0, places=9)

    def test_ktc(self):
        v = rc_ktc_sim(1e3, 100e-15, n_trials=6000)
        self.assertAlmostEqual(v / (KB * 300 / 100e-15), 1.0, delta=0.06)


class TestADCUse(unittest.TestCase):
    def test_ideal_pipelined_sar_sndr(self):
        s = pipelined_sar_sndr(8.0)
        self.assertAlmostEqual(s, 6.02 * 12 + 1.76 + 20 * np.log10(0.98), delta=1.0)

    def test_gain_error_sndr_matches_theory(self):
        for eps in (0.01, 0.03):
            self.assertAlmostEqual(pipelined_sar_sndr(8.0 * (1 + eps)),
                                   gain_error_sndr_theory(eps), delta=1.5)

    def test_ns_sar_first_order_sqnr(self):
        # NTF = 1 - z^-1: SQNR = 6.02N + 1.76 - 5.17 + 30log10(OSR) at full scale
        osr, bits, amp = 16, 8, 0.5
        th = 6.02 * bits + 1.76 - 5.17 + 30 * np.log10(osr) + 20 * np.log10(amp)
        self.assertAlmostEqual(ns_sar_sqnr(1.0, bits=bits, osr=osr, amp=amp), th, delta=2.0)

    def test_ns_sar_shaping_beats_plain_quantizer(self):
        # an undithered sine makes the plain quantizer error tonal, so only
        # the ordering is checked here
        self.assertGreater(ns_sar_sqnr(1.0, osr=16) - ns_sar_sqnr(0.0, osr=16), 10.0)

if __name__ == "__main__":
    unittest.main()
