"""Sweeps for the inverter-based OTA / delta-sigma model. Writes results.json
and PNGs. Run from this folder:  python3 sweeps.py   (about 1 minute)"""
import json
import time
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (InvTech, DSMParams, inverter_vtc, inverter_params, run_dsm, coherent_sine,
                   sndr_inband, spur_dbc, noise_density_inverter, noise_density_diffpair,
                   sqnr_theory, thermal_snr_db)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 110})
t0 = time.time()
TK = InvTech()
DP = DSMParams()
N = 2 ** 14
OSR = DP.osr
KS = [11, 17, 23]                       # signal bins (in band = 64 bins)
AMP = DP.Vref / 2                       # -6 dBFS
res = {"tech": vars(TK).copy(), "dsm": {k: getattr(DP, k) for k in DP.__dataclass_fields__},
       "N": N, "signal_bins": KS, "amp_dBFS": -6.0}


def mean_sndr(v_rows, ks):
    s = [sndr_inband(v, k, OSR)[0] for v, k in zip(v_rows, ks)]
    return float(-10 * np.log10(np.mean(10 ** (-np.array(s) / 10)))), s


def batch(cfgs, amp=AMP, order=2, seed=0):
    """cfgs: list of (label, InvTech, DSMParams). Each is run at the 3 signal
    bins; returns {label: mean SNDR}."""
    cases, us, keys = [], [], []
    for lab, tk, dp in cfgs:
        for k in KS:
            cases.append((tk, replace(dp, order=order)))
            us.append(coherent_sine(N, k, amp))
            keys.append(lab)
    r = run_dsm(np.array(us), cases, seed=seed)
    out = {}
    for lab in dict.fromkeys(keys):
        idx = [i for i, kk in enumerate(keys) if kk == lab]
        out[lab] = mean_sndr(r["v"][idx], KS)[0]
    return out, r


# 1) inverter characteristics -------------------------------------------------------
vdds = np.array([0.7, 0.8, 0.9, 1.0, 1.1])
pars = [inverter_params(replace(TK, VDD=float(v))) for v in vdds]
vdd_f = np.linspace(0.65, 1.15, 21)
parf = [inverter_params(replace(TK, VDD=float(v))) for v in vdd_f]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for i, v in enumerate(vdds):
    vin = np.linspace(0, v, 400)
    ax[0].plot(vin, inverter_vtc(vin, replace(TK, VDD=float(v))), color=C[i], label=f"VDD = {v:.1f} V")
ax[0].set(xlabel="vin [V]", ylabel="vout [V]", title="Inverter transfer (EKV + CLM + DIBL)")
ax[0].legend(fontsize=8)
ax[1].plot(vdd_f, [20 * np.log10(p["A0"]) for p in parf], color=C[0], label="single inverter A0")
ax[1].plot(vdd_f, [40 * np.log10(p["A0"]) for p in parf], color=C[1], label="two cascaded (A0²)")
ax[1].set(xlabel="VDD [V]", ylabel="DC gain [dB]", title="Gain vs supply")
ax[1].legend(fontsize=8)
ax[2].plot(vdd_f, [(p["VM"] - DP.vcm_ref) * 1e3 for p in parf], color=C[2])
ax[2].set(xlabel="VDD [V]", ylabel="VM − Vcm,ref [mV]",
          title="Trip point offset vs supply (Vcm,ref = 0.45 V)")
fig.tight_layout()
fig.savefig("fig1_inverter.png")
plt.close(fig)
res["inverter"] = {f"{v:.1f}V": {"VM_V": p["VM"], "A0": p["A0"], "A0_dB": 20 * np.log10(p["A0"]),
                                 "Vh_V": p["Vh"], "Iq_uA": p["Iq"] * 1e6, "gm_mS": p["gm"] * 1e3,
                                 "gm_over_I": p["gm"] / p["Iq"]}
                   for v, p in zip(vdds, pars)}
p9 = pars[2]
res["supply_sensitivity"] = {"dVM_dVDD": float(np.gradient([p["VM"] for p in parf], vdd_f)[10]),
                             "dA0dB_dVDD_per_V": float(np.gradient([20 * np.log10(p["A0"]) for p in parf], vdd_f)[10])}

# 2) SNDR vs OTA gain, with / without auto-zero (noiseless) --------------------------
gains = [5, 10, 20, 30, 50, 100, 300, 1000, 3000]
AZS = ("none", "offset", "cds")
cfg = [(f"A={g}|{az}", TK, replace(DP, ota=f"A={g}", az=az, settle=False))
       for g in gains for az in AZS]
cfg += [("ideal|none", TK, replace(DP, ota="ideal", az="none"))]
s2, _ = batch(cfg, order=2)
s1, _ = batch(cfg, order=1)
ideal2, ideal1 = s2["ideal|none"], s1["ideal|none"]
AZL = {"none": "no auto-zero", "offset": "offset auto-zero", "cds": "ideal CDS"}
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for o, sd, mk in ((2, s2, "o-"), (1, s1, "s--")):
    for j, az in enumerate(("none", "cds")):
        ax.semilogx(gains, [sd[f"A={g}|{az}"] for g in gains], mk, color=C[j], ms=4,
                    label=f"order {o}, {AZL[az]}")
    ax.axhline(sd["ideal|none"], color=INK2, lw=1, ls=":")
    ax.text(4.2, sd["ideal|none"] + 1, f"ideal OTA, order {o}", ha="left", fontsize=8, color=INK2)
A0nom = p9["A0"]
for a, nm in ((A0nom, "single inverter"), (A0nom ** 2, "two-stage")):
    ax.axvline(a, color=INK2, lw=1, ls="--")
    ax.text(a * 1.08, 42, nm, rotation=90, fontsize=8, color=INK2, va="bottom")
ax.set(xlabel="OTA DC gain A [V/V]", ylabel="SNDR [dB] (1-bit, OSR 128, −6 dBFS)",
       title="Modulator SNDR vs OTA gain (noiseless; offset AZ = no AZ at 0.9 V)", ylim=(40, 108))
ax.legend(fontsize=7.5, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig("fig2_sndr_vs_gain.png")
plt.close(fig)
res["sndr_vs_gain"] = {"gains": gains,
                       **{f"order{o}_{az}": [round(sd[f"A={g}|{az}"], 2) for g in gains]
                          for o, sd in ((2, s2), (1, s1)) for az in AZS},
                       "ideal_order2": ideal2, "ideal_order1": ideal1,
                       "linear_theory_order2_dB": sqnr_theory(2, OSR, 1, -6.02),
                       "linear_theory_order1_dB": sqnr_theory(1, OSR, 1, -6.02)}

# 3) SNDR vs supply ------------------------------------------------------------------------
vs = np.round(np.arange(0.70, 1.101, 0.05), 3)
variants = {
    "single inverter, offset AZ, CMFB": dict(ota="single", az="offset", cmfb=0.5),
    "single inverter, ideal CDS, CMFB": dict(ota="single", az="cds", cmfb=0.5),
    "two-stage, offset AZ, CMFB": dict(ota="two_stage", az="offset", cmfb=0.5),
    "single inverter, no AZ, no CMFB": dict(ota="single", az="none", cmfb=0.0),
    "two-stage, offset AZ, CMFB, thermal noise": dict(ota="two_stage", az="offset", cmfb=0.5, noise=True),
}
cfg = [(f"{nm}|{v}", replace(TK, VDD=float(v)), replace(DP, **kw)) for nm, kw in variants.items() for v in vs]
cfg.append(("ideal noise", TK, replace(DP, ota="ideal", noise=True)))
s3, r3 = batch(cfg, order=2, seed=3)
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for i, nm in enumerate(variants):
    ax.plot(vs, [s3[f"{nm}|{v}"] for v in vs], "o-", color=C[i], ms=4, label=nm)
ax.axhline(s3["ideal noise"], color=INK2, lw=1, ls=":")
ax.text(1.1, s3["ideal noise"] + 1, "ideal OTA + kT/C", ha="right", fontsize=8, color=INK2)
ax.set(xlabel="VDD [V]  (Vcm,ref fixed at 0.45 V, fs = 10 MHz)", ylabel="SNDR [dB]",
       title="Supply sensitivity of the inverter-based 2nd-order modulator", ylim=(0, 95))
ax.legend(fontsize=7.5, loc="lower center")
fig.tight_layout()
fig.savefig("fig3_sndr_vs_vdd.png")
plt.close(fig)
res["sndr_vs_vdd"] = {"VDD": vs.tolist(), **{nm: [round(s3[f"{nm}|{v}"], 2) for v in vs] for nm in variants},
                      "ideal_with_noise": s3["ideal noise"],
                      "predicted_thermal_snr_dB": thermal_snr_db(DP, AMP)}
# settling at low VDD
gm_lo = inverter_params(replace(TK, VDD=0.7))["gm"]

# 4) common-mode handling ----------------------------------------------------------------
cms = np.array([-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05])
cfg = [(f"{cm}|{c}", TK, replace(DP, ota="two_stage", vcm_in=float(cm), cmfb=c)) for cm in cms for c in (0.0, 0.5)]
s4, r4 = batch(cfg, order=2, seed=4)
# trace of output CM for +20 mV input CM offset, first signal bin
idx_on = [i for i in range(len(cfg) * 3) if i // 3 == list(dict.fromkeys([c[0] for c in cfg])).index("0.02|0.5")][0]
idx_off = [i for i in range(len(cfg) * 3) if i // 3 == list(dict.fromkeys([c[0] for c in cfg])).index("0.02|0.0")][0]
y1 = r4["y1"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
nn = 400
ax[0].plot(np.arange(nn), 1e3 * (y1[:nn, idx_off, :].mean(axis=1)), color=C[7], label="no CMFB")
ax[0].plot(np.arange(nn), 1e3 * (y1[:nn, idx_on, :].mean(axis=1)), color=C[0], label="SC CMFB (50 %/cycle)")
ax[0].set(xlabel="clock cycle", ylabel="integrator-1 output CM − Vcm,ref [mV]",
          title="Input CM offset +20 mV, pseudo-differential integrator")
ax[0].legend(fontsize=8)
ax[1].plot(cms * 1e3, [s4[f"{cm}|0.0"] for cm in cms], "o-", color=C[7], ms=4, label="no CMFB")
ax[1].plot(cms * 1e3, [s4[f"{cm}|0.5"] for cm in cms], "s-", color=C[0], ms=4, label="SC CMFB")
ax[1].set(xlabel="input common-mode offset [mV]", ylabel="SNDR [dB]",
          title="SNDR vs input CM offset (two-stage, offset AZ)", ylim=(0, 95))
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig4_common_mode.png")
plt.close(fig)
res["common_mode"] = {"vcm_in_mV": (cms * 1e3).tolist(),
                      "no_cmfb": [round(s4[f"{cm}|0.0"], 2) for cm in cms],
                      "cmfb": [round(s4[f"{cm}|0.5"], 2) for cm in cms]}

# 5) supply ripple and half-circuit mismatch -------------------------------------------------
KR, RIP = 41, 0.010
mis = [0.0, 0.005, 0.02]
cases, labs = [], []
for m in mis:
    for az in ("none", "offset"):
        cases.append((TK, replace(DP, ota="two_stage", az=az, ripple_amp=RIP, ripple_bin=KR,
                                  dvth_mis=m)))
        labs.append((m, az))
r5 = run_dsm(coherent_sine(N, KS[0], AMP), cases, seed=5)
spur = {}
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for i, (m, az) in enumerate(labs):
    s, P = sndr_inband(r5["v"][i], KS[0], OSR)
    spur[f"mis{m*1e3:g}mV|AZ{az}"] = {"spur_dBc": round(spur_dbc(P, KS[0], KR), 2), "sndr": round(s, 2)}
    if az == "none":
        f = np.arange(len(P))
        Pn = 10 * np.log10(P / P[KS[0] - 3:KS[0] + 4].sum() + 1e-30)
        ax.plot(f[1:200], Pn[1:200], color=C[i // 2], lw=1.2, label=f"ΔVth(n-half) = {m*1e3:g} mV, two-stage, no AZ")
ax.axvline(N / (2 * OSR), color=INK2, lw=1, ls="--")
ax.text(N / (2 * OSR) + 2, -20, "band edge", fontsize=8, color=INK2)
ax.annotate("ripple tone", (KR, -72), (KR + 20, -45), fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
ax.set(xlabel="FFT bin", ylabel="power re. signal [dB]",
       title=f"{RIP*1e3:.0f} mV VDD ripple at bin {KR}: half-circuit mismatch sets the spur",
       ylim=(-170, 5))
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig("fig5_supply_ripple.png")
plt.close(fig)
res["supply_ripple"] = {"ripple_mV": RIP * 1e3, "ripple_bin": KR, "spurs": spur}

# 6) noise efficiency: inverter vs differential pair -----------------------------------------
I = np.logspace(-6, np.log10(3e-4), 25)
ni = noise_density_inverter(I, TK)
nd = noise_density_diffpair(I, TK)
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.loglog(I * 1e6, np.sqrt(ni) * 1e9, color=C[0], label="pseudo-diff inverter pair")
ax.loglog(I * 1e6, np.sqrt(nd) * 1e9, color=C[1], label="5-T OTA (diff pair + mirror)")
ax.set(xlabel="total supply current [µA]", ylabel="input-referred thermal noise [nV/√Hz]",
       title="Noise for the same current (EKV gm, γ = 1)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig6_noise_efficiency.png")
plt.close(fig)
k20 = np.argmin(np.abs(I - 20e-6))
res["noise_efficiency"] = {"I_uA": float(I[k20] * 1e6), "inverter_nV_rtHz": float(np.sqrt(ni[k20]) * 1e9),
                           "diffpair_nV_rtHz": float(np.sqrt(nd[k20]) * 1e9),
                           "power_ratio_dB": float(10 * np.log10(nd[k20] / ni[k20]))}
res["runtime_s"] = round(time.time() - t0, 1)
with open("results.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
for k in ("supply_sensitivity", "sndr_vs_gain", "sndr_vs_vdd", "common_mode", "supply_ripple",
          "noise_efficiency", "runtime_s"):
    print(k, json.dumps(res[k], default=float))
