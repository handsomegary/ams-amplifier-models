"""Sweeps for the FIA / dynamic-amplifier model. Writes results.json + PNGs.
Run from this folder:  python3 sweeps.py   (about 30-60 s)"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (Tech, FIAParams, DAParams, corner_list, fia_gain, simulate_fia,
                   da_gain, bias_gm_total, integrator_noise_theory, pipelined_sar_sndr,
                   gain_error_sndr_theory, ns_sar_sqnr, integrator_noise_from_gain, KB)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 110})
t0 = time.time()
TK = Tech()
FP = FIAParams()
G_TARGET = 8.0
res = {"tech": {k: getattr(TK, k) for k in TK.__dataclass_fields__},
       "fia": {k: getattr(FP, k) for k in FP.__dataclass_fields__},
       "gain_target": G_TARGET}
gm_tot, id0 = bias_gm_total(TK)
res["bias_TT"] = {"gm_tot_per_side_mS": gm_tot * 1e3, "I_per_side_uA": id0 * 1e6}


def interp_gain_at(t, g_t, T):
    return np.array([np.interp(T, t, g_t[:, i]) for i in range(g_t.shape[1])]) if g_t.ndim == 2 \
        else np.interp(T, t, g_t)


# 1) gain vs integration time and reservoir cap -------------------------------
cres = np.array([150e-15, 300e-15, 500e-15, 1e-12, 100e-12])
t, g, _, r = fia_gain(TK, FIAParams(t_int=10e-9), Cres=cres)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for i, c in enumerate(cres):
    lab = "no reservoir (ideal rails)" if c > 10e-12 else f"Cres = {c*1e15:.0f} fF"
    ax[0].plot(t * 1e9, g[:, i], color=C[i], label=lab)
ax[0].plot(t * 1e9, gm_tot * t / FP.CL, color=INK2, lw=1, ls="--", label="gm·T/CL (constant gm)")
ax[0].set(xlabel="integration time [ns]", ylabel="small-signal gain [V/V]",
          title="FIA gain vs time (TT, 27 °C, 0.9 V, CL = 100 fF)", ylim=(0, 40))
ax[0].legend(fontsize=8)
i5 = 2
ax[1].plot(t * 1e9, r["VT"][:, 0, i5], color=C[0], label="reservoir top VT")
ax[1].plot(t * 1e9, r["VB"][:, 0, i5], color=C[1], label="reservoir bottom VB")
ax[1].plot(t * 1e9, r["VT"][:, 0, i5] - r["VB"][:, 0, i5], color=C[2], label="VT − VB")
ax[1].plot(t * 1e9, 0.45 + r["vocm"][:, 0, i5], color=C[6], ls="--", label="output CM")
ax[1].set(xlabel="integration time [ns]", ylabel="voltage [V]",
          title="Reservoir droop, Cres = 500 fF (self-limiting current)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig1_gain_vs_time.png")
plt.close(fig)
res["gain_vs_time"] = {f"Cres_{c*1e15:.0f}fF": {f"{T*1e9:g}ns": round(float(np.interp(T, t, g[:, i])), 3)
                                               for T in (1e-9, 2e-9, 4e-9, 10e-9)}
                       for i, c in enumerate(cres)}

# 2) common-mode handling -------------------------------------------------------
vcmo = np.linspace(-0.1, 0.1, 9)
cpf = np.array([0.01, 0.03, 0.1, 0.3])
rr = simulate_fia(TK, FIAParams(t_int=2e-9), 0.0, vcm_off=vcmo[:, None], Cpar_frac=cpf[None, :])
rf = simulate_fia(TK, FIAParams(t_int=2e-9, Cres=1e-9), 0.0, vcm_off=vcmo, fixed_rails=True)
fig, ax = plt.subplots(figsize=(6.6, 4))
for j, c in enumerate(cpf):
    ax.plot(vcmo * 1e3, rr["vocm_final"][:, j] * 1e3, "o-", ms=4, color=C[j],
            label=f"FIA, Cpar/Cres = {c:g}")
ax.plot(vcmo * 1e3, np.clip(rf["vocm_final"], -0.45, 0.45) * 1e3, "s--", ms=4, color=C[7],
        label="inverter integrator on fixed rails")
ax.set(xlabel="input common-mode offset [mV]", ylabel="output CM shift after 2 ns [mV]",
       title="Common-mode handling: floating reservoir vs fixed supply")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig2_common_mode.png")
plt.close(fig)
res["cm"] = {"vcm_in_offset_mV": (vcmo * 1e3).tolist(),
             "fia_vocm_mV_by_Cpar": {f"{c:g}": (rr["vocm_final"][:, j] * 1e3).round(2).tolist()
                                     for j, c in enumerate(cpf)},
             "fixed_rails_vocm_mV": (rf["vocm_final"] * 1e3).round(1).tolist()}

# 3) PVT gain spread: five schemes ---------------------------------------------
cl = corner_list()
names = [c[0] for c in cl]
ov = {k: np.array([c[1][k] for c in cl]) for k in cl[0][1]}
inom = names.index("TT/27C/0.90V")
schemes = {}

# (a) FIA, fixed integration time tuned for G_TARGET at TT
t, g, _, _ = fia_gain(TK, FIAParams(t_int=6e-9), **ov)
T_fix = float(np.interp(G_TARGET, g[:, inom], t))
schemes["FIA fixed T"] = np.array([np.interp(T_fix, t, g[:, i]) for i in range(len(cl))])
# (b) FIA run long (8 ns) with a small reservoir: gain set by Cres/CL and gm/I
T_long = 8e-9
lo, hi = 50e-15, 500e-15
for _ in range(14):
    mid = np.sqrt(lo * hi)
    _, _, gm_, _ = fia_gain(TK, FIAParams(t_int=T_long, Cres=mid))
    lo, hi = (mid, hi) if gm_ < G_TARGET else (lo, mid)
C_ratio = float(np.sqrt(lo * hi))
_, _, gR, _ = fia_gain(TK, FIAParams(t_int=T_long, Cres=C_ratio), **ov)
schemes["FIA reservoir-ratio (long T)"] = gR
# (c) FIA with replica timing: a replica FIA with input V_REP stops the
#     integration when its output reaches G_TARGET*V_REP; local mismatch
#     between replica devices gives the replica an offset.
V_REP, NMC, SIG_VT, SIG_B = 25e-3, 40, 3e-3, 0.01
rng = np.random.default_rng(42)
mism = {k: rng.normal(0, SIG_VT, (NMC, 1)) for k in ("dvthn_p", "dvthn_n", "dvthp_p", "dvthp_n")}
mism.update({k: rng.normal(0, SIG_B, (NMC, 1)) for k in ("dbn_p", "dbn_n", "dbp_p", "dbp_n")})
ovr = {k: v[None, :] for k, v in ov.items()}
T_REP_MAX = 10e-9
rrep = simulate_fia(TK, FIAParams(t_int=T_REP_MAX), V_REP, mism=mism, n_save=800, **ovr)
vod_rep = -rrep["vod"]                                      # [t, NMC, corner]
t_rep = rrep["t"]
tgt = G_TARGET * V_REP
t_star = np.full(vod_rep.shape[1:], np.nan)
for i in range(vod_rep.shape[1]):
    for j in range(vod_rep.shape[2]):
        y = vod_rep[:, i, j]
        kx = np.argmax(y >= tgt)
        if y[kx] >= tgt and kx > 0:
            t_star[i, j] = np.interp(tgt, [y[kx - 1], y[kx]], [t_rep[kx - 1], t_rep[kx]])
t, g, _, _ = fia_gain(TK, FIAParams(t_int=T_REP_MAX), n_save=800, **ov)
rep_fail = int(np.isnan(t_star).sum())
g_rep = np.array([[np.interp(t_star[i, j], t, g[:, j]) for j in range(len(cl))]
                  for i in range(NMC)])
schemes["FIA + replica timing"] = g_rep.ravel()[np.isfinite(g_rep.ravel())]
# same, replica perfectly matched (systematic floor: replica runs at 25 mV
# input, the signal is small, so FIA nonlinearity shows up)
r0 = simulate_fia(TK, FIAParams(t_int=T_REP_MAX), V_REP, n_save=800, **ov)
y0 = -r0["vod"]
t0s = np.array([np.interp(tgt, y0[:, j], r0["t"]) for j in range(len(cl))])
schemes["FIA + replica (ideal match)"] = np.array([np.interp(t0s[j], t, g[:, j]) for j in range(len(cl))])
# (d) conventional NMOS dynamic amp, fixed time. Its gain is headroom-limited
#     to about (gm/I)*dVcm (< 8 here), so it is tuned for G_DA = 6 instead.
G_DA = 6.0
Ts = np.linspace(0.5e-9, 3e-9, 26)
gd_nom = np.array([float(da_gain(TK, DAParams(t_int=T))[0]) for T in Ts])
kpk = int(np.argmax(gd_nom))
T_da = float(np.interp(G_DA, gd_nom[:kpk + 1], Ts[:kpk + 1]))
da_peak_gain = float(gd_nom.max())
gda, _ = da_gain(TK, DAParams(t_int=T_da), **ov)
schemes["NMOS DA fixed T"] = gda
# (e) NMOS DA self-timed by output-CM drop (gain ~ gm/I * dVcm)
DV = 0.4
gdc, _ = da_gain(TK, DAParams(t_int=20e-9, dvcm_stop=DV), **ov)
schemes["NMOS DA CM-timed (0.4 V)"] = gdc

stats = {}
for k, v in schemes.items():
    nom = v[inom] if k != "FIA + replica timing" else np.nanmedian(g_rep[:, inom])
    vv = v / nom
    stats[k] = {"nominal_gain": float(nom), "min_rel": float(vv.min()), "max_rel": float(vv.max()),
                "spread_pct": float(100 * (vv.max() - vv.min())),
                "sigma_pct": float(100 * vv.std())}
res["pvt"] = {"n_corners": len(cl), "T_fixed_ns": T_fix * 1e9, "Cres_ratio_mode_fF": C_ratio * 1e15,
              "T_long_ns": T_long * 1e9, "T_da_ns": T_da * 1e9, "G_DA_target": G_DA,
              "da_peak_gain_TT": da_peak_gain, "replica_failed_to_reach_target": rep_fail,
              "replica": {
                  "V_rep_mV": V_REP * 1e3, "n_mc": NMC, "sigma_vth_mV": SIG_VT * 1e3,
                  "sigma_beta_pct": SIG_B * 100}, "stats": stats,
              "worst_corners_fixedT": [names[int(np.argmin(schemes['FIA fixed T']))],
                                       names[int(np.argmax(schemes['FIA fixed T']))]]}
# replica without mismatch (shows the systematic floor)
fig, ax = plt.subplots(figsize=(9.2, 4.4))
keys = list(schemes)
for i, k in enumerate(keys):
    v = schemes[k] / stats[k]["nominal_gain"]
    jit = (np.random.default_rng(i).random(v.size) - 0.5) * 0.5
    ax.scatter(np.full(v.size, i) + jit, v, s=9 if v.size < 100 else 3, color=C[i], alpha=0.7)
    ax.plot([i - 0.32, i + 0.32], [v.min()] * 2, color=INK2, lw=1)
    ax.plot([i - 0.32, i + 0.32], [v.max()] * 2, color=INK2, lw=1)
    hs = stats[k]['spread_pct'] / 2
    ax.text(i, v.max() + 0.04, f"±{hs:.1f}%" if hs < 2 else f"±{hs:.0f}%", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(keys)), [k.replace(" (", "\n(").replace(" + ", "\n+ ") for k in keys], fontsize=8)
ax.axhline(1, color=INK2, lw=1, ls="--")
ax.set(ylabel="gain / nominal gain", title=f"Gain over {len(cl)} global PVT corners "
       f"(5 process x 3 T x 3 VDD); replica: {NMC} mismatch samples each")
fig.tight_layout()
fig.savefig("fig3_pvt_spread.png")
plt.close(fig)

# 4) noise ---------------------------------------------------------------------
Tn = np.array([0.5e-9, 1e-9, 2e-9, 4e-9])
NTR = 600
gn = []
vn = []
for T in Tn:
    rn = simulate_fia(TK, FIAParams(t_int=T), np.zeros(NTR), noise=True, seed=int(T * 1e12), n_save=20)
    _, _, gg, _ = fia_gain(TK, FIAParams(t_int=T))
    gn.append(float(gg))
    vn.append(float(rn["vod_final"].std()))
gn, vn = np.array(gn), np.array(vn)
vin_sim = vn / gn
vin2_th = integrator_noise_from_gain(gn, FP.CL, TK.Temp, TK.gamma)
ktc_reset_in = np.sqrt(2 * KB * TK.Temp / FP.CL) / gn
tot = np.sqrt(vin_sim ** 2 + ktc_reset_in ** 2)
fig, ax = plt.subplots(figsize=(6.6, 4))
ax.loglog(Tn * 1e9, vin_sim * 1e6, "o-", color=C[0], ms=5, label="integration noise (sim, 600 trials)")
ax.loglog(Tn * 1e9, np.sqrt(vin2_th) * 1e6, "--", color=C[0], lw=1.2, label="theory 4kTγ/(G·CL) with sim gain G")
ax.loglog(Tn * 1e9, ktc_reset_in * 1e6, "s-", color=C[1], ms=5, label="output reset kT/C ÷ gain")
ax.loglog(Tn * 1e9, tot * 1e6, "^-", color=C[2], ms=5, label="total input-referred")
q12 = 1.0 / 2 ** 12 / np.sqrt(12)
ax.axhline(q12 * 1e6, color=INK2, lw=1, ls=":")
ax.text(Tn[-1] * 1e9, q12 * 1e6 * 1.1, "12-bit q-noise (1 Vpp diff)", ha="right", fontsize=9, color=INK2)
ax.set(xlabel="integration time [ns]", ylabel="input-referred rms [µV]",
       title="FIA input-referred noise (Cres 500 fF, CL 100 fF)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig4_noise.png")
plt.close(fig)
res["noise"] = {"T_ns": (Tn * 1e9).tolist(), "gain": gn.round(3).tolist(),
                "vin_integration_uV": (vin_sim * 1e6).round(2).tolist(),
                "vin_theory_4kTg_over_G_CL_uV": (np.sqrt(vin2_th) * 1e6).round(2).tolist(),
                "vin_reset_ktc_uV": (ktc_reset_in * 1e6).round(2).tolist(),
                "vin_total_uV": (tot * 1e6).round(2).tolist(), "q12_uV": q12 * 1e6}

# 5) application: residue amp (pipelined SAR) and NS-SAR integrator ---------------
eps = np.concatenate([-np.logspace(np.log10(0.6), -4, 15), [0], np.logspace(-4, np.log10(0.6), 15)])
sndr = np.array([pipelined_sar_sndr(G_TARGET * (1 + e)) for e in eps])
th = gain_error_sndr_theory(np.abs(eps))
# static FIA nonlinearity at nominal (fixed-T): table vid -> vod
FS_V = 0.5                                     # ADC full scale +-0.5 V differential (estimate)
vids = np.linspace(-0.09, 0.09, 61)
rt = simulate_fia(TK, FIAParams(t_int=T_fix), vids)
vod_tab = -rt["vod_final"]


def amp_fn(res_norm, scale=1.0):
    return np.interp(res_norm * FS_V, vids, vod_tab) / FS_V * scale


sndr_nl = pipelined_sar_sndr(G_TARGET, amp_fn=amp_fn)
a = np.linspace(0.6, 1.2, 25)
sq = np.array([np.mean([ns_sar_sqnr(x, amp=am) for am in (0.3, 0.5, 0.7)]) for x in a])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax[0].semilogx(np.abs(eps[eps > 0]) * 100, sndr[eps > 0], "o", color=C[0], ms=4, label="sim, gain high")
ax[0].semilogx(np.abs(eps[eps < 0]) * 100, sndr[eps < 0], "s", color=C[1], ms=4, label="sim, gain low")
ax[0].semilogx(np.abs(eps[eps > 0]) * 100, th[eps > 0], "-", color=INK2, lw=1.2, label="theory (sawtooth + q-noise)")
for i, k in enumerate(["FIA fixed T", "FIA reservoir-ratio (long T)", "FIA + replica timing",
                       "FIA + replica (ideal match)"]):
    w = stats[k]["spread_pct"] / 2
    ax[0].axvline(w, color=C[i + 2], lw=1.5, ls="--")
    ax[0].plot([0.42, 0.6], [25 + 4.5 * i] * 2, color=C[i + 2], lw=1.5, ls="--")
    ax[0].text(0.65, 24 + 4.5 * i, f"{k}: ±{w:.1f}%", fontsize=7.5, color=INK)
ax[0].set(xlabel="|interstage gain error| [%] (no calibration)", ylabel="SNDR [dB]",
          title="12-b pipelined SAR (4b + 9b, gain 8); dashed = PVT half-spread",
          ylim=(20, 80))
ax[0].legend(fontsize=7.5, loc="upper right")
ax[1].plot((a - 1) * 100, sq, "o-", color=C[0], ms=4)
ax[1].set(xlabel="integrator gain error a − 1 [%]", ylabel="in-band SQNR [dB]",
          title="1st-order EF NS-SAR, 8-b, OSR 8 (mean of 3 input levels)")
fig.tight_layout()
fig.savefig("fig5_adc_use.png")
plt.close(fig)
res["adc_use"] = {"pipelined_sar_sndr_ideal_dB": float(sndr[eps == 0][0]),
                  "pipelined_sar_sndr_vs_eps": {f"{e:+.4g}": round(float(s), 2) for e, s in zip(eps, sndr)},
                  "pipelined_sar_sndr_with_fia_nonlinearity_dB": float(sndr_nl),
                  "fia_gain_at_small_vs_90mV_input": [float(vod_tab[31] / vids[31]) if vids[31] != 0 else None,
                                                      float(vod_tab[-1] / vids[-1])],
                  "ns_sar_sqnr_dB": {f"{x:.3f}": round(float(s), 2) for x, s in zip(a, sq)}}
res["runtime_s"] = round(time.time() - t0, 1)
with open("results.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print(json.dumps(res["pvt"], indent=1))
print(json.dumps(res["noise"], indent=1))
print({k: res["adc_use"][k] for k in ("pipelined_sar_sndr_ideal_dB", "pipelined_sar_sndr_with_fia_nonlinearity_dB",
                                      "fia_gain_at_small_vs_90mV_input")})
print("runtime", res["runtime_s"])
