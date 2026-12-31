"""Behavioral models of dynamic (charge-domain integrating) amplifiers:

  * FIA  - floating inverter amplifier: two CMOS inverters (one per side)
           powered only by a floating reservoir capacitor Cres that was
           charged to VDD during reset.
  * DA   - conventional NMOS dynamic amplifier: differential NMOS pair, outputs
           precharged to VDD, sources switched to ground.

Devices use a simplified EKV model (one equation from weak to strong
inversion, forward minus reverse current, channel-length modulation), with
threshold, mobility, temperature and supply as parameters so PVT corners can
be swept. All default values are typical estimates for a ~28 nm process, not
measured data and not taken from a specific paper.

Also included: input-referred noise formulas, a two-stage pipelined-SAR ADC
and a first-order error-feedback NS-SAR, used to turn a residue-amplifier or
integrator gain error into SNDR.
"""
from dataclasses import dataclass, replace, fields
import numpy as np

KB = 1.380649e-23
QE = 1.602176634e-19


def ut(T):
    return KB * T / QE


# ---------------------------------------------------------------- devices
def ekv_id(vgs, vds, beta, vth, n, Ut, lam):
    """Drain current (source-referenced, NMOS polarity). Works for vds<0."""
    ispec = 2 * n * beta * Ut ** 2
    xf = (vgs - vth) / (2 * n * Ut)
    xr = (vgs - vth - n * vds) / (2 * n * Ut)
    qf = np.logaddexp(0.0, xf)
    qr = np.logaddexp(0.0, xr)
    return ispec * (qf * qf - qr * qr) * (1 + lam * np.abs(vds))


def ekv_gm(vgs, vds, beta, vth, n, Ut, lam):
    ispec = 2 * n * beta * Ut ** 2
    xf = (vgs - vth) / (2 * n * Ut)
    xr = (vgs - vth - n * vds) / (2 * n * Ut)
    qf, qr = np.logaddexp(0.0, xf), np.logaddexp(0.0, xr)
    sf, sr = 1 / (1 + np.exp(-xf)), 1 / (1 + np.exp(-xr))
    return ispec * (2 * qf * sf - 2 * qr * sr) / (2 * n * Ut) * (1 + lam * np.abs(vds))


@dataclass
class Tech:
    """PVT-dependent device parameters (estimates)."""
    VDD: float = 0.9
    Temp: float = 300.15        # [K]
    vthn: float = 0.30          # NMOS Vth at 300 K [V] (LVT estimate)
    vthp: float = 0.30          # |PMOS Vth| at 300 K [V] (LVT estimate)
    betan: float = 4e-3         # mu*Cox*W/L NMOS [A/V^2] (estimate)
    betap: float = 4e-3         # PMOS sized to match (estimate)
    n: float = 1.3              # sub-threshold slope factor (estimate)
    lam: float = 0.15           # channel-length modulation [1/V] (estimate, L > Lmin)
    kvt: float = -0.8e-3        # dVth/dT [V/K] (estimate)
    mu_exp: float = -1.5        # mobility ~ T^mu_exp
    gamma: float = 1.0          # thermal-noise factor (estimate)

    def at_temp(self):
        dT = self.Temp - 300.15
        s = (self.Temp / 300.15) ** self.mu_exp
        return dict(vthn=self.vthn + self.kvt * dT, vthp=self.vthp + self.kvt * dT,
                    betan=self.betan * s, betap=self.betap * s, Ut=ut(self.Temp))


def corner_list(dvth=0.03, dbeta=0.08, temps_c=(-40, 27, 125), vdds=(0.81, 0.9, 0.99), vth0=0.30):
    """Global PVT corners as list of (name, overrides). Fast = lower Vth and
    higher mobility. dvth, dbeta are estimates."""
    proc = {"TT": (0, 0), "FF": (-1, -1), "SS": (1, 1), "FS": (-1, 1), "SF": (1, -1)}
    out = []
    for pn, (sn, sp) in proc.items():
        for tc in temps_c:
            for v in vdds:
                out.append((f"{pn}/{tc}C/{v:.2f}V",
                            dict(vthn=vth0 + sn * dvth, vthp=vth0 + sp * dvth,
                                 betan=4e-3 * (1 - sn * dbeta), betap=4e-3 * (1 - sp * dbeta),
                                 Temp=tc + 273.15, VDD=v)))
    return out


# ---------------------------------------------------------------- FIA
@dataclass
class FIAParams:
    Cres: float = 500e-15       # floating reservoir cap [F] (estimate)
    Cpar_frac: float = 0.03     # parasitic of each reservoir plate to ground / Cres
    CL: float = 100e-15         # load cap per side [F] (estimate)
    t_int: float = 2e-9         # integration time [s]
    dt: float = 1e-12


def _batch(*arrs):
    b = np.broadcast_arrays(*[np.asarray(a, float) for a in arrs])
    return [x.ravel().copy() for x in b], b[0].shape


def simulate_fia(tech: Tech, fp: FIAParams, vid, vcm_off=0.0, mism=None,
                 noise=False, seed=0, n_save=200, fixed_rails=False, **over):
    """Transient of one integration phase.

    vid      : differential input [V] (array OK)
    vcm_off  : input common-mode offset from VDD/2 [V]
    mism     : optional dict of arrays (dvthn_p, dvthn_n, dvthp_p, dvthp_n,
               dbn_p, dbn_n, dbp_p, dbp_n) - local mismatch per device
    fixed_rails : True -> reservoir replaced by ideal VDD/ground (no FIA
               self-limiting; a plain inverter-based dynamic integrator)
    **over   : array overrides of Tech or FIAParams fields (broadcast)
    Returns dict: t, vod (n_save x batch), vocm, VT, VB, gain_t (= -vod/vid).
    """
    tf = {f.name for f in fields(Tech)}
    keys = sorted(over)
    mkeys = sorted(mism) if mism else []
    arrs, shape = _batch(vid, vcm_off, *[over[k] for k in keys], *[mism[k] for k in mkeys])
    vid_, vcmo = arrs[0], arrs[1]
    o = dict(zip(keys, arrs[2:2 + len(keys)]))
    mism = dict(zip(mkeys, arrs[2 + len(keys):])) if mism else None
    tk = replace(tech, **{k: v for k, v in o.items() if k in tf})
    fpp = replace(fp, **{k: v for k, v in o.items() if k not in tf})
    N = vid_.size
    bc = lambda x: np.broadcast_to(np.asarray(x, float), (N,)).copy()
    d = tk.at_temp()
    vdd = bc(tk.VDD)
    vthn, vthp, bn, bp, Ut = (bc(d[k]) for k in ("vthn", "vthp", "betan", "betap", "Ut"))
    mm = {k: 0.0 for k in ("dvthn_p", "dvthn_n", "dvthp_p", "dvthp_n",
                           "dbn_p", "dbn_n", "dbp_p", "dbp_n")}
    if mism:
        mm.update(mism)
    n, lam = tk.n, tk.lam
    Cres, CL = bc(fpp.Cres), bc(fpp.CL)
    Cpar = Cres * fpp.Cpar_frac
    dt = fpp.dt
    nsteps = int(round(np.max(fpp.t_int) / dt))
    tint = bc(fpp.t_int)
    vg_p = vdd / 2 + vcmo + vid_ / 2
    vg_n = vdd / 2 + vcmo - vid_ / 2
    VT, VB = vdd.copy(), np.zeros(N)
    vop, von = vdd / 2, vdd / 2
    vop, von = vop.copy(), von.copy()
    rng = np.random.default_rng(seed)
    kT4 = 4 * KB * bc(tk.Temp) * tk.gamma
    save_every = max(1, nsteps // n_save)
    rec = {k: [] for k in ("t", "vod", "vocm", "VT", "VB")}
    a = Cres + Cpar
    det = a * a - Cres * Cres
    for k in range(nsteps):
        active = (k * dt) < tint
        # side p (gate vg_p, out vop), side n (gate vg_n, out von)
        Inp = ekv_id(vg_p - VB, vop - VB, bn * (1 + mm["dbn_p"]), vthn + mm["dvthn_p"], n, Ut, lam)
        Inn = ekv_id(vg_n - VB, von - VB, bn * (1 + mm["dbn_n"]), vthn + mm["dvthn_n"], n, Ut, lam)
        Ipp = ekv_id(VT - vg_p, VT - vop, bp * (1 + mm["dbp_p"]), vthp + mm["dvthp_p"], n, Ut, lam)
        Ipn = ekv_id(VT - vg_n, VT - von, bp * (1 + mm["dbp_n"]), vthp + mm["dvthp_n"], n, Ut, lam)
        if noise:
            gms = [ekv_gm(vg_p - VB, vop - VB, bn, vthn, n, Ut, lam),
                   ekv_gm(vg_n - VB, von - VB, bn, vthn, n, Ut, lam),
                   ekv_gm(VT - vg_p, VT - vop, bp, vthp, n, Ut, lam),
                   ekv_gm(VT - vg_n, VT - von, bp, vthp, n, Ut, lam)]
            nz = [np.sqrt(kT4 * np.maximum(g, 0) / (2 * dt)) * rng.standard_normal(N) for g in gms]
            Inp, Inn, Ipp, Ipn = Inp + nz[0], Inn + nz[1], Ipp + nz[2], Ipn + nz[3]
        act = active.astype(float)
        vop += dt * act * (Ipp - Inp) / CL
        von += dt * act * (Ipn - Inn) / CL
        if not fixed_rails:
            IP, IN = Ipp + Ipn, Inp + Inn
            dVT = (a * (-IP) + Cres * IN) / det
            dVB = (Cres * (-IP) + a * IN) / det
            VT += dt * act * dVT
            VB += dt * act * dVB
        if k % save_every == 0 or k == nsteps - 1:
            rec["t"].append((k + 1) * dt)
            rec["vod"].append(vop - von)
            rec["vocm"].append((vop + von) / 2 - vdd / 2)
            rec["VT"].append(VT.copy())
            rec["VB"].append(VB.copy())
    out = {k: np.array(v) for k, v in rec.items()}
    for k in ("vod", "vocm", "VT", "VB"):
        out[k] = out[k].reshape((len(out["t"]),) + shape)
    out["vod_final"] = (vop - von).reshape(shape)
    out["vocm_final"] = ((vop + von) / 2 - vdd / 2).reshape(shape)
    out["shape"] = shape
    return out


def fia_gain(tech, fp, vid=4e-3, mism=None, **kw):
    """Small-signal gain from a +/-vid pair (cancels offset). Array overrides
    in **kw (and mism arrays) broadcast over a new leading +/- axis.
    Returns (t, gain trajectory [t, ...], final gain [...], raw result)."""
    scal = {k: v for k, v in kw.items() if k in ("noise", "seed", "n_save", "fixed_rails")}
    arr = {k: np.asarray(v, float)[None, ...] for k, v in kw.items() if k not in scal}
    mm = None if mism is None else {k: np.asarray(v, float)[None, ...] for k, v in mism.items()}
    nd = max([a.ndim - 1 for a in arr.values()] +
             [a.ndim - 1 for a in (mm or {}).values()] + [0])
    vids = np.array([vid, -vid]).reshape((2,) + (1,) * nd)
    r = simulate_fia(tech, fp, vids, mism=mm, **arr, **scal)
    g_t = -(r["vod"][:, 0] - r["vod"][:, 1]) / (2 * vid)
    return r["t"], g_t, g_t[-1], r


def bias_gm_total(tech: Tech):
    """Sum gm of NMOS+PMOS of one inverter at reset bias (vin = vout = VDD/2,
    full reservoir)."""
    d = tech.at_temp()
    v = tech.VDD / 2
    gmn = ekv_gm(v, v, d["betan"], d["vthn"], tech.n, d["Ut"], tech.lam)
    gmp = ekv_gm(v, v, d["betap"], d["vthp"], tech.n, d["Ut"], tech.lam)
    idn = ekv_id(v, v, d["betan"], d["vthn"], tech.n, d["Ut"], tech.lam)
    return gmn + gmp, idn


def integrator_noise_theory(gm_tot, t_int, CL, Temp=300.15, gamma=1.0):
    """Differential output noise variance of an integrating amplifier with
    constant gm per side (NMOS+PMOS current noise 4kT*gamma*gm_tot):
        v^2_od = 2 * [4kT*gamma*gm_tot/2 * T] / CL^2 = 4kT*gamma*gm_tot*T/CL^2
    Input-referred (gain gm_tot*T/CL):  v^2_in = 4kT*gamma/(gm_tot*T)."""
    vod2 = 4 * KB * Temp * gamma * gm_tot * t_int / CL ** 2
    vin2 = 4 * KB * Temp * gamma / (gm_tot * t_int)
    return vod2, vin2


def integrator_noise_from_gain(G, CL, Temp=300.15, gamma=1.0):
    """Charge-domain form, valid for time-varying gm (no output leak):
    signal gain G = integral(gm dt)/CL and noise ~ integral(gm dt), so the
    input-referred variance is  v^2_in = 4kT*gamma / (G * CL).
    => for a given gain, only the load cap sets the integration noise."""
    return 4 * KB * Temp * gamma / (G * CL)


# ---------------------------------------------------------------- conventional DA
@dataclass
class DAParams:
    CL: float = 100e-15
    t_int: float = 1e-9
    dvcm_stop: float = 0.0      # >0: self-timed, stop when output CM drops this much
    dt: float = 1e-12
    vcm_in: float = 0.45        # input CM of the NMOS pair [V] (estimate)


def simulate_da(tech: Tech, dp: DAParams, vid, mism=None, n_save=200, **over):
    tf = {f.name for f in fields(Tech)}
    keys = sorted(over)
    mkeys = sorted(mism) if mism else []
    arrs, shape = _batch(vid, *[over[k] for k in keys], *[mism[k] for k in mkeys])
    vid_ = arrs[0]
    o = dict(zip(keys, arrs[1:1 + len(keys)]))
    mism = dict(zip(mkeys, arrs[1 + len(keys):])) if mism else None
    tk = replace(tech, **{k: v for k, v in o.items() if k in tf})
    dpp = replace(dp, **{k: v for k, v in o.items() if k not in tf})
    N = vid_.size
    bc = lambda x: np.broadcast_to(np.asarray(x, float), (N,)).copy()
    d = tk.at_temp()
    vdd = bc(tk.VDD)
    vthn, bn, Ut = bc(d["vthn"]), bc(d["betan"]), bc(d["Ut"])
    mm = {"dvth_p": 0.0, "dvth_n": 0.0, "db_p": 0.0, "db_n": 0.0}
    if mism:
        mm.update(mism)
    vgp = dpp.vcm_in + vid_ / 2
    vgn = dpp.vcm_in - vid_ / 2
    vop, von = vdd.copy(), vdd.copy()
    running = np.ones(N, bool)
    tint = bc(dpp.t_int)
    dvs = bc(dpp.dvcm_stop)
    nsteps = int(round(np.max(tint) / dpp.dt))
    t_stop = np.full(N, np.nan)
    for k in range(nsteps):
        Ip = ekv_id(vgp, vop, bn * (1 + mm["db_p"]), vthn + mm["dvth_p"], tk.n, Ut, tk.lam)
        In = ekv_id(vgn, von, bn * (1 + mm["db_n"]), vthn + mm["dvth_n"], tk.n, Ut, tk.lam)
        vop -= dpp.dt * running * Ip / dpp.CL
        von -= dpp.dt * running * In / dpp.CL
        cm_drop = vdd - (vop + von) / 2
        stop = running & (((dvs > 0) & (cm_drop >= dvs)) | ((k + 1) * dpp.dt >= tint))
        t_stop[stop] = (k + 1) * dpp.dt
        running &= ~stop
        if not running.any():
            break
    return dict(vod=(vop - von).reshape(shape), t_stop=t_stop.reshape(shape))


def da_gain(tech, dp, vid=4e-3, **over):
    over = {k: np.asarray(v)[None, ...] for k, v in over.items()}
    nd = max([np.ndim(v) - 1 for v in over.values()] + [0])
    r = simulate_da(tech, dp, np.array([vid, -vid]).reshape((2,) + (1,) * nd), **over)
    return -(r["vod"][0] - r["vod"][1]) / (2 * vid), r["t_stop"][0]


# ---------------------------------------------------------------- ADC use
def sine_sndr(x, k_sig):
    """SNDR [dB] of a coherently sampled record with the tone in FFT bin k_sig."""
    X = np.fft.rfft(x - x.mean())
    P = np.abs(X) ** 2
    ps = P[k_sig]
    pn = P[1:].sum() - ps
    return 10 * np.log10(ps / pn)


def pipelined_sar(vin, g_act, b1=4, b2=9, g_nom=8.0, fs=1.0, nl=None, amp_fn=None):
    """Two-stage pipelined SAR: b1-bit coarse stage, residue amplified by
    g_act (ideal digital reconstruction assumes g_nom), b2-bit fine stage.
    Input range [-fs, fs]. Residue range of stage 1 is +-LSB1/2 (ideal); with
    g_nom = 2^(b1-1) it fills half the fine range (1 bit of redundancy).
    nl: optional function applied to the amplified residue (amp nonlinearity),
    in the fine-stage input units [V]. amp_fn: optional full residue-amplifier
    transfer res -> amplified residue (overrides g_act and nl)."""
    lsb1 = 2 * fs / 2 ** b1
    d1 = np.clip(np.floor(vin / lsb1) + 0.5, -2 ** (b1 - 1) + 0.5, 2 ** (b1 - 1) - 0.5)
    res = vin - d1 * lsb1
    amp = res * g_act if amp_fn is None else amp_fn(res)
    if nl is not None:
        amp = nl(amp)
    lsb2 = 2 * fs / 2 ** b2
    d2 = np.clip(np.round(amp / lsb2), -2 ** (b2 - 1), 2 ** (b2 - 1) - 1)
    return d1 * lsb1 + d2 * lsb2 / g_nom


def pipelined_sar_sndr(g_act, g_nom=8.0, b1=4, b2=9, n=8192, k=1021, amp=0.98, nl=None,
                       amp_fn=None):
    t = np.arange(n)
    vin = amp * np.sin(2 * np.pi * k * t / n)
    return sine_sndr(pipelined_sar(vin, g_act, b1, b2, g_nom, nl=nl, amp_fn=amp_fn), k)


def gain_error_sndr_theory(eps, b1=4, n_bits=12, amp=0.98):
    """Uncalibrated interstage-gain error eps adds a sawtooth error of
    std eps*LSB1/sqrt(12) on top of the ideal n_bits quantization noise."""
    lsb1 = 2.0 / 2 ** b1
    lsb = 2.0 / 2 ** n_bits
    ps = amp ** 2 / 2
    return 10 * np.log10(ps / ((eps * lsb1) ** 2 / 12 + lsb ** 2 / 12))


def ns_sar_ef(u, a=1.0, bits=8, fs=1.0):
    """First-order error-feedback NS-SAR: the quantizer sees v = u[n] + a*r[n-1]
    with r = v - d the conversion residue, so d = u + e - a*e z^-1 and
    NTF = 1 - a z^-1 (ideal a = 1). `a` is the residue-transfer gain that the
    FIA integrator provides, so a FIA gain error maps to a - 1."""
    lsb = 2 * fs / 2 ** bits
    out = np.empty_like(u)
    r = 0.0
    for i, x in enumerate(u):
        v = x + a * r
        d = np.clip(np.round(v / lsb), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * lsb
        r = v - d
        out[i] = d
    return out


def inband_sqnr(y, k_sig, osr):
    n = y.size
    X = np.fft.rfft((y - y.mean()) * np.hanning(n))
    P = np.abs(X) ** 2
    nb = n // (2 * osr)
    sig = P[k_sig - 2:k_sig + 3].sum()
    noise = P[1:nb + 1].sum() - sig
    return 10 * np.log10(sig / noise)


def ns_sar_sqnr(a, bits=8, osr=8, n=2 ** 14, amp=0.5):
    k = 37
    t = np.arange(n)
    u = amp * np.sin(2 * np.pi * k * t / n)
    return inband_sqnr(ns_sar_ef(u, a, bits), k, osr)


def rc_ktc_sim(R, C, Temp=300.0, n_tau=40, dt_frac=0.02, n_trials=4000, seed=1):
    rng = np.random.default_rng(seed)
    dt = R * C * dt_frac
    v = np.zeros(n_trials)
    sig = np.sqrt(4 * KB * Temp / R / (2 * dt))
    for _ in range(int(n_tau / dt_frac)):
        v += dt * (sig * rng.standard_normal(n_trials) - v / R) / C
    return v.var()


def fia_weak_inversion_gain(Cres, CL, t, tau):
    """Closed-form FIA gain when both devices stay in weak inversion and the
    reservoir drop is what throttles the current:  the reservoir voltage falls
    as 2nUt*ln(1+t/tau), so the integrated charge, and with gm/I = 1/(nUt)
    the gain, is  G = 2*(Cres/CL)*ln(1 + t/tau)   (tau = start-up constant
    nUt*Cres/I0). The log is why the FIA gain is less sensitive to the
    device current (Vth, mobility) than a fixed-time integrator (G ~ I0)."""
    return 2 * Cres / CL * np.log1p(t / tau)
