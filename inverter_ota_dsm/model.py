"""Behavioral model of inverter-based OTAs in switched-capacitor integrators
and discrete-time delta-sigma modulators (DSM).

Chain of models:
  1. CMOS inverter DC transfer from a simplified EKV device model with
     channel-length modulation and DIBL (threshold falls with Vds). Gives the
     trip point VM, small-signal gain A0, output swing, bias current and gm,
     all as functions of VDD and of per-device threshold shifts.
  2. A smooth amplifier model fitted to that transfer:
        vo - VM = Vh * tanh(-A (vx - VM) / Vh)
     A = A0 (single inverter) or A0^2 (two cascaded inverters, 'two_stage').
     Vh is set where the real transfer's gain has dropped to A0/2.
  3. SC integrator solved by charge conservation at the virtual-ground node
     each clock cycle (exact for the static amplifier), with optional
     correlated-double-sampling style auto-zero, incomplete linear settling
     (tau = C_Leff / (beta*gm)), sampled thermal noise.
  4. Pseudo-differential first/second-order DSM (two single-ended integrator
     halves), 1-bit quantizer, optional switched-capacitor CMFB, supply
     ripple and half-circuit mismatch.

Default values are typical estimates for a ~28 nm process; they are not
measured and not taken from a specific paper.
"""
from dataclasses import dataclass, replace
import numpy as np

KB = 1.380649e-23
QE = 1.602176634e-19


# ----------------------------------------------------------------- devices
def ekv_id(vgs, vds, beta, vth, n, Ut, lam, eta):
    """NMOS-polarity drain current with DIBL (vth_eff = vth - eta*vds)."""
    vt = vth - eta * vds
    ispec = 2 * n * beta * Ut ** 2
    qf = np.logaddexp(0.0, (vgs - vt) / (2 * n * Ut))
    qr = np.logaddexp(0.0, (vgs - vt - n * vds) / (2 * n * Ut))
    return ispec * (qf * qf - qr * qr) * (1 + lam * vds)


@dataclass
class InvTech:
    VDD: float = 0.9
    Temp: float = 300.0
    vthn: float = 0.30        # LVT estimate [V]
    vthp: float = 0.30        # |Vthp| [V]
    betan: float = 2e-3       # mu*Cox*W/L [A/V^2] (estimate)
    betap: float = 2e-3       # PMOS widened to match (estimate)
    n: float = 1.3
    lam: float = 0.2          # [1/V], L ~ 3-4x Lmin (estimate)
    eta: float = 0.02         # DIBL coefficient (estimate)
    gamma: float = 1.0

    @property
    def Ut(self):
        return KB * self.Temp / QE


def inverter_vtc(vin, tk: InvTech, dvthn=0.0, dvthp=0.0, iters=60):
    """Inverter output voltage for input array vin (bisection on KCL)."""
    vin = np.asarray(vin, float)
    lo = np.zeros_like(vin)
    hi = np.full_like(vin, tk.VDD)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        In = ekv_id(vin, mid, tk.betan, tk.vthn + dvthn, tk.n, tk.Ut, tk.lam, tk.eta)
        Ip = ekv_id(tk.VDD - vin, tk.VDD - mid, tk.betap, tk.vthp + dvthp, tk.n, tk.Ut,
                    tk.lam, tk.eta)
        up = Ip > In                     # PMOS stronger -> output higher
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def inverter_params(tk: InvTech, dvthn=0.0, dvthp=0.0, npts=1601):
    """Extract VM, A0, Vh (swing), Iq, gm at the trip point."""
    vin = np.linspace(0, tk.VDD, npts)
    vout = inverter_vtc(vin, tk, dvthn, dvthp)
    k = np.argmin(np.abs(vout - vin))
    # refine trip point by bisection on vout(vin) - vin
    a, b = vin[max(k - 2, 0)], vin[min(k + 2, npts - 1)]
    for _ in range(50):
        m = 0.5 * (a + b)
        if inverter_vtc(np.array([m]), tk, dvthn, dvthp)[0] > m:
            a = m
        else:
            b = m
    VM = 0.5 * (a + b)
    h = 1e-4
    vo2 = inverter_vtc(np.array([VM - h, VM + h]), tk, dvthn, dvthp)
    A0 = -(vo2[1] - vo2[0]) / (2 * h)
    gain = -np.gradient(vout, vin)
    # output deviations where gain falls to A0/2 on each side
    above = vout > VM
    sel_hi = np.where(above & (gain < A0 / 2))[0]
    sel_lo = np.where(~above & (gain < A0 / 2))[0]
    dev_hi = vout[sel_hi].min() - VM if sel_hi.size else tk.VDD - VM
    dev_lo = VM - vout[sel_lo].max() if sel_lo.size else VM
    Vh = np.sqrt(2) * min(dev_hi, dev_lo)
    Iq = ekv_id(VM, VM, tk.betan, tk.vthn + dvthn, tk.n, tk.Ut, tk.lam, tk.eta)
    d = 1e-4
    gmn = (ekv_id(VM + d, VM, tk.betan, tk.vthn + dvthn, tk.n, tk.Ut, tk.lam, tk.eta) -
           ekv_id(VM - d, VM, tk.betan, tk.vthn + dvthn, tk.n, tk.Ut, tk.lam, tk.eta)) / (2 * d)
    vsg = tk.VDD - VM
    gmp = (ekv_id(vsg + d, tk.VDD - VM, tk.betap, tk.vthp + dvthp, tk.n, tk.Ut, tk.lam, tk.eta) -
           ekv_id(vsg - d, tk.VDD - VM, tk.betap, tk.vthp + dvthp, tk.n, tk.Ut, tk.lam, tk.eta)) / (2 * d)
    return dict(VM=VM, A0=A0, Vh=Vh, Iq=Iq, gm=gmn + gmp, gmn=gmn, gmp=gmp,
                dev_hi=dev_hi, dev_lo=dev_lo)


def param_table(tk: InvTech, vdds, dvthn=0.0, dvthp=0.0):
    """Inverter parameters on a VDD grid (for supply ripple / sweeps)."""
    rows = [inverter_params(replace(tk, VDD=float(v)), dvthn, dvthp) for v in vdds]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} | {"VDD": np.asarray(vdds, float)}


# ----------------------------------------------------------------- amp model
def amp_out(vx, VM, A, Vh):
    return VM + Vh * np.tanh(-A * (vx - VM) / Vh)


def amp_inv(vo, VM, A, Vh):
    """Virtual-ground voltage needed for output vo (inverse of amp_out)."""
    r = np.clip((vo - VM) / Vh, -0.999999, 0.999999)
    return VM - Vh / A * np.arctanh(r)


def amp_inv_deriv(vo, VM, A, Vh):
    r = np.clip((vo - VM) / Vh, -0.999999, 0.999999)
    return -1.0 / (A * (1 - r * r))


def sc_integrate(vo1, vx1, q, Cin, Ci, Cp, VM, A, Vh, az="none", newton=5):
    """One integration phase. q = injected charge (ideal: vo2 = vo1 + q/Ci),
    Cin = total input caps connected to the virtual ground in this phase.
    Charge conservation at the virtual-ground node:
        (Cin + Ci + Cp) vx2 - Ci vo2 = -q + (Ci + Cp) vx1 - Ci vo1 + Cin*vref1
    vref1 = 0 (no auto-zero: input caps reset to Vcm,ref), VM ('offset':
    caps reset to the inverter trip point) or vx1 ('cds': ideal correlated
    double sampling). vx2 = amp_inv(vo2). Returns (vo2, vx2), settled."""
    Ctot = Cin + Ci + Cp
    vref1 = {"none": 0.0, "offset": VM, "cds": vx1}[az]
    rhs = -q + (Ci + Cp) * vx1 - Ci * vo1 + Cin * vref1
    vo = vo1 + q / Ci
    vo = np.clip(vo, VM - 0.999 * Vh, VM + 0.999 * Vh)
    for _ in range(newton):
        f = Ctot * amp_inv(vo, VM, A, Vh) - Ci * vo - rhs
        fp = Ctot * amp_inv_deriv(vo, VM, A, Vh) - Ci
        vo = vo - f / fp
        vo = np.clip(vo, VM - 0.999999 * Vh, VM + 0.999999 * Vh)
    vx = (rhs + Ci * vo) / Ctot
    return vo, vx


def integrator_pole_linear(A, a, Cp_over_Ci=0.0):
    """Linear-amplifier SC integrator (no auto-zero), ideal ref = VM:
        vo[n+1] = p*vo[n] + g*u[n]  with  Ctot = Cs + Ci + Cp,
        p = (1 + (Ci+Cp)/(A*Ci)) / (1 + Ctot/(A*Ci)),  g = a / (1 + Ctot/(A*Ci)),
    a = Cs/Ci. (Derived from the same charge equation.)"""
    Ci = 1.0
    Cs = a
    Cp = Cp_over_Ci
    Ctot = Cs + Ci + Cp
    den = 1 + Ctot / (A * Ci)
    return (1 + (Ci + Cp) / (A * Ci)) / den, a / den


# ----------------------------------------------------------------- DSM
@dataclass
class DSMParams:
    order: int = 2
    osr: int = 128
    fs: float = 10e6           # sample rate [Hz] (estimate: audio/sensor DSM)
    Vref: float = 0.4          # differential DAC reference [V] (estimate)
    Cs1: float = 2e-12         # integrator-1 sampling cap per side (estimate)
    a1: float = 0.25           # Cs1/Ci1
    a2: float = 0.5            # Cs2/Ci2
    Cs2: float = 0.5e-12
    Cp_frac: float = 0.1       # virtual-ground parasitic / Ci (estimate)
    CL2: float = 0.5e-12       # load on integrator outputs (estimate)
    vcm_ref: float = 0.45      # SC reference common mode [V] (fixed, not VDD/2)
    ota: str = "two_stage"     # 'single', 'two_stage' or 'ideal'
    az: str = "offset"         # 'none', 'offset' (auto-zero of the trip-point
                               # offset only) or 'cds' (ideal correlated double
                               # sampling: also cancels the finite-gain error)
    cmfb: float = 0.5          # fraction of CM error removed per cycle (0 = none)
    settle: bool = True
    noise: bool = False
    ripple_amp: float = 0.0    # VDD ripple amplitude [V]
    ripple_bin: int = 0        # FFT bin of the ripple tone
    dvth_mis: float = 0.0      # Vthn shift of the n-half inverters (mismatch) [V]
    vcm_in: float = 0.0        # input common-mode offset vs vcm_ref [V]


_TABLE_CACHE = {}


def _cached_table(tk_items, lo, hi, dvthn):
    key = (tk_items, lo, hi, dvthn)
    if key not in _TABLE_CACHE:
        tk = InvTech(**dict(tk_items))
        _TABLE_CACHE[key] = param_table(tk, np.linspace(lo, hi, 9), dvthn=dvthn)
    return _TABLE_CACHE[key]


def _amp_set(tk, vdd, dp, dvthn):
    """Amplifier parameters (VM relative to vcm_ref, A, Vh, gm) for a VDD
    array (interpolated from a table)."""
    lo = round(float(min(np.min(vdd), tk.VDD)) - 0.02, 4)
    hi = round(float(max(np.max(vdd), tk.VDD)) + 0.02, 4)
    grid = np.linspace(lo, hi, 9)
    tb = _cached_table(tuple(vars(tk).items()), lo, hi, float(dvthn))
    VM = np.interp(vdd, grid, tb["VM"]) - dp.vcm_ref
    A0 = np.interp(vdd, grid, tb["A0"])
    Vh = np.interp(vdd, grid, tb["Vh"])
    gm = np.interp(vdd, grid, tb["gm"])
    if dp.ota == "two_stage":
        A = A0 ** 2
    elif dp.ota == "ideal":
        A, Vh, VM = np.full_like(A0, 1e9), np.full_like(Vh, 1e3), np.zeros_like(VM)
    elif dp.ota == "single":
        A = A0
    else:                                  # numeric gain override, e.g. "A=100"
        A = np.full_like(A0, float(dp.ota.split("=")[1]))
    return VM, A, Vh, gm


def run_dsm(u_diff, cases, seed=0):
    """Simulate a batch of pseudo-differential DSMs in one time loop.

    u_diff : (N,) or (B, N) differential input [V]
    cases  : list of (InvTech, DSMParams). Capacitors, coefficients, order,
             fs and vcm_ref are taken from the first case (shared); VDD,
             mismatch, OTA type, auto-zero, CMFB, settling, noise, ripple and
             input CM may differ per case.
    Returns dict with bitstreams v (B, N) and integrator traces."""
    B = len(cases)
    tk0, dp = cases[0]
    u = np.broadcast_to(np.atleast_2d(u_diff), (B, np.shape(u_diff)[-1]))
    N = u.shape[1]
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    VM = np.empty((N, B, 2)); A = np.empty((N, B, 2)); Vh = np.empty((N, B, 2)); gm = np.empty((N, B, 2))
    for b, (tk, d) in enumerate(cases):
        vdd = tk.VDD + (d.ripple_amp * np.sin(2 * np.pi * d.ripple_bin * t / N) if d.ripple_amp else 0.0) * np.ones(N)
        for side, dv in ((0, 0.0), (1, d.dvth_mis)):
            VM[:, b, side], A[:, b, side], Vh[:, b, side], gm[:, b, side] = _amp_set(tk, vdd, d, dv)
    col = lambda f: np.array([f(tk, d) for tk, d in cases], float)[:, None]
    az_off = col(lambda tk, d: d.az == "offset").astype(bool)
    az_cds = col(lambda tk, d: d.az == "cds").astype(bool)
    cmfb = col(lambda tk, d: d.cmfb)
    vcm_in = col(lambda tk, d: d.vcm_in)
    noise_on = col(lambda tk, d: d.noise)
    settle_on = col(lambda tk, d: d.settle and d.ota != "ideal")
    Ci1, Ci2 = dp.Cs1 / dp.a1, dp.Cs2 / dp.a2
    b2 = 2 * dp.a1                     # NTF = (1 - z^-1)^2 for the 2nd order loop
    Cd1, Cd2 = dp.Cs1, b2 * dp.Cs2     # DAC caps
    Cp1, Cp2 = dp.Cp_frac * Ci1, dp.Cp_frac * Ci2
    sgn = np.array([1.0, -1.0])
    T2 = 0.5 / dp.fs

    def settle_frac(Cin, Ci, Cp, CL, g):
        beta = Ci / (Cin + Ci + Cp)
        CLeff = CL + Ci * (Cin + Cp) / (Cin + Ci + Cp)
        return 1 - np.exp(-T2 * beta * g / CLeff)
    s1 = np.where(settle_on[None], settle_frac(dp.Cs1 + Cd1, Ci1, Cp1, dp.CL2, gm), 1.0)
    s2 = np.where(settle_on[None], settle_frac(dp.Cs2 + Cd2, Ci2, Cp2, dp.CL2, gm), 1.0)
    kT = KB * tk0.Temp
    var1 = 2 * kT * (dp.Cs1 + Cd1) / dp.Cs1 ** 2
    beta1 = Ci1 / (dp.Cs1 + Cd1 + Ci1 + Cp1)
    CLeff1 = dp.CL2 + Ci1 * (dp.Cs1 + Cd1 + Cp1) / (dp.Cs1 + Cd1 + Ci1 + Cp1)
    # OTA noise: input-referred sampled variance gamma*kT*beta/C_Leff, its
    # charge (Cs1+Cd1)*vn is stored on Ci1 -> referred to the input sample:
    var1 += tk0.gamma * kT * beta1 / CLeff1 * ((dp.Cs1 + Cd1) / dp.Cs1) ** 2
    sig1 = np.sqrt(var1) * noise_on
    # stack both integrators: columns [int1 p, int1 n, int2 p, int2 n]
    VM4 = np.concatenate([VM, VM], axis=2)
    A4 = np.concatenate([A, A], axis=2)
    Vh4 = np.concatenate([Vh, Vh], axis=2)
    S4 = np.concatenate([s1, s2], axis=2)
    if dp.order == 1:
        S4[:, :, 2:] = 0.0
    Cin4 = np.array([dp.Cs1 + Cd1] * 2 + [dp.Cs2 + Cd2] * 2)
    Ci4 = np.array([Ci1] * 2 + [Ci2] * 2)
    Cp4 = np.array([Cp1] * 2 + [Cp2] * 2)
    Cs4 = np.array([dp.Cs1] * 2 + [dp.Cs2] * 2)
    Cd4 = np.array([Cd1] * 2 + [Cd2] * 2)
    Ctot4 = Cin4 + Ci4 + Cp4
    azo4 = np.repeat(az_off, 4, axis=1)
    azc4 = np.repeat(az_cds, 4, axis=1)
    sg4 = np.array([1.0, -1.0, 1.0, -1.0])
    vo = VM4[0].copy()
    vx = VM4[0].copy()
    v = np.empty((B, N))
    y = np.empty((N, B, 4), dtype=np.float32)
    vcm_tgt = VM[0].mean(axis=1, keepdims=True)
    qi = 2 if dp.order == 2 else 0
    for k in range(N):
        d = np.where(vo[:, qi:qi + 1] - vo[:, qi + 1:qi + 2] >= 0, 1.0, -1.0)
        v[:, k] = d[:, 0]
        dac = sg4 * d * (dp.Vref / 2)
        xin = sgn * u[:, k:k + 1] / 2 + vcm_in + sig1 * rng.standard_normal((B, 2))
        x4 = np.concatenate([xin, vo[:, :2]], axis=1)       # int2 samples int1 output
        q = Cs4 * x4 - Cd4 * dac
        vm, aa, vh = VM4[k], A4[k], Vh4[k]
        rhs = (-q + (Ci4 + Cp4) * vx - Ci4 * vo + np.where(azc4, Cin4 * vx, 0.0)
               + np.where(azo4, Cin4 * vm, 0.0))
        vn = np.clip(vo + q / Ci4, vm - 0.999 * vh, vm + 0.999 * vh)
        for _ in range(4):
            r = np.clip((vn - vm) / vh, -0.999999, 0.999999)
            f = Ctot4 * (vm - vh / aa * np.arctanh(r)) - Ci4 * vn - rhs
            fp = -Ctot4 / (aa * (1 - r * r)) - Ci4
            vn = np.clip(vn - f / fp, vm - 0.999999 * vh, vm + 0.999999 * vh)
        vo = vo + (vn - vo) * S4[k]
        e1 = vo[:, :2].mean(axis=1, keepdims=True) - vcm_tgt
        e2 = vo[:, 2:].mean(axis=1, keepdims=True) - vcm_tgt
        vo = vo - cmfb * np.concatenate([e1, e1, e2, e2], axis=1)
        vx = vm - vh / aa * np.arctanh(np.clip((vo - vm) / vh, -0.999999, 0.999999))
        y[k] = vo
    y1, y2 = y[:, :, :2], y[:, :, 2:]
    return dict(v=v, y1=y1, y2=y2, VM=VM, A=A, Vh=Vh, gm=gm, s1=s1)


def coherent_sine(N, k, amp):
    return amp * np.sin(2 * np.pi * k * np.arange(N) / N)


def sndr_inband(v, k_sig, osr, nbins_sig=3, exclude=None):
    """In-band SNDR [dB] with a Blackman-Harris-like window (4-term)."""
    N = len(v)
    n = np.arange(N)
    w = (0.35875 - 0.48829 * np.cos(2 * np.pi * n / N) + 0.14128 * np.cos(4 * np.pi * n / N)
         - 0.01168 * np.cos(6 * np.pi * n / N))
    P = np.abs(np.fft.rfft((v - v.mean()) * w)) ** 2
    nb = N // (2 * osr)
    sig = P[k_sig - nbins_sig:k_sig + nbins_sig + 1].sum()
    mask = np.zeros_like(P, bool)
    mask[3:nb + 1] = True
    mask[k_sig - nbins_sig:k_sig + nbins_sig + 1] = False
    noise = P[mask].sum()
    return 10 * np.log10(sig / noise), P


def spur_dbc(P, k_sig, k_spur, nb=3):
    s = P[k_sig - nb:k_sig + nb + 1].sum()
    p = P[k_spur - nb:k_spur + nb + 1].sum()
    return 10 * np.log10(p / s)


def sqnr_theory(order, osr, bits=1, amp_dbfs=0.0):
    """Ideal L-th order modulator SQNR [dB] for a full-scale sine with an
    N-bit quantizer (textbook, white additive quantization noise)."""
    L = order
    return (6.02 * bits + 1.76 + 10 * np.log10(2 * L + 1) - 20 * L * np.log10(np.pi)
            + (20 * L + 10) * np.log10(osr) + amp_dbfs)


def ideal_mod_multibit(u, order=1, bits=4):
    """Ideal multi-bit modulator (NTF = (1-z^-1)^L), for textbook checks.
    Input u normalized to [-1, 1]."""
    lsb = 2.0 / (2 ** bits - 1)
    levels = 2 ** bits
    s = np.zeros(order)
    v = np.empty_like(u)
    for i, x in enumerate(u):
        # error-feedback form: v = x + e - (L-th order filtered past errors)
        acc = x
        if order == 1:
            acc = x + s[0]
        else:
            acc = x + 2 * s[0] - s[1]
        q = np.clip(np.round((acc + 1) / lsb), 0, levels - 1) * lsb - 1
        e = acc - q
        if order == 1:
            s[0] = e
        else:
            s[1], s[0] = s[0], e
        v[i] = q
    return v


# ----------------------------------------------------------------- noise efficiency
def noise_density_inverter(I_total, tk: InvTech):
    """Differential input-referred thermal noise PSD [V^2/Hz] of a
    pseudo-differential inverter pair with total current I_total (I/2 each).
    gm of one inverter = gmn + gmp at the same current."""
    gm = _gm_at_current(I_total / 2, tk) * 2   # NMOS + PMOS share the current
    return 2 * 4 * KB * tk.Temp * tk.gamma / gm


def noise_density_diffpair(I_total, tk: InvTech, gm_load_ratio=0.5):
    """Differential input-referred PSD of a 5-transistor OTA with tail I_total:
    input pair at I/2 each plus mirror-load noise (gm_load/gm_in)."""
    gm = _gm_at_current(I_total / 2, tk)
    return 2 * 4 * KB * tk.Temp * tk.gamma / gm * (1 + gm_load_ratio)


def _gm_at_current(I, tk: InvTech, vds=0.45):
    """gm of an NMOS (beta = tk.betan) biased at drain current I (bisection on
    vgs)."""
    I = np.atleast_1d(np.asarray(I, float))
    lo = np.zeros_like(I)
    hi = np.full_like(I, 1.5)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        f = ekv_id(m, vds, tk.betan, tk.vthn, tk.n, tk.Ut, tk.lam, tk.eta) > I
        hi = np.where(f, m, hi)
        lo = np.where(f, lo, m)
    vgs = 0.5 * (lo + hi)
    d = 1e-4
    return (ekv_id(vgs + d, vds, tk.betan, tk.vthn, tk.n, tk.Ut, tk.lam, tk.eta) -
            ekv_id(vgs - d, vds, tk.betan, tk.vthn, tk.n, tk.Ut, tk.lam, tk.eta)) / (2 * d)


def thermal_snr_db(dp: DSMParams, amp, Temp=300.0, gamma=1.0):
    """Predicted SNR [dB] from sampled thermal noise of integrator 1 (kT/C of
    Cs1 and the DAC cap over both phases, plus the OTA noise stored on Ci1),
    differential, white, in-band fraction 1/OSR. Same expressions as run_dsm."""
    kT = KB * Temp
    Ci1 = dp.Cs1 / dp.a1
    Cd1 = dp.Cs1
    Cp1 = dp.Cp_frac * Ci1
    var = 2 * kT * (dp.Cs1 + Cd1) / dp.Cs1 ** 2
    Ct = dp.Cs1 + Cd1 + Ci1 + Cp1
    beta1 = Ci1 / Ct
    CLeff1 = dp.CL2 + Ci1 * (dp.Cs1 + Cd1 + Cp1) / Ct
    var += gamma * kT * beta1 / CLeff1 * ((dp.Cs1 + Cd1) / dp.Cs1) ** 2
    inband = 2 * var / dp.osr
    return 10 * np.log10(amp ** 2 / 2 / inband)
