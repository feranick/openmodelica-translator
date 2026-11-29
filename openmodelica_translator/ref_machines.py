"""ref_machines.py — DC, three-phase, and AC machine/drive stampers for the reference solver.

Extracted from ref_stamp.py; re-exported by ref_stamp.py and ref.py for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C
from .ref_signals import SQ2, Const, _heat_out, _init


def _stamp_dc_machine(c):
    """MSL DC_PermanentMagnet (useSupport = false): pin_ap - strayLoad (v = 0) - ra - X; X - la - airgap - Y and the
    core conductance X - Y; Y - brush - pin_an. Airgap: vai = k w, tauElectrical = k i_la with k = ViNominal /
    wNominal (psi_e = 1). Rotor: Jr dw/dt = tauElectrical + flange.tau - friction torque - stray-load torque."""
    from .network import dcpm_vi_nominal
    p = c.p
    k = dcpm_vi_nominal(p) / p["wNominal"]
    a20 = p["alpha20a"]
    alpha = a20 / (1 + a20 * (p["TaRef"] - 293.15))
    thermal = bool(c.d.get("enabled"))
    ap, an, fl = "pin_ap", "pin_an", "flange"
    va, ia, X, L, Y = c.var("va"), c.var("ia"), c.var("nX"), c.var("nL"), c.var("nY")
    ila, icore, w, phi, tauE = c.var("la.i"), c.var("core.i"), c.var("wMechanical"), c.var("phiMechanical"), c.var("tauElectrical")
    Ta, Ract = c.var("Ta"), c.var("Ra_actual")
    c.eq({c.flow(ap): 1, ia: -1})
    c.eq({c.flow(ap): 1, c.flow(an): 1})
    c.eq({va: 1, c.pot(ap): -1, c.pot(an): 1})
    if thermal:
        c.eq({Ta: 1, c.pot("heatPortArmature"): -1})
    else:
        c.eq({Ta: 1}, None, [(-p["TaOperational"], Const(1.0))])
    c.eq({Ract: 1, Ta: -p["Ra"] * alpha}, None, [(-p["Ra"] * (1 - alpha * p["TaRef"]), Const(1.0))])
    R = p["Ra"] * (1 + alpha * ((p["TaOperational"] if not thermal else p["TaRef"]) - p["TaRef"]))
    if thermal and alpha != 0:
        c.approx("armature resistance follows the heat port's temperature (two-way coupling)")
    c.eq({c.pot(ap): 1, X: -1, ia: -R})
    c.eq({X: 1, L: -1}, {ila: -p["La"]})
    c.eq({L: 1, Y: -1, w: -k})
    VRef = p.get("VRef_core") or dcpm_vi_nominal(p)
    Gc = p["PRef_core"] / VRef ** 2 if p["PRef_core"] > 0 else 0.0
    c.eq({icore: 1, X: -Gc, Y: Gc})
    c.eq({ia: 1, ila: -1, icore: -1})
    Vb = p["V_brush"]
    IL = p.get("ILinear_brush") or 0.01 * p["IaNominal"]
    one = c.var("one")
    c.eq({one: 1}, None, [(-1.0, Const(1.0))])
    vbr = {}
    if Vb > 0:
        md = c.mode("mid")
        if md in (None, "mid"):
            c.eq({Y: 1, c.pot(an): -1, ia: -Vb / IL})
            vbr = {ia: Vb / IL}
            if md == "mid":
                c.guard({ia: 1.0}, -IL, 1, "high")
                c.guard({ia: 1.0}, IL, -1, "low")
        else:
            sg = 1.0 if md == "high" else -1.0
            c.eq({Y: 1, c.pot(an): -1}, None, [(-sg * Vb, Const(1.0))])
            c.guard({ia: 1.0}, -sg * IL, -sg, "mid")
            vbr = None                                # constant drop: loss = V |ia|
            vb_sign = sg
    else:
        c.eq({Y: 1, c.pot(an): -1})
    wRef = p.get("wRef_friction") or p["wNominal"]
    cf = p["PRef_friction"] / wRef / wRef if p["PRef_friction"] > 0 else 0.0
    if p["PRef_friction"] > 0 and abs(p["power_w_friction"] - 1.0) > 1e-12:
        c.approx("friction torque ~ w^(power_w - 1) (linear only for power_w = 1)")
    if p["PRef_strayLoad"] > 0:
        c.approx("stray-load torque ~ i^2")
    c.eq({phi: 1, c.pot(fl): -1})
    c.eq({w: 1}, {phi: -1})
    c.eq({tauE: 1, ila: -k})
    c.eq({tauE: 1, c.flow(fl): 1, w: -cf}, {w: -p["Jr"]})
    vb = vbr if vbr is not None else {}
    quads = {"lossPowerArmature": [(R, {ia: 1.0}, {ia: 1.0})],
             "lossPowerCore": [(Gc, {X: 1.0, Y: -1.0}, {X: 1.0, Y: -1.0})],
             "lossPowerFriction": [(cf, {w: 1.0}, {w: 1.0})],
             "lossPowerBrush": [(1.0, vb, {ia: 1.0})] if vb else
                               ([(vb_sign * Vb, {ia: 1.0}, {one: 1.0})] if vbr is None else [(0.0, {ia: 1.0}, {ia: 1.0})]),
             "lossPowerStrayLoad": [(0.0, {ia: 1.0}, {ia: 1.0})]}
    quads["lossPowerTotal"] = [t for v in quads.values() for t in v]
    quads["powerArmature"] = [(1.0, {va: 1.0}, {ia: 1.0})]
    quads["powerMechanical"] = [(-1.0, {w: 1.0}, {c.flow(fl): 1.0})]
    for v, q in quads.items():
        c.s.products[f"{c.e}.{C.var_path('dc_machine', v)}"] = q
    for v, x in (("va", va), ("ia", ia), ("wMechanical", w), ("phiMechanical", phi), ("tauElectrical", tauE),
                 ("Ta", Ta), ("Ra_actual", Ract)):
        c.path(C.var_path("dc_machine", v), {x: 1.0})
    c.path("tauShaft", {c.flow(fl): -1.0})
    c.path("la.i", {ila: 1.0})
    if thermal:
        heat = {"heatPortArmature": quads["lossPowerArmature"], "heatPortCore": quads["lossPowerCore"],
                "heatPortFriction": quads["lossPowerFriction"], "heatPortBrush": quads["lossPowerBrush"],
                "heatPortStrayLoad": quads["lossPowerStrayLoad"], "heatPortPermanentMagnet": [(0.0, {ia: 1.0}, {ia: 1.0})]}
        for h in C.DCPM_HEAT:
            _heat_out(c, heat[h], h)
    _init(c, "ia0", {ia: 1.0})
    _init(c, "w0", {w: 1.0})
    _init(c, "phi0", {phi: 1.0})


# ------------------------------------------------------------------------------------------- three-phase parts
POLY = {"ac_voltage", "star", "delta", "plug_to_pin", "ac_resistor", "ac_inductor", "ac_capacitor", "ac_current_rms",
        "ac_voltage_rms", "ac_power"}


def _ph(port, k):
    return f"{port}.pin[{k}]"


def _sig_used(c, port):
    """Whether a signal output drives any input (then a post-computed output cannot stand in for it)."""
    net = c.net
    tid = net.signal_of.get(f"{c.e}.{port}")
    return any(v == tid and ep != f"{c.e}.{port}" and net.port_type(ep) == "in" for ep, v in net.signal_of.items())


def _clarke(f3):
    """Space phasor (alpha, beta) of three phase functionals: 2/3 (x1 - x2/2 - x3/2), 2/3 sqrt(3)/2 (x2 - x3)."""
    a, b = {}, {}
    for cf, f in zip((2 / 3, -1 / 3, -1 / 3), f3):
        for x, v in f.items():
            a[x] = a.get(x, 0.0) + cf * v
    for cf, f in zip((0.0, 3 ** 0.5 / 3, -3 ** 0.5 / 3), f3):
        for x, v in f.items():
            b[x] = b.get(x, 0.0) + cf * v
    return a, b


def _stamp_poly(c):
    from .ref_signals import Sine
    kn, p = c.d["kind"], c.p
    if kn in ("ac_voltage", "ac_resistor", "ac_inductor", "ac_capacitor"):
        mods = C.KINDS[kn]["mods"]
        for k in range(1, 4):
            v, i = c.var(f"v[{k}]"), c.var(f"i[{k}]")
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            c.eq({v: 1, c.pot(a): -1, c.pot(b): 1})
            c.eq({i: 1, c.flow(a): -1})
            c.eq({c.flow(a): 1, c.flow(b): 1})
            c.path(f"v[{k}]", {v: 1.0})
            c.path(f"i[{k}]", {i: 1.0})
            if kn == "ac_voltage":
                c.eq({v: 1}, None, [(-1.0, Sine(mods["V"](p)[k - 1], p["f"], mods["phase"](p)[k - 1]))])
            elif kn == "ac_resistor":
                c.eq({v: 1, i: -p["R"]})
            elif kn == "ac_inductor":
                c.eq({v: 1}, {i: -p["L"]})
                _init_phase(c, "i0", k, {i: 1.0})
            else:
                c.eq({i: 1}, {v: -p["C"]})
                _init_phase(c, "v0", k, {v: 1.0})
    elif kn == "star":
        for k in range(1, 4):
            c.eq({c.pot(_ph("plug_p", k)): 1, c.pot("pin_n"): -1})
        c.eq({c.flow("pin_n"): 1, **{c.flow(_ph("plug_p", k)): 1 for k in range(1, 4)}})
    elif kn == "delta":
        for j in range(1, 4):
            nxt = j % 3 + 1
            c.eq({c.pot(_ph("plug_n", j)): 1, c.pot(_ph("plug_p", nxt)): -1})
            c.eq({c.flow(_ph("plug_n", j)): 1, c.flow(_ph("plug_p", nxt)): 1})
    elif kn == "plug_to_pin":
        k = int(p["k"])
        c.eq({c.pot(_ph("plug_p", k)): 1, c.pot("pin_p"): -1})
        c.eq({c.flow(_ph("plug_p", k)): 1, c.flow("pin_p"): 1})
        for j in range(1, 4):
            if j != k:
                c.eq({c.flow(_ph("plug_p", j)): 1})
    elif kn in ("ac_current_rms", "ac_voltage_rms"):
        out = "I" if kn == "ac_current_rms" else "V"
        fs = []
        for k in range(1, 4):
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            if kn == "ac_current_rms":
                c.eq({c.pot(a): 1, c.pot(b): -1})
                c.eq({c.flow(a): 1, c.flow(b): 1})
                fs.append({c.flow(a): 1.0})
            else:
                c.eq({c.flow(a): 1})
                c.eq({c.flow(b): 1})
                fs.append({c.pot(a): 1.0, c.pot(b): -1.0})
        c.eq({c.sig(out): 1})                        # stand-in: the output is computed afterwards
        c.s.funcs[c.net.mpath(f"{c.e}.{out}")] = ("rms", fs)
        if _sig_used(c, out):
            c.approx("a quasi-RMS value driving other blocks (nonlinear)")
    elif kn == "ac_power":
        vs, is_ = [], []
        for k in range(1, 4):
            a, ni, nv = _ph("plug_p", k), _ph("plug_ni", k), _ph("plug_nv", k)
            c.eq({c.pot(a): 1, c.pot(ni): -1})
            c.eq({c.flow(a): 1, c.flow(ni): 1})
            c.eq({c.flow(nv): 1})
            vs.append({c.pot(a): 1.0, c.pot(nv): -1.0})
            is_.append({c.flow(a): 1.0})
        va, vb = _clarke(vs)
        ia, ib = _clarke(is_)
        c.eq({c.sig("P"): 1})
        c.eq({c.sig("Q"): 1})
        c.s.products[c.net.mpath(f"{c.e}.P")] = [(1.5, va, ia), (1.5, vb, ib)]
        c.s.products[c.net.mpath(f"{c.e}.Q")] = [(-1.5, va, ib), (1.5, vb, ia)]
        if _sig_used(c, "P") or _sig_used(c, "Q"):
            c.approx("electrical power driving other blocks (nonlinear)")


def _init_phase(c, name, k, functional):
    value, given = c.d["inits"][name]
    v = value[k - 1] if isinstance(value, list) else value
    c.init(f"{name}[{k}]", functional, v, c.k["inits"][name]["priority"], given)


# ------------------------------------------------------------------------------------------- AC machines and drives
AC_PARTS = {"im_core", "pmsm_core", "pmsm_damper_core", "terminal_box", "vf_controller", "signal_ac_voltage",
            "signal_ac_current", "dq_to_three_phase"}


def _stamp_ac(c):
    """Until the nonlinear reference (V3.3): the machines and the drives' blocks get stand-ins with their states
    (three stator currents, two rotor currents, speed and angle; the V/f integrator), enough for the choice of
    fixed initial values and the singularity check, never for numbers."""
    kn, p = c.d["kind"], c.p
    if kn == "terminal_box":
        for k in range(1, 4):
            sp, su = _ph("plug_sp", k), _ph("plugSupply", k)
            c.eq({c.pot(sp): 1, c.pot(su): -1})
            if p["terminal"] == "Y":
                c.eq({c.flow(sp): 1, c.flow(su): 1})
            else:
                prev = _ph("plug_sn", (k - 2) % 3 + 1)        # delta: plug_sn[j] joins plug_sp[j + 1]
                c.eq({c.pot(prev): 1, c.pot(sp): -1})
                c.eq({c.flow(sp): 1, c.flow(su): 1, c.flow(prev): 1})
        if p["terminal"] == "Y":
            c.eq({c.pot(_ph("plug_sn", 1)): 1, c.pot(_ph("plug_sn", 2)): -1})
            c.eq({c.pot(_ph("plug_sn", 2)): 1, c.pot(_ph("plug_sn", 3)): -1})
            c.eq({c.pot(_ph("plug_sn", 1)): 1, c.pot("starpoint"): -1})
            c.eq({c.flow("starpoint"): 1, **{c.flow(_ph("plug_sn", k)): 1 for k in range(1, 4)}})
        else:
            c.eq({c.pot("starpoint"): 1})      # no star point in delta (its node, unconnected, carries no current)
        return
    if kn in ("signal_ac_voltage", "signal_ac_current"):
        x = "v" if kn == "signal_ac_voltage" else "i"
        for k in range(1, 4):
            v, i = c.var(f"v[{k}]"), c.var(f"i[{k}]")
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            c.eq({v: 1, c.pot(a): -1, c.pot(b): 1})
            c.eq({i: 1, c.flow(a): -1})
            c.eq({c.flow(a): 1, c.flow(b): 1})
            c.eq({v if x == "v" else i: 1, c.sig(f"{x}[{k}]"): -1})
            c.path(f"v[{k}]", {v: 1.0})
            c.path(f"i[{k}]", {i: 1.0})
        return
    if kn == "vf_controller":
        _stamp_vf(c)
        return
    if kn == "dq_to_three_phase":
        _stamp_dq3(c)
        return
    _stamp_machine(c)


PHI3 = [k * 2 * math.pi / 3 for k in range(3)]       # symmetricOrientation(3)


def _alpha(a20, Tref):
    return a20 / (1 + a20 * (Tref - 293.15))


def _stamp_vf(c):
    """MSL VfController: der(x) = 2 pi u; amplitude = sqrt(2) VNominal (|u| < fNominal ? |u|/fNominal : 1);
    y[k] = amplitude sin(x - (k-1) 2 pi/3)."""
    p = c.p
    x, am, u = c.var("x"), c.var("amplitude"), c.sig("u")
    VN, fN = p["VNominal"], p["fNominal"]
    c.eq({u: 2 * math.pi}, {x: -1})
    c.eq({am: 1}, None, None, (lambda v, VN=VN, fN=fN: -SQ2 * VN * (abs(v[0]) / fN if abs(v[0]) < fN else 1.0), [u]))
    for k in range(1, 4):
        th = -PHI3[k - 1]
        c.eq({c.sig(f"y[{k}]"): 1}, None, None, (lambda v, th=th: -v[0] * math.sin(v[1] + th), [am, x]))
    c.path("x", {x: 1.0})
    c.path("amplitude", {am: 1.0})
    c.init("x", {x: 1.0}, 0.0, 0, True, forced=True)


def _stamp_dq3(c):
    """MSL DQToThreePhase: y[k] = sqrt(2) (d cos(phi_k - p phi) + q sin(phi_k - p phi)), phi_k = (k-1) 2 pi/3."""
    pp = c.p["p"]
    d, q, ph = c.sig("d"), c.sig("q"), c.sig("phi")
    for k in range(1, 4):
        th = PHI3[k - 1]
        c.eq({c.sig(f"y[{k}]"): 1}, None, None,
             (lambda v, th=th: -SQ2 * (v[0] * math.cos(th - pp * v[2]) + v[1] * math.sin(th - pp * v[2])), [d, q, ph]))


def _clarke_rows(xs):
    """(alpha, beta, zero) functionals of three phase variables (MSL: 2/3 sum x_k (cos, sin)(phi_k); sum/3)."""
    a = {x: 2 / 3 * math.cos(th) for x, th in zip(xs, PHI3)}
    b = {x: 2 / 3 * math.sin(th) for x, th in zip(xs, PHI3)}
    z = {x: 1 / 3 for x in xs}
    return a, b, z


def _loss_torque(PRef, wRef, power_w, w, factor=1.0):
    """The MSL loss torques (Friction, StrayLoad, PermanentMagnetLosses) on the flange: tauRef sign(w) (|w|/wRef)^pw,
    friction linear below 0.001 wRef."""
    if PRef <= 0:
        return 0.0
    tauRef = PRef / wRef
    return factor * tauRef * math.copysign(1.0, w) * (abs(w) / wRef) ** power_w


def _friction_torque(PRef, wRef, power_w, w):
    if PRef <= 0:
        return 0.0
    tauRef = PRef / wRef
    wL = 0.001 * wRef
    if abs(w) > wL:
        return tauRef * math.copysign(1.0, w) * (abs(w) / wRef) ** power_w
    return tauRef * (wL / wRef) ** power_w * w / wL


def _stamp_machine(c):
    """IM_SquirrelCage and SM_PermanentMagnet, written independently of MSL's structure (same equations):
    stator phases -> Rs (Ts) -> space phasor u = 2/3 sum u_k e^(j phi_k), zero sequence u0 = Lszero d i0/dt; core
    conductance Gc = PRef/(3 VRef^2) across u; stray inductance Lssigma; airgap. IM: stator frame, states the stray
    current i_L and the rotor current i_r (stator frame): u - Gc... ; Lm d(i_L + i_r)/dt + Lrsigma d i_r/dt
    + Rr i_r - p w J (Lm (i_L + i_r) + Lrsigma i_r) = 0. PMSM: rotor frame (gamma = p phi), states i_dq (and the
    damper's i_D); psi = (Lmd (i_d + Ie - i_Dd), Lmq (i_q - i_Dq)). Torque 3/2 p (i x psi); loss torques of
    friction, stray load and the magnet; rotor inertia Jr. Nonlinear terms: the rotation, speed x flux, torque,
    the loss torques, temperature-dependent resistances."""
    kn, p = c.d["kind"], c.p
    pp = p["p"]
    m3 = (1, 2, 3)
    th = c.d.get("enabled", set())
    a_s = _alpha(p["alpha20s"], p["TsRef"])
    ws = 2 * math.pi * p["fsNominal"]
    # stator: phases
    vs = [c.var(f"vs[{k}]") for k in m3]
    is_ = [c.var(f"is[{k}]") for k in m3]
    u = [c.var(f"u[{k}]") for k in m3]
    for k, v_, i_, u_ in zip(m3, vs, is_, u):
        a, b = _ph("plug_sp", k), _ph("plug_sn", k)
        c.eq({v_: 1, c.pot(a): -1, c.pot(b): 1})
        c.eq({i_: 1, c.flow(a): -1})
        c.eq({c.flow(a): 1, c.flow(b): 1})
        hp = f"heatPortStatorWinding{k}"
        if hp in th and a_s != 0:
            T = c.pot(hp)
            c.eq({u_: 1, v_: -1}, None, None,
                 (lambda v, R=p["Rs"], a_=a_s, Tr=p["TsRef"]: R * (1 + a_ * (v[1] - Tr)) * v[0], [i_, T]))
        else:
            Tk = c.pot(hp) if hp in th else None
            R = p["Rs"] * (1 + a_s * (p["TsOperational"] - p["TsRef"])) if Tk is None else p["Rs"]
            c.eq({u_: 1, v_: -1, i_: R})
        c.path(f"vs[{k}]", {v_: 1.0})
        c.path(f"is[{k}]", {i_: 1.0})
        _init_phase(c, "is0", k, {i_: 1.0})
    ua, ub, u0 = c.var("u_a"), c.var("u_b"), c.var("u0")
    ia, ib, i0 = c.var("i_a"), c.var("i_b"), c.var("i0")
    for x, f_ in zip((ua, ub, u0), _clarke_rows(u)):
        c.eq({x: 1, **{k_: -v_ for k_, v_ in f_.items()}})
    for x, f_ in zip((ia, ib, i0), _clarke_rows(is_)):
        c.eq({x: 1, **{k_: -v_ for k_, v_ in f_.items()}})
    Ls0 = p.get("Lszero") or p["Lssigma"]
    c.eq({u0: 1}, {i0: -Ls0})
    c.path("i_0_s", {i0: -1.0})
    Gc = 0.0
    if (p.get("PRef_statorCore") or 0) > 0:
        Gc = p["PRef_statorCore"] / (3 * p["VRef_statorCore"] ** 2)
    iLa, iLb = c.var("airGap.i_ss[1]"), c.var("airGap.i_ss[2]")
    Lsig = p["Lssigma"]
    phi, w = c.var("phiMechanical"), c.var("wMechanical")
    tau = c.var("tauElectrical")
    if kn == "im_core":
        Lm, Lr, Rr = p["Lm"], p["Lrsigma"], p["Rr"]
        a_r = _alpha(p["alpha20r"], p["TrRef"])
        ira, irb = c.var("airGap.i_rs[1]"), c.var("airGap.i_rs[2]")
        # i_sp = i_L + Gc u
        c.eq({ia: 1, iLa: -1, ua: -Gc})
        c.eq({ib: 1, iLb: -1, ub: -Gc})
        # u = Lssigma d i_L/dt + Lm d(i_L + i_r)/dt
        c.eq({ua: 1}, {iLa: -(Lsig + Lm), ira: -Lm})
        c.eq({ub: 1}, {iLb: -(Lsig + Lm), irb: -Lm})
        # rotor in the stator frame
        rot_hp = "heatPortRotorWinding" in th
        Trw = c.pot("heatPortRotorWinding") if rot_hp else None
        RrOp = Rr * (1 + a_r * (p["TrOperational"] - p["TrRef"])) if not rot_hp else Rr

        def rotor(v, comp, Lm=Lm, Lr=Lr, Rr=RrOp, a_r=a_r if rot_hp else 0.0, Tr=p["TrRef"], pp=pp):
            iL1, iL2, ir1, ir2, w_ = v[:5]
            R_ = Rr * (1 + a_r * (v[5] - Tr)) if len(v) > 5 else Rr
            we = pp * w_
            psi1, psi2 = Lm * (iL1 + ir1) + Lr * ir1, Lm * (iL2 + ir2) + Lr * ir2
            # - we J psi: J = [[0, -1], [1, 0]] -> (we psi2, -we psi1)
            return (R_ * ir1 + we * psi2) if comp == 0 else (R_ * ir2 - we * psi1)
        deps = [iLa, iLb, ira, irb, w] + ([Trw] if rot_hp and a_r != 0 else [])
        c.eq({}, {iLa: Lm, ira: Lm + Lr}, None, (lambda v: rotor(v, 0), deps))
        c.eq({}, {iLb: Lm, irb: Lm + Lr}, None, (lambda v: rotor(v, 1), deps))
        # torque 3/2 p Lm (iL_b ir_a - iL_a ir_b)
        c.eq({tau: 1}, None, None, (lambda v, k_=1.5 * pp * Lm: -k_ * (v[1] * v[2] - v[0] * v[3]), [iLa, iLb, ira, irb]))
        psa, psb = c.var("airGap.psi_ms[1]"), c.var("airGap.psi_ms[2]")
        c.eq({psa: 1, iLa: -Lm, ira: -Lm})
        c.eq({psb: 1, iLb: -Lm, irb: -Lm})
        c.path("airGap.psi_ms[1]", {psa: 1.0})
        c.path("airGap.psi_ms[2]", {psb: 1.0})
        c.path("airGap.i_ms[1]", {iLa: 1.0, ira: 1.0})
        c.path("airGap.i_ms[2]", {iLb: 1.0, irb: 1.0})
        c.path("airGap.i_ss[1]", {iLa: 1.0})
        c.path("airGap.i_ss[2]", {iLb: 1.0})
        # MSL's ir: the cage current in the rotor frame = -R(gamma)^T i_rs
        c.func("ir[1]", lambda a1, a2, f_, pp=pp: -(np.cos(pp * f_) * a1 + np.sin(pp * f_) * a2), [ira, irb, phi])
        c.func("ir[2]", lambda a1, a2, f_, pp=pp: -(-np.sin(pp * f_) * a1 + np.cos(pp * f_) * a2), [ira, irb, phi])
        # initial cage currents: the rotor-frame value at the initial angle
        g0 = pp * c.d["inits"]["phi0"][0]
        for k, (ca, cb) in enumerate(((-math.cos(g0), -math.sin(g0)), (math.sin(g0), -math.cos(g0))), 1):
            _init_phase(c, "ir0", k, {ira: ca, irb: cb})
        rot_loss = lambda a1, a2, R_=RrOp: 1.5 * R_ * (a1 ** 2 + a2 ** 2)
        rot_deps = [ira, irb]
    else:
        Lmd, Lmq = p["Lmd"], p["Lmq"]
        Ie = SQ2 * p["VsOpenCircuit"] / (Lmd * ws)
        dmp = kn == "pmsm_damper_core"
        idd, iqq = c.var("airGap.i_sr[1]"), c.var("airGap.i_sr[2]")
        if dmp:
            iDd, iDq = c.var("iD[1]"), c.var("iD[2]")
            Rd, Rq = p["Rrd"], p.get("Rrq") or p["Rrd"]
            Ld, Lq = p["Lrsigmad"], p.get("Lrsigmaq") or p["Lrsigmad"]
            a_r = _alpha(p["alpha20r"], p["TrRef"])
            fr = 1 + a_r * (p["TrOperational"] - p["TrRef"])
            # damper: Lmd d(i_d - i_Dd)/dt = R_D i_Dd + L_D d i_Dd/dt (rotor-side voltage d psi_mr/dt)
            c.eq({iDd: -Rd * fr}, {idd: Lmd, iDd: -(Lmd + Ld)})
            c.eq({iDq: -Rq * fr}, {iqq: Lmq, iDq: -(Lmq + Lq)})
            c.path("ir[1]", {iDd: -1.0})
            c.path("ir[2]", {iDq: -1.0})
            _init_phase(c, "ir0", 1, {iDd: -1.0})
            _init_phase(c, "ir0", 2, {iDq: -1.0})
        # stator in the rotor frame: R^T u = Lssigma (i' + we J i) + psi' + we J psi
        bd = {idd: -(Lsig + Lmd)}
        bq = {iqq: -(Lsig + Lmq)}
        if dmp:
            bd[iDd] = Lmd
            bq[iDq] = Lmq

        def stat(v, comp, Lmd=Lmd, Lmq=Lmq, Ie=Ie, Lsig=Lsig, pp=pp, dmp=dmp):
            id_, iq_, w_ = v[:3]
            Dd, Dq = (v[3], v[4]) if dmp else (0.0, 0.0)
            we = pp * w_
            psd, psq = Lmd * (id_ + Ie - Dd), Lmq * (iq_ - Dq)
            # J x = (-x2, x1)
            if comp == 0:
                return -we * (-(Lsig * iq_) - psq)
            return -we * (Lsig * id_ + psd)
        vd, vq = c.var("v_d"), c.var("v_q")
        deps = [idd, iqq, w] + ([iDd, iDq] if dmp else [])
        c.eq({vd: 1}, bd, None, (lambda v: stat(v, 0), deps))
        c.eq({vq: 1}, bq, None, (lambda v: stat(v, 1), deps))
        # the rotation between the frames, written in the direction the network drives: a voltage-fed machine
        # (orientation "v": v_dq = R^T u, i_sp = R i_dq) or a current-fed one ("c": u = R v_dq, i_dq = R^T i_L)
        rot = lambda a1, a2, g: (math.cos(g) * a1 - math.sin(g) * a2, math.sin(g) * a1 + math.cos(g) * a2)
        rotT = lambda a1, a2, g: (math.cos(g) * a1 + math.sin(g) * a2, -math.sin(g) * a1 + math.cos(g) * a2)
        if c.s.orient.get(c.e, "v") == "v":
            for k_, x in enumerate((vd, vq)):
                c.eq({x: -1}, None, None, (lambda v, k_=k_, pp=pp: rotT(v[0], v[1], pp * v[2])[k_], [ua, ub, phi]))
            # i_sp = R i_dq + Gc u (the stray current in the stator frame)
            for k_, (x, ux) in enumerate(((ia, ua), (ib, ub))):
                c.eq({x: 1, ux: -Gc}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [idd, iqq, phi]))
        else:
            for k_, x in enumerate((ua, ub)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [vd, vq, phi]))
            c.eq({iLa: 1, ia: -1, ua: Gc})
            c.eq({iLb: 1, ib: -1, ub: Gc})
            for k_, x in enumerate((idd, iqq)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rotT(v[0], v[1], pp * v[2])[k_], [iLa, iLb, phi]))

        def torque(v, Lmd=Lmd, Lmq=Lmq, Ie=Ie, pp=pp, dmp=dmp):
            id_, iq_ = v[0], v[1]
            Dd, Dq = (v[2], v[3]) if dmp else (0.0, 0.0)
            return -1.5 * pp * (iq_ * Lmd * (id_ + Ie - Dd) - id_ * Lmq * (iq_ - Dq))
        c.eq({tau: 1}, None, None, (torque, [idd, iqq] + ([iDd, iDq] if dmp else [])))
        psd_, psq_ = c.var("airGap.psi_mr[1]"), c.var("airGap.psi_mr[2]")
        c.eq({psd_: 1, idd: -Lmd, **({iDd: Lmd} if dmp else {})}, None, [(-Lmd * Ie, Const(1.0))])
        c.eq({psq_: 1, iqq: -Lmq, **({iDq: Lmq} if dmp else {})})
        c.path("airGap.psi_mr[1]", {psd_: 1.0})
        c.path("airGap.psi_mr[2]", {psq_: 1.0})
        c.path("airGap.i_sr[1]", {idd: 1.0})
        c.path("airGap.i_sr[2]", {iqq: 1.0})
        if dmp:
            c.func("airGap.i_mr[1]", lambda a1, a2, Ie=Ie: a1 + Ie - a2, [idd, iDd])
            c.path("airGap.i_mr[2]", {iqq: 1.0, iDq: -1.0})
        else:
            c.func("airGap.i_mr[1]", lambda a1, Ie=Ie: a1 + Ie, [idd])
            c.path("airGap.i_mr[2]", {iqq: 1.0})
        c.func("airGap.i_ss[1]", lambda a1, a2, f_, pp=pp: np.cos(pp * f_) * a1 - np.sin(pp * f_) * a2, [idd, iqq, phi])
        c.func("airGap.i_ss[2]", lambda a1, a2, f_, pp=pp: np.sin(pp * f_) * a1 + np.cos(pp * f_) * a2, [idd, iqq, phi])
        if c.s.orient.get(c.e, "v") == "v":
            for k_, x in enumerate((iLa, iLb)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [idd, iqq, phi]))
        if dmp:
            rot_loss = lambda a1, a2, Rd=Rd * fr, Rq=Rq * fr: 1.5 * (Rd * a1 ** 2 + Rq * a2 ** 2)
            rot_deps = [iDd, iDq]
        else:
            rot_loss, rot_deps = None, []
    # mechanics: Jr dw/dt = tau + flange.tau - friction - stray - magnet losses
    c.eq({phi: 1, c.pot("flange"): -1})
    c.eq({w: 1}, {phi: -1})
    fr_ = (p["PRef_friction"], p.get("wRef_friction") or ws / pp, p["power_w_friction"])
    st_ = (p.get("PRef_strayLoad") or 0.0, p.get("IRef_strayLoad") or 1.0, p.get("wRef_strayLoad") or ws / pp,
           p.get("power_w_strayLoad") or 1.0)
    pm_ = (p.get("PRef_pm") or 0.0, p.get("IRef_pm") or 1.0, p.get("wRef_pm") or ws / pp)

    def losses_t(v):
        w_, i1, i2, i3 = v
        irms2 = (i1 * i1 + i2 * i2 + i3 * i3) / 3
        tf = _friction_torque(fr_[0], fr_[1], fr_[2], w_)
        ts = _loss_torque(st_[0], st_[2], st_[3], w_, irms2 / st_[1] ** 2)
        tp = _loss_torque(pm_[0], pm_[2], 1.0, w_, (math.sqrt(irms2) / pm_[1]) ** 2) if pm_[0] > 0 else 0.0
        return tf, ts, tp
    c.eq({tau: -1, c.flow("flange"): -1}, {w: p["Jr"]}, None, (lambda v: sum(losses_t(v)), [w] + is_))
    c.path("phiMechanical", {phi: 1.0})
    c.path("wMechanical", {w: 1.0})
    c.path("tauElectrical", {tau: 1.0})
    c.path("tauShaft", {c.flow("flange"): -1.0})
    _init(c, "w0", {w: 1.0})
    _init(c, "phi0", {phi: 1.0})
    # power balance (MSL powerBalance.*) as outputs
    Rs_op = p["Rs"] * (1 + a_s * (p["TsOperational"] - p["TsRef"]))
    cl = [(1.5 * Gc, {ua: 1.0}, {ua: 1.0}), (1.5 * Gc, {ub: 1.0}, {ub: 1.0})]
    va, vb, _ = _clarke_rows(vs)
    pr = c.s.products
    pr[f"{c.e}.powerBalance.powerStator"] = [(1.5, va, {ia: 1.0}), (1.5, vb, {ib: 1.0})]
    pr[f"{c.e}.powerBalance.powerMechanical"] = [(-1.0, {w: 1.0}, {c.flow("flange"): 1.0})]
    pr[f"{c.e}.powerBalance.lossPowerStatorWinding"] = [(Rs_op, {x: 1.0}, {x: 1.0}) for x in is_]
    pr[f"{c.e}.powerBalance.lossPowerStatorCore"] = cl
    pr[f"{c.e}.powerBalance.lossPowerRotorCore"] = [(0.0, {w: 1.0}, {w: 1.0})]
    c.func("powerBalance.lossPowerFriction", lambda w_: np.vectorize(lambda x: _friction_torque(*fr_, x) * x)(w_), [w])
    c.func("powerBalance.lossPowerStrayLoad",
           lambda w_, i1, i2, i3: np.vectorize(lambda x, a, b, d: _loss_torque(st_[0], st_[2], st_[3], x,
                                                                            (a * a + b * b + d * d) / 3 / st_[1] ** 2) * x)(w_, i1, i2, i3),
           [w] + is_)
    if kn != "im_core":
        c.func("powerBalance.lossPowerPermanentMagnet",
               lambda w_, i1, i2, i3: np.vectorize(lambda x, a, b, d: (_loss_torque(pm_[0], pm_[2], 1.0, x,
                                                                                    (a * a + b * b + d * d) / 3 / pm_[1] ** 2) if pm_[0] > 0 else 0.0) * x)(w_, i1, i2, i3),
               [w] + is_)
    if rot_loss is not None:
        c.func("powerBalance.lossPowerRotorWinding", rot_loss, rot_deps)
    parts = ["lossPowerStatorWinding", "lossPowerStatorCore", "lossPowerFriction", "lossPowerStrayLoad"]
    parts += (["lossPowerRotorWinding"] if rot_loss is not None else []) + (["lossPowerPermanentMagnet"] if kn != "im_core" else [])
    deps_all = sorted(set([w, ua, ub] + is_ + rot_deps))

    def total(*cols, deps_all=deps_all):
        v = dict(zip(deps_all, cols))
        out = Rs_op * (v[is_[0]] ** 2 + v[is_[1]] ** 2 + v[is_[2]] ** 2) + 1.5 * Gc * (v[ua] ** 2 + v[ub] ** 2)
        out = out + np.vectorize(lambda x: _friction_torque(*fr_, x) * x)(v[w])
        irms2 = (v[is_[0]] ** 2 + v[is_[1]] ** 2 + v[is_[2]] ** 2) / 3
        out = out + np.vectorize(lambda x, r2: _loss_torque(st_[0], st_[2], st_[3], x, r2 / st_[1] ** 2) * x)(v[w], irms2)
        if kn != "im_core" and pm_[0] > 0:
            out = out + np.vectorize(lambda x, r2: _loss_torque(pm_[0], pm_[2], 1.0, x, r2 / pm_[1] ** 2) * x)(v[w], irms2)
        if rot_loss is not None:
            out = out + rot_loss(*[v[d] for d in rot_deps])
        return out
    c.func("powerBalance.lossPowerTotal", total, deps_all)
    # heat ports: the losses leave as heat (nonlinear terms)
    if th:
        for k, i_ in zip(m3, is_):
            hp = f"heatPortStatorWinding{k}"
            if a_s != 0:
                c.eq({c.flow(hp): 1}, None, None,
                     (lambda v, R=p["Rs"], a_=a_s, Tr=p["TsRef"]: R * (1 + a_ * (v[1] - Tr)) * v[0] ** 2, [i_, c.pot(hp)]))
            else:
                c.eq({c.flow(hp): 1}, None, None, (lambda v, R=p["Rs"]: R * v[0] ** 2, [i_]))
        c.eq({c.flow("heatPortStatorCore"): 1}, None, None, (lambda v, G=Gc: 1.5 * G * (v[0] ** 2 + v[1] ** 2), [ua, ub]))
        c.eq({c.flow("heatPortRotorCore"): 1})
        c.eq({c.flow("heatPortFriction"): 1}, None, None, (lambda v: _friction_torque(*fr_, v[0]) * v[0], [w]))
        c.eq({c.flow("heatPortStrayLoad"): 1}, None, None,
             (lambda v: _loss_torque(st_[0], st_[2], st_[3], v[0], (v[1] ** 2 + v[2] ** 2 + v[3] ** 2) / 3 / st_[1] ** 2) * v[0],
              [w] + is_))
        if "heatPortPermanentMagnet" in c.k["ports"]:
            c.eq({c.flow("heatPortPermanentMagnet"): 1}, None, None,
                 (lambda v: (_loss_torque(pm_[0], pm_[2], 1.0, v[0], (v[1] ** 2 + v[2] ** 2 + v[3] ** 2) / 3 / pm_[1] ** 2)
                             if pm_[0] > 0 else 0.0) * v[0], [w] + is_))
        if "heatPortRotorWinding" in c.k["ports"]:
            if kn == "im_core":
                a_r = _alpha(p["alpha20r"], p["TrRef"])
                c.eq({c.flow("heatPortRotorWinding"): 1}, None, None,
                     (lambda v, R=p["Rr"], a_=a_r, Tr=p["TrRef"]: 1.5 * R * (1 + a_ * (v[2] - Tr)) * (v[0] ** 2 + v[1] ** 2),
                      rot_deps + [c.pot("heatPortRotorWinding")]))
            else:
                c.eq({c.flow("heatPortRotorWinding"): 1}, None, None, (lambda v: rot_loss(v[0], v[1]), rot_deps))
