"""Static equilibrium of the M4 model in still water, from the H5 hydrostatics.

Small-motion solve for (hinge heave, fore-body pitch, aft-body pitch) with the hinge free
(no PTO torque), using the same linear hydrostatics SEA-Stack applies: per float
    F_z = -rho g (C33 dz + C35 th) + rho g V - m g,    M_y = -rho g (C53 dz + C55 th)
with dz, th measured from the H5 reference pose (cg), plus the weights of the two frames.
Prints YAML-ready initial poses.  Usage: python equilibrium_newcog.py [--h5 PATH] [--old]
"""
import argparse
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import fsolve

HERE = Path(__file__).resolve().parent
G = 9.81
O_Z = 2.1                       # design hinge height above the SWL
X_FLOAT = {"body1": 13.30401, "body2": -0.00099, "body3": -0.00099, "body4": -7.99988}
MASS = {"body1": 3398.0, "body2": 4819.0, "body3": 4819.0, "body4": 14941.0}
FORE = ["body1", "body2", "body3"]
AFT = ["body4"]
FRAME = {   # mass, (x, z) of the centre of mass relative to the hinge O, group
    "fore_frame": (7255.0, (3.76, -0.70), "fore"),
    "aft_frame": (2677.0, (-4.70, -0.29), "aft"),
}
OLD_FRAME = {"fore_frame": (7255.0, (3.8291, -0.6623), "fore"),
             "aft_frame": (2677.0, (-3.2961, -0.3339), "aft")}
COG_NEW = {"body1": -0.7912, "body2": 0.37, "body3": 0.37, "body4": -1.2309}


def rot(th, x, z):
    return x * math.cos(th) + z * math.sin(th), -x * math.sin(th) + z * math.cos(th)


def solve(h5_path, cog, frames):
    with h5py.File(h5_path) as f:
        rho = float(f["simulation_parameters/rho"][0, 0])
        C = {b: f[f"{b}/hydro_coeffs/linear_restoring_stiffness"][:] for b in MASS}
        V = {b: float(f[f"{b}/properties/disp_vol"][0, 0]) for b in MASS}
        cgz = {b: float(f[f"{b}/properties/cg"][2, 0]) for b in MASS}
    cog = {b: cgz[b] for b in MASS} if cog is None else cog

    def state(u):
        dz, tf, ta = u
        pos, fz, my = {}, {}, {}
        for b in MASS:
            th = tf if b in FORE else ta
            rx, rz = rot(th, X_FLOAT[b], cog[b] - O_Z)
            x, z = rx, O_Z + dz + rz
            d = z - cgz[b]
            fz[b] = -rho * G * (C[b][2, 2] * d + C[b][2, 4] * th) + rho * G * V[b] - MASS[b] * G
            my[b] = -rho * G * (C[b][4, 2] * d + C[b][4, 4] * th)
            pos[b] = (x, z)
        return pos, fz, my

    def residual(u):
        dz, tf, ta = u
        pos, fz, my = state(u)
        fz_f = {}
        tot_f = tot_a = 0.0
        sum_fz = sum(fz.values())
        m_tot = sum(my.values())
        m_aft = sum(my[b] for b in AFT)
        for b in MASS:
            m_tot += -pos[b][0] * fz[b]
        for b in AFT:
            m_aft += -pos[b][0] * fz[b]
        for n, (m, (xc, zc), grp) in frames.items():
            th = tf if grp == "fore" else ta
            rx, _ = rot(th, xc, zc)
            sum_fz -= m * G
            m_tot += -rx * (-m * G)
            if grp == "aft":
                m_aft += -rx * (-m * G)
        return [sum_fz, m_tot, m_aft]

    u = fsolve(residual, [0.0, 0.0, 0.0], xtol=1e-12)
    return u, state(u), cog, residual(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, default=HERE / "hydroData" / "m4_newcog.h5")
    ap.add_argument("--old", action="store_true", help="old model (floats at SWL, old frame COMs)")
    a = ap.parse_args()
    if a.old:
        u, (pos, fz, my), cog, res = solve(HERE / "hydroData" / "m4.h5", {b: 0.0 for b in MASS}, OLD_FRAME)
    else:
        u, (pos, fz, my), cog, res = solve(a.h5, None, FRAME)
    dz, tf, ta = u
    print(f"residuals {np.round(res, 6)}")
    print(f"hinge heave {dz:.5f} m, fore pitch {tf:.6f} rad ({math.degrees(tf):.4f} deg), "
          f"aft pitch {ta:.6f} rad ({math.degrees(ta):.4f} deg)")
    q = lambda th: [round(math.cos(th / 2), 9), 0.0, round(math.sin(th / 2), 9), 0.0]
    for b in MASS:
        th = tf if b in FORE else ta
        print(f"{b}: location [{pos[b][0]:.5f}, 0.0, {pos[b][1]:.5f}]  orientation {q(th)}")
    print(f"fore_frame/aft_frame: location [0.0, 0.0, {O_Z + dz:.5f}]  orientations {q(tf)} / {q(ta)}")


if __name__ == "__main__":
    main()
