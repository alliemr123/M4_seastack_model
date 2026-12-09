"""Run Capytaine BEM analysis for the M4 1-2-1 WEC and export BEMIO H5.

This script:
  1. Loads the four Nemoh float meshes written by generate_meshes.py
  2. Joins them into one multi-body FloatingBody so the BEM solves the whole
     1-2-1 array at once, with full hydrodynamic cross-coupling between floats
  3. Solves radiation (24 DOF) and diffraction problems
  4. Computes impulse response functions (radiation RIRF and excitation IRF)
  5. Writes a single 4-body BEMIO HDF5 file for SEA-Stack

Why one combined solve
----------------------
The mid floats sit 2.8 diameters apart and the aft float is 2.9 diameters from
them, so radiated and scattered waves from one hull measurably drive the others.
Joining the meshes means Capytaine builds one influence matrix over all four
hulls, so the off-diagonal blocks of added mass and damping are real coupling
terms rather than zeros. Solving the floats separately would discard that.

The layout and dimensions come from generate_meshes.py, so the two files cannot
drift apart. Keep --scale consistent with the scale the meshes were written at.

Dependencies:
    pip install capytaine numpy h5py scipy
    pip install joblib          # optional, for parallel BEM solve

Usage:
    python run_bem_newcog.py          # full solve, writes hydroData/m4_newcog.h5
    python run_bem_newcog.py --quick  # reduced resolution for testing
    python run_bem.py --show          # view the assembled 4-body mesh, no solve
    python run_bem.py --from-nc hydroData/m4_capytaine.nc   # post-processing only
    python run_bem.py --help

For the BEM itself prefer a coarser mesh than the visual default, e.g.
    python generate_meshes.py --n-z 24 --n-theta 20 --no-plot
which is ample for these hulls (ka < 0.8 across the band) and roughly 8x cheaper.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import h5py

try:
    import capytaine as cpt
except ImportError:
    raise ImportError(
        "Capytaine is required: pip install capytaine\n"
        "See https://capytaine.github.io/stable/user_manual/installation.html"
    )

# Geometry is owned by generate_meshes.py; importing keeps the two in step.
from generate_meshes import MODEL_FLOATS, MODEL_WATER_DEPTH, RHO, SCALE

G = 9.81

# Height of each float's CoG relative to the SWL, metres at MODEL scale (x SCALE for
# prototype). Values are the reference model's float + ballast COGs
# (ref/M4L_4fl_scale_mult.for: float/ballast heights below the pivot O at +2.1 m):
#   bow  -0.7912 m, mid floats +0.3700 m, aft -1.2309 m  (prototype)
# They reproduce Howe et al. 2023 Table II (aft-arm KG 0.089 vs 0.087 m, whole KG
# 0.136 vs 0.140-0.143 m, model scale). The rotation centre of the BEM, the H5 cg and
# the SEA-Stack body reference frame must all sit at this point, with the body's centre
# of mass on its reference frame (see ../reg_waves_newcog/m4_regular.model.yaml).
# The original run_bem.py kept these at 0 because, before the free-surface lids were
# added, an offset rotation centre corrupted the aft float's added mass.
PROTOTYPE_COG_Z = {
    "bow": -0.7912,
    "mid_port": 0.3700,
    "mid_stbd": 0.3700,
    "aft": -1.2309,
}
MODEL_COG_Z = {k: v / SCALE for k, v in PROTOTYPE_COG_Z.items()}


def float_specs(scale: float = SCALE) -> list:
    """Float geometry at the requested scale, in mesh order."""
    return [s.scaled(scale) for s in MODEL_FLOATS]


# Capytaine's Delhommeau Green function refuses kh < 0.1 outright and its Prony
# decomposition still fails somewhat above that, so keep a margin.
KH_MIN = 0.2

# Equilibrium: with the reference per-float masses (float + ballast) the fore and
# aft assemblies are each close to neutrally buoyant at the DESIGN draught, so the
# device floats near z = 0 (the real M4 relies on its mooring for final trim, which
# we do not model). The BEM is therefore evaluated at the design waterline (no
# sink). Lids are still generated to remove irregular frequencies.
SINK = 0.0  # m, prototype scale (design draught; Scenario B uses ref float masses)


def min_usable_omega(water_depth: float, kh_min: float = KH_MIN) -> float:
    """Lowest angular frequency the finite-depth Green function can handle."""
    k = kh_min / water_depth
    return math.sqrt(G * k * math.tanh(kh_min))


def drop_failed_frequencies(dataset):
    """Remove frequencies the solver could not evaluate.

    fill_dataset writes NaN instead of raising, and a single NaN frequency makes
    every IRF value NaN because the IRFs integrate across the whole spectrum.
    """
    import numpy as _np

    bad = _np.zeros(dataset.sizes["omega"], dtype=bool)
    for var in ("added_mass", "radiation_damping",
                "Froude_Krylov_force", "diffraction_force"):
        if var in dataset:
            da = dataset[var]
            others = [d for d in da.dims if d != "omega"]
            bad |= _np.isnan(da).any(dim=others).values

    if not bad.any():
        return dataset

    omegas = dataset["omega"].values
    print(f"\n  WARNING: {int(bad.sum())} of {len(omegas)} frequencies did not solve "
          f"and are being dropped:")
    print(f"    omega = {_np.round(omegas[bad], 4)} rad/s")
    print("    These sit below the finite-depth Green function limit; "
          "raise --freq-min.")
    return dataset.sel(omega=omegas[~bad])


def load_bodies(meshes_dir: Path, scale: float = SCALE) -> list[cpt.FloatingBody]:
    """Load the Nemoh meshes and configure each float as a rigid body."""
    bodies = []
    for spec in float_specs(scale):
        mesh_path = meshes_dir / f"{spec.name}.nemoh"
        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Mesh not found: {mesh_path}\n"
                "Run generate_meshes.py first (and check --scale matches)."
            )

        mesh = cpt.load_mesh(str(mesh_path), file_format="nemoh")
        # Sink the float to its loaded-equilibrium draught, then cap the internal
        # free surface with a lid. The lid removes irregular frequencies, which
        # otherwise corrupt the larger floats' added mass near omega ~ 3 rad/s.
        mesh.translate([0.0, 0.0, -SINK])
        lid = mesh.generate_lid(z=0.0)
        body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid)

        cog_z = MODEL_COG_Z.get(spec.name, 0.0) * scale - SINK
        cog = np.array([spec.x, spec.y, cog_z])
        # SEA-Stack applies radiation and excitation loads at the body CoG, so the
        # rigid-body DOFs have to be defined about the same point.
        body.center_of_mass = cog
        body.rotation_center = cog
        body.add_all_rigid_body_dofs()
        body.keep_immersed_part()
        body.name = spec.name
        bodies.append(body)
        print(f"  Loaded {body.name:9s}: {body.mesh.nb_faces:5d} panels, "
              f"lid {body.lid_mesh.nb_faces if body.lid_mesh is not None else 0}, "
              f"cog={np.round(cog, 3)}")

    return bodies


def compute_body_hydrostatics(bodies: list[cpt.FloatingBody]) -> list[dict]:
    """Compute hydrostatic properties for each body from its mesh.

    Returns a list of dicts with keys: 'stiffness' (6x6), 'disp_vol', 'cb' (3,).
    """
    results = []
    total_v = 0.0
    for body in bodies:
        hs = body.compute_hydrostatics(rho=RHO, g=G)
        C = np.array(hs["hydrostatic_stiffness"])  # 6x6, physical units
        dv = float(hs["disp_volume"])
        cb = np.array(hs["center_of_buoyancy"]).flatten()[:3]
        total_v += dv
        results.append({"stiffness": C, "disp_vol": dv, "cb": cb})
        print(f"  {body.name:9s}: V_disp={dv:8.3f} m^3, cb_z={cb[2]:7.3f} m, "
              f"C33={C[2,2]:10.0f} N/m, C55={C[4,4]:11.0f} N*m/rad")
    print(f"  {'TOTAL':9s}: V_disp={total_v:8.3f} m^3 "
          f"-> {RHO * total_v:.0f} kg displaced at rho={RHO:.0f}")
    return results


def solve_bem(
    bodies: list[cpt.FloatingBody],
    freq_range: np.ndarray,
    wave_directions: np.ndarray,
    water_depth: float,
    n_jobs: int = 1,
) -> "xarray.Dataset":
    """Join the floats and solve the coupled BEM problem.

    Parameters
    ----------
    n_jobs : int
        Number of parallel workers. 1 = sequential (no joblib dependency).
        -1 = use all available CPU cores. Requires ``pip install joblib``.
    """
    import xarray as xr

    all_bodies = bodies[0]
    for b in bodies[1:]:
        all_bodies = all_bodies + b
    all_bodies.keep_immersed_part()

    n_panels = all_bodies.mesh.nb_faces
    n_dof = len(all_bodies.dofs)
    n_problems = len(freq_range) * (n_dof + len(wave_directions))

    print(f"\n  Combined body: {n_panels} panels, {n_dof} DOFs "
          f"({len(bodies)} floats x 6)")
    print(f"  DOF order: {list(all_bodies.dofs)}")
    print(f"  Frequency range: {freq_range[0]:.3f} .. {freq_range[-1]:.3f} rad/s "
          f"({len(freq_range)} points)")
    print(f"  Wave directions: {np.degrees(wave_directions)} deg")
    print(f"  Water depth: {water_depth:.2f} m")
    print(f"  ~{n_problems} BEM problems; influence matrix is "
          f"{n_panels**2 * 16 / 1e9:.2f} GB per frequency")

    if n_jobs != 1:
        try:
            import joblib  # noqa: F401
        except ImportError:
            print("  WARNING: joblib not installed -- falling back to sequential solve.")
            print("           Install with: pip install joblib")
            n_jobs = 1

    if n_jobs == 1:
        print("\n  Solving BEM problems sequentially...")
    elif n_jobs == -1:
        import os as _os
        print(f"\n  Solving BEM problems in parallel (all {_os.cpu_count()} cores)...")
    else:
        print(f"\n  Solving BEM problems in parallel ({n_jobs} workers)...")

    test_matrix = xr.Dataset({
        "omega": freq_range,
        "wave_direction": wave_directions,
        "radiating_dof": list(all_bodies.dofs),
        "water_depth": [water_depth],
        "rho": [RHO],
    })

    solver = cpt.BEMSolver()
    t0 = time.time()
    dataset = solver.fill_dataset(test_matrix, all_bodies, n_jobs=n_jobs)
    elapsed = time.time() - t0
    print(f"  BEM solve completed in {elapsed:.1f} s")

    return dataset


def compute_radiation_irf(
    omega: np.ndarray,
    B: np.ndarray,
    t_end: float = 60.0,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radiation impulse response function K(t) from damping B(omega).

    K(t) = (2/pi) * integral_0^inf B(omega) * cos(omega*t) d_omega

    Parameters
    ----------
    omega : (n_freq,)
    B : (n_freq, ...) - radiation damping, frequency axis **first**

    Returns
    -------
    t : (n_t,) time vector
    K : (..., n_t) impulse response function (frequency axis collapsed)
    """
    t = np.arange(0, t_end + dt / 2, dt)
    n_t = len(t)

    trailing = B.shape[1:]
    K = np.zeros(trailing + (n_t,))

    d_omega = np.gradient(omega)
    extra = (slice(None),) + (np.newaxis,) * len(trailing)
    for k in range(n_t):
        w = (np.cos(omega * t[k]) * d_omega)[extra]
        K[..., k] = (2.0 / math.pi) * np.sum(B * w, axis=0)

    return t, K


def compute_excitation_irf(
    omega: np.ndarray,
    F_re: np.ndarray,
    F_im: np.ndarray,
    t_end: float = 60.0,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute excitation impulse response function f(t) from complex excitation.

    f(t) = (1/pi) * integral_0^inf [Re(F)*cos(wt) - Im(F)*sin(wt)] d_omega

    Parameters
    ----------
    omega : (n_freq,)
    F_re, F_im : (n_freq, ...) - frequency axis **first**

    Returns
    -------
    t : (n_t,)
    f : (..., n_t) - frequency axis collapsed
    """
    t = np.arange(-t_end, t_end + dt / 2, dt)
    n_t = len(t)

    trailing = F_re.shape[1:]
    f = np.zeros(trailing + (n_t,))

    d_omega = np.gradient(omega)
    extra = (slice(None),) + (np.newaxis,) * len(trailing)
    for k in range(n_t):
        c = (np.cos(omega * t[k]) * d_omega)[extra]
        s = (np.sin(omega * t[k]) * d_omega)[extra]
        f[..., k] = (1.0 / math.pi) * np.sum(F_re * c - F_im * s, axis=0)

    return t, f


def write_bemio_h5(
    output_path: Path,
    dataset: "xarray.Dataset",
    water_depth: float,
    scale: float = SCALE,
    body_hydrostatics: list[dict] | None = None,
    irf_t_end: float = 60.0,
    irf_dt: float = 0.05,
) -> None:
    """Convert the Capytaine Dataset to a 4-body BEMIO H5 for SEA-Stack.

    Body ordering follows MODEL_FLOATS, which is the order the meshes were joined
    in, so body1..body4 are bow, mid_port, mid_stbd, aft.

    SEA-Stack expects (non-dimensionalised):
        added_mass/inf_freq          -> A / rho                  [6 x 6*N]
        linear_restoring_stiffness   -> C / (rho*g)              [6 x 6]
        radiation RIRF K             -> K / rho                  [6 x 6*N x n_t]
        excitation mag               -> |F_exc| / (rho*g)        [6 x n_dir x n_freq]
        excitation phase             ->  angle(F_exc)            [6 x n_dir x n_freq]
        excitation IRF f             -> f / (rho*g)              [6 x n_dir x n_t]
    """
    specs = float_specs(scale)
    n_bodies = len(specs)

    rho = float(dataset.attrs.get("rho", RHO))
    g = G
    omega = dataset["omega"].values
    n_freq = len(omega)

    dof_names = list(dataset["radiating_dof"].values)
    n_dof_total = len(dof_names)
    dof_per_body = n_dof_total // n_bodies
    if n_dof_total != 6 * n_bodies:
        raise ValueError(
            f"expected {6*n_bodies} DOFs for {n_bodies} floats, got {n_dof_total}: "
            f"{dof_names}"
        )

    wave_dirs = dataset["wave_direction"].values
    n_dir = len(wave_dirs)

    added_mass_full = dataset["added_mass"].values            # (n_freq, n_dof, n_dof)
    rad_damping_full = dataset["radiation_damping"].values    # (n_freq, n_dof, n_dof)

    Fk = dataset["Froude_Krylov_force"].values                # (n_freq, n_dir, n_dof)
    Fd = dataset["diffraction_force"].values
    F_exc = Fk + Fd

    if "hydrostatic_stiffness" in dataset:
        C_full = dataset["hydrostatic_stiffness"].values
    else:
        C_full = np.zeros((n_dof_total, n_dof_total))

    print("  Computing radiation IRF...")
    rirf_t, rirf_K = compute_radiation_irf(omega, rad_damping_full,
                                           t_end=irf_t_end, dt=irf_dt)
    n_rirf_t = len(rirf_t)

    # Infinite-frequency added mass from the Ogilvie relation,
    #   A_inf = A(w) + (1/w) * integral_0^T K(t) sin(w t) dt,
    # which is constant in w when K is consistent with the BEM. The added mass at the
    # highest BEM frequency is NOT a safe stand-in: the damping is still large there
    # (surge/pitch), so A(w_max) can be off by up to 2x. Average over the band where the
    # relation is flat; above ~0.7 w_max the truncation of B(w) at w_max spoils it.
    band = (omega >= 0.5) & (omega <= 0.7 * omega[-1])
    est = np.array([added_mass_full[k]
                    + np.trapezoid(rirf_K * np.sin(omega[k] * rirf_t), rirf_t, axis=-1) / omega[k]
                    for k in np.flatnonzero(band)])
    A_inf = est.mean(axis=0)
    diag = np.arange(n_dof_total)
    spread = np.ptp(est[:, diag, diag], axis=0) / np.maximum(np.abs(A_inf[diag, diag]), 1e-9)
    print(f"  A_inf (Ogilvie, {band.sum()} frequencies in {omega[band][0]:.2f}-{omega[band][-1]:.2f} rad/s): "
          f"diagonal spread max {100 * spread.max():.1f} %, median {100 * np.median(spread):.1f} %")
    print(f"  (A at w_max would differ from it by up to "
          f"{100 * np.max(np.abs(added_mass_full[-1][diag, diag] - A_inf[diag, diag]) / np.maximum(np.abs(A_inf[diag, diag]), 1e-9)):.0f} % on the diagonal)")

    print("  Computing excitation IRF...")
    exc_irf_t, exc_irf_f = compute_excitation_irf(
        omega, np.real(F_exc), np.imag(F_exc), t_end=irf_t_end, dt=irf_dt)
    n_exc_t = len(exc_irf_t)

    # SEA-Stack's Init1D expects rank-2 datasets (n, 1) for all "1D" arrays,
    # and InitScalar expects (1, 1) for scalars. Match the standard BEMIO layout.
    def _col(arr):
        """Reshape a 1-D array to a column vector (n, 1) for BEMIO compatibility."""
        return np.asarray(arr).reshape(-1, 1)

    def _scalar(v):
        """Wrap a scalar as a (1, 1) array for BEMIO compatibility."""
        return np.array([[float(v)]])

    print(f"  Writing BEMIO H5 to {output_path}")
    with h5py.File(str(output_path), "w") as f:
        sp = f.create_group("simulation_parameters")
        sp.create_dataset("rho", data=_scalar(rho))
        sp.create_dataset("g", data=_scalar(g))
        if np.isinf(water_depth):
            sp.create_dataset("water_depth", data="infinite")
        else:
            sp.create_dataset("water_depth", data=_scalar(water_depth))
        sp.create_dataset("w", data=_col(omega))
        sp.create_dataset("wave_dir", data=_col(np.degrees(wave_dirs)))

        for b, spec in enumerate(specs):
            bg = f.create_group(f"body{b + 1}")

            i0 = b * dof_per_body
            i1 = i0 + dof_per_body

            props = bg.create_group("properties")
            props.create_dataset("name", data=spec.name)
            props.create_dataset("body_number", data=np.array([[b + 1]]))

            if body_hydrostatics and b < len(body_hydrostatics):
                bhs = body_hydrostatics[b]
                disp_vol = bhs["disp_vol"]
                cb = bhs["cb"]
                C_body = bhs["stiffness"] / (rho * g)
            else:
                disp_vol = spec.displaced_volume()
                cb = np.array([spec.x, spec.y, -spec.draught * 0.5])
                C_body = C_full[i0:i1, i0:i1] / (rho * g)

            cg = np.array([spec.x, spec.y,
                           MODEL_COG_Z.get(spec.name, 0.0) * scale])

            props.create_dataset("disp_vol", data=_scalar(disp_vol))
            props.create_dataset("cg", data=_col(cg))
            props.create_dataset("cb", data=_col(cb))

            hc = bg.create_group("hydro_coeffs")
            hc.create_dataset("linear_restoring_stiffness", data=C_body)

            # Full row block: this body's 6 DOFs against every DOF in the system,
            # which is where the float-to-float coupling lives.
            am = hc.create_group("added_mass")
            am.create_dataset("inf_freq", data=A_inf[i0:i1, :] / rho)

            rd = hc.create_group("radiation_damping")
            irf_group = rd.create_group("impulse_response_fun")
            irf_group.create_dataset("K", data=rirf_K[i0:i1, :, :] / rho)
            irf_group.create_dataset("t", data=_col(rirf_t))

            exc = hc.create_group("excitation")
            F_body = F_exc[:, :, i0:i1]                        # (n_freq, n_dir, 6)
            # BEMIO layout: (dof_per_body, n_dir, n_freq)
            exc.create_dataset("mag", data=np.transpose(np.abs(F_body) / (rho * g),
                                                        (2, 1, 0)))
            exc.create_dataset("phase", data=np.transpose(np.angle(F_body), (2, 1, 0)))

            # exc_irf_f: (n_dir, n_dof, n_t) -> BEMIO (dof_per_body, n_dir, n_t)
            f_body = exc_irf_f[:, i0:i1, :] / (rho * g)
            exc_irf_group = exc.create_group("impulse_response_fun")
            exc_irf_group.create_dataset("f", data=np.transpose(f_body, (1, 0, 2)))
            exc_irf_group.create_dataset("t", data=_col(exc_irf_t))

    print(f"  BEMIO H5 written: {output_path}")
    print(f"    Bodies: {n_bodies} ({', '.join(s.name for s in specs)})")
    print(f"    DOF/body: {dof_per_body}, total DOF: {n_dof_total}")
    print(f"    Frequencies: {n_freq}, Wave directions: {n_dir}")
    print(f"    RIRF time steps: {n_rirf_t}, Excitation IRF time steps: {n_exc_t}")


def report_coupling(dataset, scale: float = SCALE) -> None:
    """Report how strong the float-to-float coupling actually is.

    Compares each off-diagonal heave-heave added mass block against the diagonal,
    at the frequency where the coupling peaks.
    """
    specs = float_specs(scale)
    A = dataset["added_mass"].values            # (n_freq, n_dof, n_dof)
    omega = dataset["omega"].values
    heave = [6 * i + 2 for i in range(len(specs))]

    print("\n  Heave-heave added mass coupling, |A_ij| / sqrt(A_ii*A_jj):")
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            denom = np.sqrt(np.abs(A[:, heave[i], heave[i]] * A[:, heave[j], heave[j]]))
            ratio = np.abs(A[:, heave[i], heave[j]]) / np.where(denom > 0, denom, np.nan)
            if not np.isfinite(ratio).any():
                print(f"    {specs[i].name:9s}-{specs[j].name:9s} no finite data")
                continue
            k = int(np.nanargmax(ratio))
            print(f"    {specs[i].name:9s}-{specs[j].name:9s} "
                  f"peak {ratio[k]*100:5.1f} %  at omega={omega[k]:.2f} rad/s "
                  f"(T={2*math.pi/omega[k]:.1f} s)")


def plot_results(dataset, scale: float = SCALE, save_path: Path | None = None):
    """Plot the headline hydrodynamic coefficients from the BEM solve.

    Draws, per float, the diagonal heave added mass and radiation damping plus
    the heave excitation-force magnitude, all against frequency. Returns the
    Matplotlib figure. Saves a PNG when ``save_path`` is given.
    """
    import matplotlib.pyplot as plt

    specs = float_specs(scale)
    omega = dataset["omega"].values
    heave = [6 * i + 2 for i in range(len(specs))]

    A = dataset["added_mass"].values            # (n_freq, n_dof, n_dof)
    B = dataset["radiation_damping"].values     # (n_freq, n_dof, n_dof)
    F_exc = (dataset["Froude_Krylov_force"].values
             + dataset["diffraction_force"].values)   # (n_freq, n_dir, n_dof)
    exc_heave = np.abs(F_exc[:, 0, :])          # first heading

    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, spec in enumerate(specs):
        k = heave[i]
        c = colors[i % len(colors)]
        axes[0].plot(omega, A[:, k, k], color=c, label=spec.name)
        axes[1].plot(omega, B[:, k, k], color=c, label=spec.name)
        axes[2].plot(omega, exc_heave[:, k], color=c, label=spec.name)

    axes[0].set_title("Heave added mass  A33")
    axes[0].set_ylabel("A33 [kg]")
    axes[1].set_title("Heave radiation damping  B33")
    axes[1].set_ylabel("B33 [N*s/m]")
    axes[2].set_title("Heave excitation |F3|  (heading "
                      f"{np.degrees(dataset['wave_direction'].values[0]):.0f} deg)")
    axes[2].set_ylabel("|F3| [N/m]")
    for ax in axes:
        ax.set_xlabel("omega [rad/s]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"M4 1-2-1 hydrodynamic coefficients  (lambda = {scale:g})")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=130)
        print(f"  Coefficient plot saved: {save_path}")
    return fig


def _plot_mesh_matplotlib(bodies: list[cpt.FloatingBody], title: str = "M4 mesh") -> None:
    """Render one or more Capytaine bodies with matplotlib (no VTK needed)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 7))
    ax = fig.add_subplot(111, projection="3d")

    colors = plt.cm.tab10.colors
    for idx, body in enumerate(bodies):
        verts = body.mesh.vertices
        polys = [[verts[vi] for vi in face if vi < len(verts)]
                 for face in body.mesh.faces]
        ax.add_collection3d(Poly3DCollection(
            [p for p in polys if len(p) >= 3],
            alpha=0.6, facecolor=colors[idx % len(colors)],
            edgecolor=(0.2, 0.2, 0.2, 0.3), linewidth=0.3,
        ))

    all_verts = np.vstack([b.mesh.vertices for b in bodies])
    margin = 0.1 * (all_verts[:, 0].max() - all_verts[:, 0].min())
    x_min, x_max = all_verts[:, 0].min() - margin, all_verts[:, 0].max() + margin
    y_min, y_max = all_verts[:, 1].min() - margin, all_verts[:, 1].max() + margin
    z_min, z_max = all_verts[:, 2].min() - margin, all_verts[:, 2].max() + margin

    wp = Poly3DCollection(
        [[(x_min, y_min, 0), (x_max, y_min, 0), (x_max, y_max, 0), (x_min, y_max, 0)]],
        alpha=0.10, facecolor="cyan", edgecolor="steelblue", linewidth=0.5,
    )
    ax.add_collection3d(wp)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_xlabel("X [m]  (+ toward bow)")
    ax.set_ylabel("Y [m]  (+ to port)")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    try:
        ax.set_aspect("equal")
    except NotImplementedError:
        pass
    plt.tight_layout()
    plt.show()


def show_meshes(bodies: list[cpt.FloatingBody], show_individual: bool = False) -> None:
    """Display the wetted meshes interactively."""
    if show_individual:
        for body in bodies:
            print(f"  Showing {body.name} ({body.mesh.nb_faces} panels) ...")
            _plot_mesh_matplotlib([body], title=f"M4 - {body.name}")

    total_panels = sum(b.mesh.nb_faces for b in bodies)
    print(f"\n  Showing combined M4 system ({total_panels} wetted panels, "
          f"{6 * len(bodies)} DOFs) ...")
    _plot_mesh_matplotlib(
        bodies, title=f"M4 1-2-1 ({total_panels} panels, {6*len(bodies)} DOFs)")


def _save_nc(dataset, nc_path: Path) -> None:
    """Save the Capytaine xarray Dataset to NetCDF so the BEM solve can be reused."""
    from capytaine.io.xarray import separate_complex_values
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    ds = separate_complex_values(dataset)
    for coord in ("radiating_dof", "influenced_dof"):
        if coord in ds.coords and hasattr(ds[coord].dtype, "categories"):
            ds[coord] = ds[coord].astype(str)
    ds.to_netcdf(
        str(nc_path),
        encoding={"radiating_dof": {"dtype": "U"}, "influenced_dof": {"dtype": "U"}},
    )
    print(f"  Capytaine NetCDF saved: {nc_path}")


def _load_nc(nc_path: Path):
    """Reload a previously saved Capytaine NetCDF dataset."""
    import xarray as xr
    from capytaine.io.xarray import merge_complex_values
    print(f"  Loading dataset from {nc_path} ...")
    return merge_complex_values(xr.open_dataset(str(nc_path)))


def write_visual_objs(script_dir: Path, scale: float = SCALE) -> None:
    """Copy geometry/*.obj to geometry_newcog/ with each float moved so that its origin
    is its COG: the SEA-Stack body reference frame is the COG, and the visualization
    mesh is placed at that frame."""
    src, dst = script_dir / "geometry", script_dir / "geometry_newcog"
    dst.mkdir(exist_ok=True)
    for spec in float_specs(scale):
        dz = MODEL_COG_Z.get(spec.name, 0.0) * scale
        lines = []
        for ln in (src / f"{spec.name}.obj").read_text().splitlines():
            if ln.startswith("v "):
                x, y, z = (float(t) for t in ln.split()[1:4])
                ln = f"v {x:.6f} {y:.6f} {z - dz:.6f}"
            lines.append(ln)
        (dst / f"{spec.name}.obj").write_text("\n".join(lines) + "\n")
    print(f"  Wrote COG-referenced visualization meshes to {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Capytaine BEM for the M4 1-2-1 WEC")
    ap.add_argument("--quick", action="store_true",
                    help="Reduced resolution for quick testing (fewer frequencies)")
    ap.add_argument("--n-freq", type=int, default=None,
                    help="Number of frequency points (default: 150, quick: 25)")
    ap.add_argument("--freq-min", type=float, default=0.2,
                    help="Minimum angular frequency [rad/s]. Bounded below by the "
                         "finite-depth Green function (kh >= 0.1).")
    ap.add_argument("--freq-max", type=float, default=3.0,
                    help="Maximum angular frequency [rad/s]. The first irregular "
                         "frequency is near 4.9 rad/s, so stay below it or add lids.")
    ap.add_argument("--scale", type=float, default=SCALE,
                    help=f"Froude scale the meshes were written at (default: {SCALE:g})")
    ap.add_argument("--irf-t-end", type=float, default=60.0,
                    help="IRF time range [s]")
    ap.add_argument("--irf-dt", type=float, default=0.05,
                    help="IRF time step [s]")
    ap.add_argument("--output", type=Path, default=None,
                    help="Output H5 file path")
    ap.add_argument("--meshes-dir", type=Path, default=None,
                    help="Directory containing .nemoh meshes")
    ap.add_argument("--jobs", "-j", type=int, default=-1,
                    help="Parallel workers for BEM solve (-1 = all cores, 1 = sequential). "
                         "Requires: pip install joblib")
    ap.add_argument("--show", action="store_true",
                    help="Show the assembled 4-body mesh and exit (no BEM solve)")
    ap.add_argument("--show-each", action="store_true",
                    help="Show each float mesh individually, then the combined system")
    ap.add_argument("--plot", action="store_true",
                    help="After the solve, plot the hydrodynamic coefficients "
                         "(added mass, damping, excitation) and save a PNG")
    ap.add_argument("--headings-deg", type=str, default="0",
                    help="Comma-separated incident wave headings [deg], e.g. '0,15,30'. "
                         "Needed for directional (spread) seas; stored ascending in [0, 360).")
    ap.add_argument("--from-nc", type=Path, default=None,
                    help="Skip BEM solve; load a previously saved .nc file and re-run "
                         "post-processing (IRFs + H5 export) only")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    meshes_dir = args.meshes_dir or script_dir / "meshes"
    output = args.output or script_dir / "hydroData" / "m4_newcog.h5"
    output.parent.mkdir(parents=True, exist_ok=True)
    nc_path = output.with_name(f"{output.stem}_capytaine.nc")

    water_depth = MODEL_WATER_DEPTH * args.scale

    print("=" * 60)
    print(f"M4 1-2-1 BEM Analysis  (lambda = {args.scale:g})")
    print("=" * 60)

    # Always load meshes (needed for hydrostatics even with --from-nc)
    print("\nLoading meshes...")
    bodies = load_bodies(meshes_dir, scale=args.scale)
    write_visual_objs(script_dir, args.scale)

    if args.show or args.show_each:
        show_meshes(bodies, show_individual=args.show_each)
        return

    print("\nComputing hydrostatics from meshes...")
    body_hydrostatics = compute_body_hydrostatics(bodies)

    if args.from_nc:
        dataset = _load_nc(args.from_nc)
    else:
        n_freq = args.n_freq
        if n_freq is None:
            n_freq = 25 if args.quick else 150

        omega_floor = min_usable_omega(water_depth)
        if args.freq_min < omega_floor:
            print(f"\n  WARNING: --freq-min {args.freq_min:.3f} rad/s is below the "
                  f"{omega_floor:.3f} rad/s floor set by kh >= {KH_MIN:g} at "
                  f"{water_depth:.1f} m depth.")
            print("           Those frequencies will fail and be dropped.")

        freq_range = np.linspace(args.freq_min, args.freq_max, n_freq)
        wave_directions = np.radians(sorted({float(h) % 360.0
                                              for h in args.headings_deg.split(",") if h.strip()}))

        print("\nRunning BEM...")
        dataset = solve_bem(bodies, freq_range, wave_directions,
                            water_depth=water_depth, n_jobs=args.jobs)

        print("\nSaving Capytaine NetCDF (checkpoint)...")
        try:
            _save_nc(dataset, nc_path)
        except Exception as e:
            print(f"  WARNING: NetCDF export failed: {e}")

    dataset = drop_failed_frequencies(dataset)

    report_coupling(dataset, scale=args.scale)

    print("\nPost-processing and writing H5...")
    write_bemio_h5(output, dataset, water_depth=water_depth, scale=args.scale,
                   body_hydrostatics=body_hydrostatics,
                   irf_t_end=args.irf_t_end, irf_dt=args.irf_dt)

    if args.plot:
        print("\nPlotting hydrodynamic coefficients...")
        import matplotlib.pyplot as plt
        plot_results(dataset, scale=args.scale,
                     save_path=output.with_name(f"{output.stem}_coeffs.png"))
        plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()
