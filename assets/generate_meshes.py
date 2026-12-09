"""Generate M4 (1-2-1 wave energy converter) panel meshes for BEM and visualisation.

Geometry source
---------------
EWTEC 2023, "Basin testing of the 1-2-1 M4 wave energy converter". Dimensions are
stored at MODEL scale, which is the scale the paper reports in detail; the
prototype follows by Froude scaling with SCALE = 15.

Froude scaling (lambda = prototype / model):
    length  x lambda        area   x lambda^2      volume x lambda^3
    time    x sqrt(lambda)  mass   x lambda^3 * (rho_proto / rho_model)

Float shape
-----------
Each of the four floats is a vertical circular cylinder with a hemispherical keel.
The hemisphere radius equals the float radius, so the bottom R of the draught is
curved and everything above it is a straight cylinder up to the deck.

Coordinate frame
----------------
    origin = on the mid-float (hinge) axis, at the still water line
    +x     = toward the bow float
    +y     = to port
    +z     = up, z = 0 is the SWL

This matches the paper's CoG table, which places the forward arm at x = +0.230 m
and the aft arm at x = -0.497 m -- both measured from the mid-float axis.

Writes one Nemoh mesh per float in the global frame (ready for a 4-body BEM solve)
and one OBJ per float in its own body frame (for the Chrono visual model).

Usage:
    python generate_meshes.py                 # prototype scale (x15), with plot
    python generate_meshes.py --model         # basin model scale (x1)
    python generate_meshes.py --no-plot
    python generate_meshes.py --scale 10 --n-theta 48
    python generate_meshes.py --help
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------------------------------------------------------------------------
# Model-scale geometry -- the single place to edit when the design iterates
# ---------------------------------------------------------------------------

SCALE = 15.0            # prototype / model
RHO = 1025.0            # kg/m^3, seawater at prototype scale

MODEL_FREEBOARD = 0.066     # m, SWL to top of the cylindrical section
MODEL_WATER_DEPTH = 0.80    # m
MODEL_MASS = 11.4           # kg, whole device
MODEL_BOW_TO_MID = 0.887    # m, longitudinal
MODEL_MID_TO_AFT = 0.533    # m, longitudinal
MODEL_MID_SEP = 0.467       # m, lateral spacing between the two mid floats


@dataclass(frozen=True)
class FloatSpec:
    """One float. Lengths are metres at whatever scale the instance holds."""
    name: str
    diameter: float
    draught: float      # keel to SWL
    freeboard: float    # SWL to deck
    x: float
    y: float

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    def scaled(self, lam: float) -> "FloatSpec":
        return replace(
            self,
            diameter=self.diameter * lam,
            draught=self.draught * lam,
            freeboard=self.freeboard * lam,
            x=self.x * lam,
            y=self.y * lam,
        )

    def displaced_volume(self) -> float:
        """Hemispherical keel plus the cylinder between the shoulder and the SWL."""
        r = self.radius
        return (2.0 / 3.0) * math.pi * r ** 3 + math.pi * r ** 2 * (self.draught - r)

    def waterplane_area(self) -> float:
        return math.pi * self.radius ** 2


# 1-2-1 layout: one bow float, two mid floats abreast, one aft float.
MODEL_FLOATS: list[FloatSpec] = [
    FloatSpec("bow",      0.133, 0.140, MODEL_FREEBOARD, +MODEL_BOW_TO_MID, 0.0),
    FloatSpec("mid_port", 0.167, 0.140, MODEL_FREEBOARD, 0.0, +MODEL_MID_SEP / 2.0),
    FloatSpec("mid_stbd", 0.167, 0.140, MODEL_FREEBOARD, 0.0, -MODEL_MID_SEP / 2.0),
    FloatSpec("aft",      0.233, 0.153, MODEL_FREEBOARD, -MODEL_MID_TO_AFT, 0.0),
]

# Mesh resolution
N_Z = 36             # stations from keel to deck
N_THETA = 32         # panels around the circumference
HEMI_FRACTION = 0.5  # share of the z stations spent on the curved keel


# ---------------------------------------------------------------------------
# Mesh construction
# ---------------------------------------------------------------------------

def make_float_profile(
    radius: float,
    draught: float,
    freeboard: float,
    n_z: int = N_Z,
    hemi_fraction: float = HEMI_FRACTION,
) -> list[tuple[float, float]]:
    """Return (z, r) stations from keel to deck, z = 0 at the SWL.

    The keel is a hemisphere of the float radius, so the shoulder where it meets
    the straight cylinder sits at z = -(draught - radius).
    """
    if draught < radius:
        raise ValueError(
            f"draught {draught:.4f} m is shallower than the hemispherical keel "
            f"(radius {radius:.4f} m); the float never reaches its full beam"
        )

    z_shoulder = -draught + radius
    n_hemi = max(int(hemi_fraction * n_z), 2)
    n_cyl = max(n_z - n_hemi, 2)

    z_coords: list[float] = []

    # Curved keel, swept by polar angle so panels stay well shaped near the apex
    for i in range(n_hemi + 1):
        phi = (math.pi / 2.0) * i / n_hemi
        z_coords.append(z_shoulder - radius * math.cos(phi))

    # Straight sides, from the shoulder up to the deck
    for i in range(1, n_cyl + 1):
        z_coords.append(z_shoulder + (freeboard - z_shoulder) * i / n_cyl)

    # Capytaine clips at z = 0, so put a station exactly on the waterline
    z_coords.append(0.0)
    z_coords = sorted(set(z_coords))

    profile: list[tuple[float, float]] = []
    for z in z_coords:
        if z < z_shoulder:
            dz = z_shoulder - z
            r = math.sqrt(max(radius ** 2 - dz ** 2, 0.0))
        else:
            r = radius
        profile.append((z, r))
    return profile


def revolve_profile(
    profile: list[tuple[float, float]],
    n_theta: int,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    """Revolve a (z, r) profile about the z-axis into quad panels."""
    theta_vals = [2.0 * math.pi * j / n_theta for j in range(n_theta)]

    vertices: list[tuple[float, float, float]] = []
    for z, r in profile:
        for th in theta_vals:
            vertices.append((r * math.cos(th), r * math.sin(th), z))

    quads: list[tuple[int, int, int, int]] = []
    for i in range(len(profile) - 1):
        for j in range(n_theta):
            j_next = (j + 1) % n_theta
            quads.append((
                i * n_theta + j,
                i * n_theta + j_next,
                (i + 1) * n_theta + j_next,
                (i + 1) * n_theta + j,
            ))
    return vertices, quads


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def write_nemoh(
    path: Path,
    vertices: list[tuple[float, float, float]],
    quads: list[tuple[int, int, int, int]],
) -> None:
    """Write a mesh in Nemoh format.

    Format:
        Line 1: <n_vertices> <n_panels>
        Vertex block: <1-based-id> <x> <y> <z>
        Vertex terminator: 0  0.0  0.0  0.0
        Panel block: <v1> <v2> <v3> <v4>  (1-based)
        Panel terminator: 0  0  0  0
    """
    with open(path, "w") as f:
        f.write(f"     {len(vertices)}     {len(quads)}\n")
        for i, (x, y, z) in enumerate(vertices):
            f.write(f"     {i+1}      {x:16.6f}      {y:16.6f}      {z:16.6f}\n")
        f.write("     0       0.000000       0.000000       0.000000\n")
        for v0, v1, v2, v3 in quads:
            f.write(f"     {v0+1}     {v1+1}     {v2+1}     {v3+1}\n")
        f.write("     0     0     0     0\n")


def write_obj(
    path: Path,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
    header: str = "M4 float mesh",
) -> None:
    """Write a Wavefront OBJ file. Faces may be triangles or quads."""
    with open(path, "w") as f:
        f.write(f"# {header}\n")
        for x, y, z in vertices:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for face in faces:
            f.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def make_deck_lid(
    n_verts: int,
    freeboard: float,
    n_theta: int,
) -> tuple[tuple[float, float, float], list[tuple[int, int, int]]]:
    """Close the open top deck with a triangle fan.

    The revolved hull leaves the deck (top ring, the last ``n_theta`` vertices at
    z = freeboard) open. This adds one centre vertex on the axis at the deck and a
    fan of triangles to it, so the float reads as a capped can in the viewer. It is
    written to the OBJ only; the Nemoh/BEM mesh stays open (the deck is above the
    waterline and is clipped by Capytaine, so it has no hydrodynamic effect).
    """
    center_idx = n_verts
    center_vertex = (0.0, 0.0, freeboard)
    ring0 = n_verts - n_theta
    faces = [
        (ring0 + j, ring0 + (j + 1) % n_theta, center_idx)
        for j in range(n_theta)
    ]
    return center_vertex, faces


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_assembly(bodies, title: str) -> None:
    """Draw every float in the global frame with the still water plane."""
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection="3d")
    colors = {"bow": "#1f77b4", "mid_port": "#2ca02c",
              "mid_stbd": "#2ca02c", "aft": "#d62728"}

    all_pts = []
    for spec, verts, quads in bodies:
        v = np.asarray(verts)
        all_pts.append(v)
        faces = [[v[i] for i in q] for q in quads]
        ax.add_collection3d(Poly3DCollection(
            faces, facecolor=colors.get(spec.name, "#777777"),
            edgecolor="k", linewidths=0.15, alpha=0.85))
        ax.text(spec.x, spec.y, spec.freeboard * 1.8, spec.name,
                fontsize=9, ha="center")

    pts = np.vstack(all_pts)

    pad = 0.15 * (pts[:, 0].max() - pts[:, 0].min())
    xs = np.linspace(pts[:, 0].min() - pad, pts[:, 0].max() + pad, 2)
    ys = np.linspace(pts[:, 1].min() - pad, pts[:, 1].max() + pad, 2)
    xx, yy = np.meshgrid(xs, ys)
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="#4da6ff", alpha=0.18)

    ax.set_xlabel("x [m]  (+ toward bow)")
    ax.set_ylabel("y [m]  (+ to port)")
    ax.set_zlabel("z [m]  (0 = SWL)")
    ax.set_title(title)

    span = max(pts[:, i].max() - pts[:, i].min() for i in range(3)) / 2.0
    mids = [(pts[:, i].max() + pts[:, i].min()) * 0.5 for i in range(3)]
    ax.set_xlim(mids[0] - span, mids[0] + span)
    ax.set_ylim(mids[1] - span, mids[1] + span)
    ax.set_zlim(mids[2] - span, mids[2] + span)
    ax.view_init(elev=22, azim=-125)
    plt.tight_layout()


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate(
    scale: float = SCALE,
    floats: list[FloatSpec] | None = None,
    n_z: int = N_Z,
    n_theta: int = N_THETA,
    rho: float = RHO,
    output_dir: Path | None = None,
    plot: bool = True,
) -> None:
    """Write one Nemoh + one OBJ per float at the requested scale."""
    specs = [s.scaled(scale) for s in (floats or MODEL_FLOATS)]

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent
    meshes_dir = output_dir / "meshes"
    geom_dir = output_dir / "geometry"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    geom_dir.mkdir(parents=True, exist_ok=True)

    built = []
    for spec in specs:
        profile = make_float_profile(spec.radius, spec.draught, spec.freeboard, n_z)
        verts_local, quads = revolve_profile(profile, n_theta)

        # Nemoh: global frame, SWL at z = 0, so the BEM sees the real 1-2-1 layout.
        # Left open at the deck -- Capytaine clips at z = 0 so a lid would be dropped.
        verts_global = [(x + spec.x, y + spec.y, z) for x, y, z in verts_local]
        write_nemoh(meshes_dir / f"{spec.name}.nemoh", verts_global, quads)

        # OBJ: body frame, origin on the float axis at the SWL. Close the top deck
        # with a lid so the float reads as a capped can in the viewer (visual only).
        lid_center, lid_faces = make_deck_lid(len(verts_local), spec.freeboard, n_theta)
        obj_verts = verts_local + [lid_center]
        obj_faces = list(quads) + lid_faces
        write_obj(geom_dir / f"{spec.name}.obj", obj_verts, obj_faces,
                  header=f"M4 {spec.name} float (capped deck)")

        print(f"  {spec.name:9s} -> {spec.name}.nemoh / {spec.name}.obj  "
              f"({len(verts_global)} verts, {len(quads)} panels)")
        built.append((spec, verts_global, quads))

    print(f"\n--- Layout (lambda = {scale:g}) ---")
    print(f"  {'float':9s} {'D [m]':>8} {'T [m]':>8} {'x [m]':>9} {'y [m]':>9}")
    for spec in specs:
        print(f"  {spec.name:9s} {spec.diameter:8.3f} {spec.draught:8.3f} "
              f"{spec.x:9.3f} {spec.y:9.3f}")
    bow = next(s for s in specs if s.name == "bow")
    aft = next(s for s in specs if s.name == "aft")
    print(f"  bow->aft span:      {bow.x - aft.x:.3f} m")
    print(f"  mid float spacing:  {MODEL_MID_SEP * scale:.3f} m")
    print(f"  water depth:        {MODEL_WATER_DEPTH * scale:.3f} m")
    print(f"  mesh resolution:    {n_z} x {n_theta} per float, "
          f"{sum(len(q) for _, _, q in built)} panels total")

    print(f"\n--- Hydrostatics at rho = {rho:.0f} kg/m^3 ---")
    print(f"  {'float':9s} {'V [m^3]':>10} {'A_wp [m^2]':>11} {'disp [kg]':>11}")
    v_total = 0.0
    a_total = 0.0
    for spec in specs:
        v = spec.displaced_volume()
        a = spec.waterplane_area()
        v_total += v
        a_total += a
        print(f"  {spec.name:9s} {v:10.3f} {a:11.3f} {rho*v:11.1f}")
    print(f"  {'TOTAL':9s} {v_total:10.3f} {a_total:11.3f} {rho*v_total:11.1f}")

    mass_target = MODEL_MASS * scale ** 3
    print(f"\n  Froude-scaled mass (model {MODEL_MASS:g} kg x {scale:g}^3): "
          f"{mass_target:10.1f} kg")
    print(f"  Displaced mass at rho = {rho:.0f}:{'':20s}{rho*v_total:10.1f} kg")
    print(f"  Imbalance: {100.0*(rho*v_total - mass_target)/mass_target:+.2f} % of "
          f"the scaled mass")
    print(f"  The basin model floated in fresh water; the same hull displaces "
          f"{1000.0*v_total:.1f} kg at rho = 1000.")

    if plot:
        plot_assembly(built, f"M4 1-2-1 layout  (lambda = {scale:g})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate M4 1-2-1 float meshes")
    ap.add_argument("--scale", type=float, default=SCALE,
                    help=f"Froude length scale, prototype/model (default: {SCALE:g})")
    ap.add_argument("--model", action="store_true",
                    help="Generate at basin model scale (equivalent to --scale 1)")
    ap.add_argument("--n-z", type=int, default=N_Z,
                    help=f"Stations from keel to deck (default: {N_Z})")
    ap.add_argument("--n-theta", type=int, default=N_THETA,
                    help=f"Panels around the circumference (default: {N_THETA})")
    ap.add_argument("--rho", type=float, default=RHO,
                    help=f"Water density for the hydrostatics summary (default: {RHO:g})")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--no-plot", action="store_true",
                    help="Write the meshes without showing the plot")
    args = ap.parse_args()

    scale = 1.0 if args.model else args.scale

    print(f"Generating M4 meshes at lambda = {scale:g}...\n")
    generate(
        scale=scale,
        n_z=args.n_z,
        n_theta=args.n_theta,
        rho=args.rho,
        output_dir=args.output_dir,
        plot=not args.no_plot,
    )
    print("\nDone.")
    if not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()
