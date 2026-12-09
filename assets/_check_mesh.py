import capytaine as cpt

expected = {"bow": 5.525, "mid_port": 8.292, "mid_stbd": 8.292, "aft": 16.429}

print(f"{'float':9} {'mesh V_sub':>11} {'analytic':>9} {'err %':>7} {'keel z':>8} {'deck z':>7}")
total = 0.0
for name, v_ref in expected.items():
    mesh = cpt.load_mesh(f"meshes/{name}.nemoh", file_format="nemoh")
    zs = mesh.vertices[:, 2]
    wet = mesh.immersed_part()
    total += wet.volume
    err = 100.0 * (wet.volume - v_ref) / v_ref
    print(f"{name:9} {wet.volume:11.3f} {v_ref:9.3f} {err:7.2f} {zs.min():8.3f} {zs.max():7.3f}")

print(f"\ntotal immersed volume = {total:.3f} m3  ->  {1025*total:.0f} kg at rho=1025")
