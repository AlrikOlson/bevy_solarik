"""Reference irradiance on a table under sunlight focused by a glass lens or ball.

Run with a Python that has NumPy, for example Blender's bundled interpreter:

    /Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 \
        tools/reference-capture/validation/caustic_lens.py

Reads caustic_cases.json and writes caustic_reference.json next to it. The
tracer intersects the exact shapes: a sphere, or a biconvex lens built as the
intersection of two balls and a cylinder. Rays start on a disk perpendicular
to the sun direction, with directions spread uniformly over the sun's solid
angle. At each glass surface a ray reflects with the unpolarized Fresnel
probability and otherwise refracts; inside the glass its power decays with the
case's attenuation. A ray that reaches the table after it has met the glass
adds its power to a grid of square bins. Rays that never meet the glass are
direct sunlight and are not counted.

Irradiance is in units of the open table's irradiance E0 * sin(elevation).
Results per case, over the measured window:
- power_m2: the counted irradiance integrated over the window, in m^2.
- centroid_m: the irradiance centroid on the table, (x, z).
- r50_m: radius of the disk around the centroid that holds half of power_m2.
- chromaticity_uv: CIE 1976 u'v' of the counted power.
- profile: mean luminance in 1 mm rings around the centroid, from 0 to the
  window's half width.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPS = 1e-7


def sun_frame(sun):
    e, a = np.radians(sun["elevation_degrees"]), np.radians(sun["azimuth_degrees"])
    s = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    helper = np.array([1.0, 0.0, 0.0]) if abs(s[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(helper, s)
    u /= np.linalg.norm(u)
    v = np.cross(s, u)
    return s, u, v


def sphere_interval(o, d, center, radius):
    """Entry and exit distances and outward normals; nan where the ray misses."""
    oc = o - center
    b = np.einsum("ij,ij->i", oc, d)
    c = np.einsum("ij,ij->i", oc, oc) - radius * radius
    disc = b * b - c
    root = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    return -b - root, -b + root, lambda p: (p - center) / radius


def cylinder_interval(o, d, center, axis, radius):
    oc = o - center
    dp = d - np.outer(np.einsum("ij,j->i", d, axis), axis)
    op = oc - np.outer(np.einsum("ij,j->i", oc, axis), axis)
    a = np.einsum("ij,ij->i", dp, dp)
    b = np.einsum("ij,ij->i", op, dp)
    c = np.einsum("ij,ij->i", op, op) - radius * radius
    parallel = a < 1e-14
    a_safe = np.where(parallel, 1.0, a)
    disc = b * b - a_safe * c
    root = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    t0 = (-b - root) / a_safe
    t1 = (-b + root) / a_safe
    inside = c <= 0.0
    t0 = np.where(parallel, np.where(inside, -np.inf, np.nan), t0)
    t1 = np.where(parallel, np.where(inside, np.inf, np.nan), t1)

    def normal(p):
        q = p - center
        q = q - np.outer(np.einsum("ij,j->i", q, axis), axis)
        return q / np.linalg.norm(q, axis=1, keepdims=True)

    return t0, t1, normal


class Body:
    def __init__(self, spec, center, axis):
        self.ior = spec["ior"]
        color = np.array(spec.get("attenuation_color", [1.0, 1.0, 1.0]))
        distance = spec.get("attenuation_distance_m", np.inf)
        self.sigma = -np.log(color) / distance
        if spec["shape"] == "sphere":
            r = spec["radius_m"]
            self.parts = [lambda o, d: sphere_interval(o, d, center, r)]
            self.extent = r
        else:
            a, rc, edge = spec["aperture_radius_m"], spec["curvature_radius_m"], spec["edge_thickness_m"]
            sag = rc - np.sqrt(rc * rc - a * a)
            half = 0.5 * edge + sag
            front = center + (half - rc) * axis
            back = center - (half - rc) * axis
            self.parts = [
                lambda o, d: sphere_interval(o, d, front, rc),
                lambda o, d: sphere_interval(o, d, back, rc),
                lambda o, d: cylinder_interval(o, d, center, axis, a),
            ]
            self.extent = np.hypot(a, half)
            self.center_thickness = 2.0 * half

    def interval(self, o, d):
        """Entry and exit distance of the convex solid and the index of the part at each."""
        t0s, t1s, normals = zip(*(part(o, d) for part in self.parts))
        t0 = np.stack(t0s)
        t1 = np.stack(t1s)
        miss = np.isnan(t0).any(axis=0)
        t0 = np.where(np.isnan(t0), -np.inf, t0)
        t1 = np.where(np.isnan(t1), np.inf, t1)
        enter_part = np.argmax(t0, axis=0)
        exit_part = np.argmin(t1, axis=0)
        enter = np.max(t0, axis=0)
        leave = np.min(t1, axis=0)
        miss |= enter >= leave
        return enter, leave, enter_part, exit_part, miss, normals


def outward_normals(normals, part, p):
    n = np.zeros_like(p)
    for k, f in enumerate(normals):
        sel = part == k
        if sel.any():
            n[sel] = f(p[sel])
    return n


def fresnel(cos_i, eta):
    """Unpolarized reflectance for a ray leaving a medium where eta = n_from / n_to."""
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    tir = sin2_t >= 1.0
    cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, 1.0))
    rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    return np.where(tir, 1.0, 0.5 * (rs * rs + rp * rp)), cos_t


def trace(case, body_spec, cases, rng, rays, chunk=1 << 20):
    sun = cases["sun"]
    s, u, v = sun_frame(sun)
    center = case["distance_m"] * s
    body = Body(body_spec, center, s)
    launch_radius = body.extent + 0.01
    half = cases["measure"]["half_window_m"]
    bin_m = cases["measure"]["bin_m"]
    n_bins = int(round(2 * half / bin_m))
    grid = np.zeros((n_bins, n_bins, 3))
    power_per_ray = np.pi * launch_radius ** 2 / rays  # in units of E0
    cos_max = np.cos(0.5 * sun["angular_diameter_rad"])
    for start in range(0, rays, chunk):
        n = min(chunk, rays - start)
        r = launch_radius * np.sqrt(rng.random(n))
        phi = 2 * np.pi * rng.random(n)
        origin = center + 1.0 * s + np.outer(r * np.cos(phi), u) + np.outer(r * np.sin(phi), v)
        cos_t = 1.0 - rng.random(n) * (1.0 - cos_max)
        sin_t = np.sqrt(1.0 - cos_t * cos_t)
        psi = 2 * np.pi * rng.random(n)
        to_light = np.outer(cos_t, s) + np.outer(sin_t * np.cos(psi), u) + np.outer(sin_t * np.sin(psi), v)
        o, d = origin, -to_light
        power = np.full((n, 3), power_per_ray)
        inside = np.zeros(n, dtype=bool)
        touched = np.zeros(n, dtype=bool)
        alive = np.ones(n, dtype=bool)
        for _ in range(16):
            idx = np.nonzero(alive)[0]
            if idx.size == 0:
                break
            oo, dd = o[idx], d[idx]
            enter, leave, enter_part, exit_part, miss, normals = body.interval(oo, dd)
            ins = inside[idx]
            t_body = np.where(ins, leave, np.where(enter > EPS, enter, np.nan))
            t_body = np.where(miss & ~ins, np.nan, t_body)
            t_body = np.where(t_body > EPS, t_body, np.nan)
            t_table = np.where(dd[:, 1] < 0.0, -oo[:, 1] / np.where(dd[:, 1] < 0.0, dd[:, 1], -1.0), np.nan)
            to_table = ~ins & (np.isnan(t_body) | (t_table < t_body)) & ~np.isnan(t_table)
            # Deposit on the table.
            k = idx[to_table]
            p = oo[to_table] + dd[to_table] * t_table[to_table, None]
            ix = np.floor((p[:, 0] + half) / bin_m).astype(int)
            iz = np.floor((p[:, 2] + half) / bin_m).astype(int)
            ok = (ix >= 0) & (ix < n_bins) & (iz >= 0) & (iz < n_bins) & touched[k]
            for ch in range(3):
                np.add.at(grid[:, :, ch], (iz[ok], ix[ok]), power[k[ok], ch])
            alive[k] = False
            gone = ~ins & np.isnan(t_body) & np.isnan(t_table)
            alive[idx[gone]] = False
            hit = ~to_table & ~gone & ~np.isnan(t_body)
            k = idx[hit]
            if k.size == 0:
                continue
            t = t_body[hit]
            p = oo[hit] + dd[hit] * t[:, None]
            part = np.where(ins[hit], exit_part[hit], enter_part[hit])
            n_out = outward_normals(normals, part, p)
            from_inside = ins[hit]
            power[k] *= np.where(from_inside[:, None], np.exp(-np.outer(t, np.ones(3)) * body.sigma), 1.0)
            facing = np.where(from_inside[:, None], -n_out, n_out)  # normal on the incident side
            cos_i = -np.einsum("ij,ij->i", dd[hit], facing)
            eta = np.where(from_inside, body.ior, 1.0 / body.ior)
            refl, cos_tr = fresnel(np.clip(cos_i, 0.0, 1.0), eta)
            reflect = rng.random(k.size) < refl
            dir_r = dd[hit] + 2.0 * cos_i[:, None] * facing
            dir_t = eta[:, None] * dd[hit] + (eta * cos_i - cos_tr)[:, None] * facing
            new_d = np.where(reflect[:, None], dir_r, dir_t)
            new_d /= np.linalg.norm(new_d, axis=1, keepdims=True)
            d[k] = new_d
            o[k] = p
            touched[k] = True
            inside[k] = np.where(reflect, from_inside, ~from_inside)
    return grid / (bin_m * bin_m), body, s


def uv(rgb):
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x, y, z = m @ rgb
    den = x + 15 * y + 3 * z
    return [float(4 * x / den), float(9 * y / den)]


LUMA = np.array([0.2126, 0.7152, 0.0722])


def measure(irradiance, bin_m, half):
    n = irradiance.shape[0]
    c = (np.arange(n) + 0.5) * bin_m - half
    x, z = np.meshgrid(c, c)
    lum = irradiance @ LUMA
    total = lum.sum() * bin_m * bin_m
    cx = (lum * x).sum() / lum.sum()
    cz = (lum * z).sum() / lum.sum()
    r = np.hypot(x - cx, z - cz).ravel()
    order = np.argsort(r)
    cumulative = np.cumsum(lum.ravel()[order]) * bin_m * bin_m
    r50 = float(r[order][np.searchsorted(cumulative, 0.5 * total)])
    rings = np.floor(r / 0.001).astype(int)
    count = np.bincount(rings, minlength=int(half / 0.001) + 1)
    summed = np.bincount(rings, weights=lum.ravel(), minlength=count.size)
    keep = int(half / 0.001)
    profile = summed[:keep] / np.maximum(count[:keep], 1)
    return {
        "power_m2": float(total),
        "centroid_m": [float(cx), float(cz)],
        "r50_m": r50,
        "chromaticity_uv": uv(irradiance.reshape(-1, 3).sum(axis=0)),
        "peak": float(lum.max()),
        "profile": [round(float(v), 5) for v in profile],
    }


def main():
    cases = json.loads((HERE / "caustic_cases.json").read_text())
    rays = 16 << 20
    out = {"schema": 1, "rays_per_case": rays, "cases": {}}
    sin_e = np.sin(np.radians(cases["sun"]["elevation_degrees"]))
    half, bin_m = cases["measure"]["half_window_m"], cases["measure"]["bin_m"]
    for i, case in enumerate(cases["cases"]):
        spec = cases["bodies"][case["body"]]
        rng = np.random.default_rng(1729 + i)
        irradiance, _, _ = trace(case, spec, cases, rng, rays)
        irradiance /= sin_e
        result = measure(irradiance, bin_m, half)
        out["cases"][case["name"]] = result
        np.save(HERE.parents[2] / "target" / f"caustic-reference-{case['name']}.npy", irradiance)
        brief = {k: v for k, v in result.items() if k != "profile"}
        print(case["name"], json.dumps(brief))
    (HERE / "caustic_reference.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
