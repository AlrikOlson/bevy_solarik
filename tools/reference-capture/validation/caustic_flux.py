"""Measure focused power on the kitchen counter against independent Mitsuba mesh intersections.

Install mitsuba, numpy, and run with the directory emitted by sunlight_follows_the_water_glass.
This oracle constructs one physical surface per interface from the exported triangle meshes.
It uses a fixed launch plane, double-precision Fresnel transport and two independent seeds.
Like the renderer, it bends light with the interpolated vertex normals of the glass and water,
uses the face normal where the interpolated normal would send a branch to the wrong side of the
face, and deposits light on the counter after any contact with glass or water.
"""

import argparse
import json
from pathlib import Path

import mitsuba as mi
import numpy as np

AIR, GLASS, WATER = range(3)
OPAQUE, COUNTER, OUTER_GLASS, INNER_GLASS, FREE_WATER = range(5)
LUMA = np.array([0.2126, 0.7152, 0.0722])


def geometry(pose, contact_gap):
    objects = {o["name"]: o for o in pose["objects"]}
    vertices, normals, faces, kinds = [], [], [], []
    media, extinction = [1.0], [np.zeros(3)]
    for name in ("Tumbler", "Water"):
        m = objects[name]
        media.append(m["ior"])
        extinction.append(-np.log(m["attenuation_color"]) / m["attenuation_distance"])
    top, solids, offset = 0.0, [], 0
    water = objects["Water"]
    radius = np.max(np.asarray(water["positions"])[:, 0])
    for obj in pose["objects"]:
        name = obj["name"]
        local = np.array(obj["positions"])
        matrix = np.array(obj["world_from_local"])
        verts = local @ matrix[:3, :3] + matrix[3, :3]
        # Normals transform with the inverse transpose of the linear part.
        norms = np.array(obj["normals"]) @ np.linalg.inv(matrix[:3, :3]).T
        norms /= np.linalg.norm(norms, axis=1)[:, None]
        if name == "Stone counter":
            # Give the two coincident triangle sets an unambiguous limiting order.
            verts[:, 1] -= contact_gap
        tris = np.asarray(obj["triangles"])
        kind = np.full(len(tris), COUNTER if name == "Stone counter" else OPAQUE)
        if name == "Tumbler":
            solids.append(verts)
            kind[:] = OUTER_GLASS
            inside = (local[:, 1] >= 0.0059) & (
                np.linalg.norm(local[:, [0, 2]], axis=1) <= radius + 1e-6
            )
            kind[inside[tris].all(axis=1)] = INNER_GLASS
        if name == "Water":
            top = verts[:, 1].max()
            tris = tris[(np.abs(verts[:, 1] - top) < 1e-6)[tris].all(axis=1)]
            kind = np.full(len(tris), FREE_WATER)
        vertices.append(verts)
        normals.append(norms)
        faces.append(tris + offset)
        kinds.append(kind)
        offset += len(verts)
    vertices, faces = np.vstack(vertices), np.vstack(faces)
    mesh = mi.Mesh("posed kitchen", len(vertices), len(faces), has_vertex_normals=True)
    params = mi.traverse(mesh)
    params["vertex_positions"] = vertices.astype(np.float32).ravel()
    params["vertex_normals"] = np.vstack(normals).astype(np.float32).ravel()
    params["faces"] = faces.astype(np.uint32).ravel()
    params.update()
    scene = mi.load_dict({"type": "scene", "geometry": mesh})
    return (
        scene,
        np.concatenate(kinds),
        np.asarray(media),
        np.asarray(extinction),
        top,
        np.vstack(solids),
        vertices,
    )


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def refract(direction, normal, eta):
    """Transmitted directions, the squared sine of the transmitted angle and the Fresnel reflectance."""
    ci = -dot(normal, direction)
    st2 = eta**2 * np.maximum(0, 1 - ci**2)
    ct = np.sqrt(np.maximum(0, 1 - st2))
    rs = (eta * ci - ct) / np.maximum(eta * ci + ct, 1e-15)
    rp = (ci - eta * ct) / np.maximum(ci + eta * ct, 1e-15)
    transmitted = eta[:, None] * direction + (eta * ci - ct)[:, None] * normal
    return transmitted, st2, np.where(st2 < 1, 0.5 * (rs**2 + rp**2), 1.0)


def trace(pose, light, samples, seed, contact_gap):
    scene, kinds, iors, absorption, waterline, solids, vertices = geometry(
        pose, contact_gap
    )
    rng = np.random.default_rng(seed)
    to_light = np.array(light["direction_to_light"])
    to_light /= np.linalg.norm(to_light)
    axis = np.cross(to_light, (0.0, 1.0, 0.0))
    axis /= np.linalg.norm(axis)
    other = np.cross(to_light, axis)
    center = (solids.min(axis=0) + solids.max(axis=0)) / 2
    span = np.linalg.norm(solids - center, axis=1).max()
    projected = (solids - center) @ np.column_stack((axis, other))
    # Directions meet this fixed plane obliquely. Expand it for the entire source disk.
    margin = span * np.tan(light["angular_diameter"] / 2) + 1e-5
    low, high = projected.min(axis=0) - margin, projected.max(axis=0) + margin
    area = np.prod(high - low)
    distance = 2 * np.linalg.norm(vertices - center, axis=1).max() + 1.0
    positions, powers = [], []
    for start in range(0, samples, 65536):
        count = min(65536, samples - start)
        uv = rng.uniform(low, high, (count, 2))
        cosine = rng.uniform(np.cos(light["angular_diameter"] / 2), 1, count)
        sine = np.sqrt(1 - cosine**2)
        phi = rng.uniform(0, 2 * np.pi, count)
        direction = -(
            cosine[:, None] * to_light
            + (sine * np.cos(phi))[:, None] * axis
            + (sine * np.sin(phi))[:, None] * other
        )
        origin = center + uv[:, :1] * axis + uv[:, 1:] * other - distance * direction
        medium = np.full(count, AIR)
        touched = np.zeros(count, dtype=bool)
        power = (light["illuminance"] * area / samples * cosine)[:, None] * np.asarray(
            light.get("color_rgb", [1.0, 1.0, 1.0])
        )
        for _ in range(64):
            ray = mi.Ray3f(mi.Point3f(*origin.T), mi.Vector3f(*direction.T))
            hit = scene.ray_intersect(ray)
            valid = np.asarray(hit.is_valid())
            if not valid.any():
                break
            p, n = np.asarray(hit.p).T[valid], np.asarray(hit.n).T[valid]
            shading = np.asarray(hit.sh_frame.n).T[valid]
            tag = kinds[np.asarray(hit.prim_index)[valid]]
            direction, medium, touched = direction[valid], medium[valid], touched[valid]
            power = power[valid] * np.exp(
                -absorption[medium] * np.linalg.norm(p - origin[valid], axis=1)[:, None]
            )
            landed = (tag == COUNTER) & touched & (np.abs(p[:, 1] + contact_gap) < 2e-6)
            if landed.any():
                positions.append(p[landed])
                powers.append(power[landed])
            keep = tag >= OUTER_GLASS
            if not keep.any():
                break
            p, n, shading, tag, direction, medium, power = [
                v[keep] for v in (p, n, shading, tag, direction, medium, power)
            ]
            entering = dot(n, direction) < 0
            inside = np.where(tag == FREE_WATER, WATER, GLASS)
            outside = np.where(
                (tag == INNER_GLASS) & (p[:, 1] <= waterline + 1e-7), WATER, AIR
            )
            dest = np.where(entering, inside, outside)
            # The face normal on the incident side, and the interpolated normal on its side.
            face = np.where(entering[:, None], n, -n)
            smooth = np.where((dot(shading, face) >= 0)[:, None], shading, -shading)
            eta = iors[medium] / iors[dest]
            transmitted, st2, fresnel = refract(direction, smooth, eta)
            reflected = direction - (2 * dot(smooth, direction))[:, None] * smooth
            usable = (
                (dot(direction, smooth) < 0)
                & (dot(reflected, face) > 0)
                & ~((st2 < 1) & (dot(transmitted, face) >= 0))
            )
            normal = np.where(usable[:, None], smooth, face)
            transmitted, st2, fresnel = refract(direction, normal, eta)
            transmit = (st2 < 1) & (rng.random(len(p)) >= fresnel)
            reflected = direction - (2 * dot(normal, direction))[:, None] * normal
            direction = np.where(transmit[:, None], transmitted, reflected)
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            medium = np.where(transmit, dest, medium)
            touched = np.ones(len(p), dtype=bool)
            # Offset along the face normal, to the side the new direction leaves on.
            side = np.where((dot(direction, face) >= 0)[:, None], face, -face)
            origin = p + side * 5e-7
    if not positions:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.vstack(positions), np.vstack(powers)


# Layout of the stored light written by caustic_trace.wesl: one header word, then a record
# count and an end index for each of 65,536 hash buckets, padded to 16 bytes, then the
# records sorted by bucket, 48 bytes each.
BUCKETS = 65536
HEAD_BYTES = (4 + 2 * BUCKETS * 4 + 15) // 16 * 16


def game_packets(path):
    """Records on the counter: footprint centres, powers and footprint variances along x and z."""
    data = path.read_bytes()
    count = int(np.frombuffer(data, "<u4", BUCKETS, offset=4).sum(dtype=np.uint64))
    records = np.frombuffer(data, "<f4", count * 12, offset=HEAD_BYTES).reshape(count, 12)
    records = records[np.abs(records[:, 1]) < 1e-5]
    # Words 3 and 7 hold integers; only the float words are widened.
    position, power, q = (records[:, k : k + 3].astype(np.float64) for k in (0, 4, 8))
    # Inverse covariance (xx, xy, yy) in the tangent basis of the face normal. For an
    # upward face the tangent axes are world x and -z.
    determinant = q[:, 0] * q[:, 2] - q[:, 1] ** 2
    variance = np.stack((q[:, 2], q[:, 0]), axis=1) / determinant[:, None]
    return position, power, variance


def metrics(positions, flux, variance=None):
    """Power, power-weighted centre and RMS width along x and z. `variance` adds the spread of
    each record's footprint around its centre."""
    if not len(positions):
        return {"flux_rgb": [0, 0, 0], "packets": 0}
    weight = flux @ LUMA
    xy = positions[:, [0, 2]]
    center = np.average(xy, axis=0, weights=weight)
    spread = (xy - center) ** 2 + (0 if variance is None else variance)
    return {
        "flux_rgb": flux.sum(axis=0, dtype=np.float64).tolist(),
        "packets": len(flux),
        "centroid_m": center.tolist(),
        "rms_width_m": np.sqrt(np.average(spread, axis=0, weights=weight)).tolist(),
    }


def blocks(image, edges_y, edges_x):
    return np.add.reduceat(
        np.add.reduceat(image, edges_y[:-1], axis=0), edges_x[:-1], axis=1
    )


def camera_field(pose, positions, power, gap):
    """Project physical power onto the plane seen by each group of camera pixels."""
    w, h = pose["dimensions"]
    # Use the same angular regions for the 384- and 1920-pixel-wide cameras.
    block_size = max(1, round(w / 48))
    transform = np.array(pose["world_from_camera"]).T
    origin, rotation = transform[:3, 3], transform[:3, :3]
    tangent = np.tan(np.deg2rad(pose["vertical_fov"]) / 2)
    y, x = np.mgrid[0 : h + 1, 0 : w + 1]
    rays = (
        np.stack(
            (
                (2 * x / w - 1) * tangent * w / h,
                (1 - 2 * y / h) * tangent,
                -np.ones_like(x),
            ),
            axis=-1,
        )
        @ rotation.T
    )
    assert np.all(rays[..., 1] < 0), "the receiver must fill the calibration view"
    corners = origin + rays * ((-gap - origin[1]) / rays[..., 1])[..., None]
    a, b = corners[:-1, :-1], corners[:-1, 1:]
    c, d = corners[1:, 1:], corners[1:, :-1]
    area = 0.5 * (
        np.linalg.norm(np.cross(b - a, c - a), axis=-1)
        + np.linalg.norm(np.cross(c - a, d - a), axis=-1)
    )
    edges_x, edges_y = [np.append(np.arange(0, n, block_size), n) for n in (w, h)]
    cell_area = blocks(area, edges_y, edges_x)
    eye = (positions - origin) @ rotation
    eye, power = eye[eye[:, 2] < 0], power[eye[:, 2] < 0]
    screen = eye[:, :2] / -eye[:, 2:3] / tangent
    px = w / 2 + h / 2 * screen[:, 0]
    py = h / 2 - h / 2 * screen[:, 1]
    projected = np.stack(
        [
            np.histogram2d(py, px, bins=(edges_y, edges_x), weights=channel)[0]
            for channel in power.T
        ],
        axis=-1,
    )
    return projected / (np.pi * cell_area[..., None]), area, cell_area, edges_y, edges_x


def image_comparison(
    game, empty, shot, pose, positions, power, gap, output, seed, frame_budget
):
    import OpenEXR

    reference, area, cell_area, ys, xs = camera_field(pose, positions, power, gap)
    stats = {}

    def mean(image):
        return np.sum(image * cell_area[..., None], axis=(0, 1)) / np.sum(cell_area)

    images = {"reference": reference.astype(np.float32), "cell_area": cell_area}
    frames = [("frame_0", 0, 0), ("frame_7", 7, 7)]
    if frame_budget is not None:
        choices = []
        costs = []
        for directory in (game, empty):
            light = json.loads((directory / f"{shot}-light.json").read_text())
            times = np.cumsum(light["frame_ms"])
            completed = int(np.searchsorted(times, frame_budget, side="right"))
            if completed == 0:
                raise ValueError(
                    f"{directory} missed its {frame_budget} ms first-frame deadline"
                )
            choices.append(completed - 1)
            costs.append(float(times[completed - 1]))
        frames.append(("equal_budget", *choices))
        stats["budget"] = {
            "ms": frame_budget,
            "completed_frames": [i + 1 for i in choices],
            "elapsed_ms": costs,
        }
    for label, enabled_frame, empty_frame in frames:
        enabled = (
            OpenEXR.File(str(game / f"{shot}-{enabled_frame}.exr"))
            .channels()["RGB"]
            .pixels
        )
        disabled = (
            OpenEXR.File(str(empty / f"{shot}-{empty_frame}.exr"))
            .channels()["RGB"]
            .pixels
        )
        measured = (
            blocks((enabled - disabled) * area[..., None], ys, xs)
            / cell_area[..., None]
        )
        difference = measured - reference
        stats[label] = {
            "reference_mean_rgb": mean(reference).tolist(),
            "game_mean_rgb": mean(measured).tolist(),
            "mean_luminance_relative_error": float(
                mean(difference) @ LUMA / (mean(reference) @ LUMA)
            ),
            "spatial_luminance_relative_l1": float(
                np.sum(np.abs(difference @ LUMA) * cell_area)
                / np.sum((reference @ LUMA) * cell_area)
            ),
        }
        images[label] = measured.astype(np.float32)
    np.savez_compressed(output / f"{shot}-{seed}-camera.npz", **images)
    return stats


def verify(shot, values, first):
    """Frozen acceptance limits for the two dielectric interfaces and the actual camera."""
    for region in ("upper_counter", "outside_glass_base"):
        ref = values["reference"][region]
        game = values["game"][region]
        if shot == "blocked":
            assert ref["packets"] == game["packets"] == first["packets"] == 0
            continue
        assert ref["packets"] > 0 and game["packets"] > 0
        np.testing.assert_allclose(game["flux_rgb"], ref["flux_rgb"], rtol=0.03)
        assert (
            np.linalg.norm(np.subtract(game["centroid_m"], ref["centroid_m"])) <= 0.002
        )
        np.testing.assert_allclose(
            game["rms_width_m"], ref["rms_width_m"], atol=0.003, rtol=0
        )
    for key in ("flux_rgb", "centroid_m", "rms_width_m"):
        if key in first:
            np.testing.assert_allclose(
                first[key], values["game"]["upper_counter"][key], rtol=1e-6, atol=1e-9
            )
    for measure in values.get("camera", {}).values():
        if "mean_luminance_relative_error" in measure:
            assert abs(measure["mean_luminance_relative_error"]) <= 0.05, measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("game", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", type=int, default=1048576)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--contact-gap",
        type=float,
        default=4e-6,
        help="Counter separation in metres for the independent contact limit",
    )
    p.add_argument(
        "--shots", nargs="+", default=["open", "moved", "blocked", "wide", "neutral"]
    )
    p.add_argument(
        "--empty",
        type=Path,
        help="Matching empty-field game replay for the white receiver comparison",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Enforce the frozen flux, shape and first-edited-frame limits",
    )
    p.add_argument(
        "--frame-budget-ms",
        type=float,
        help="Compare the last available full frame of each series at the same elapsed budget",
    )
    args = p.parse_args()
    mi.set_variant("llvm_ad_rgb")
    args.output.mkdir(parents=True, exist_ok=True)
    for shot in args.shots:
        pose = json.loads((args.game / (shot + ".json")).read_text())
        light = json.loads((args.game / (shot + "-light.json")).read_text())
        a, b = trace(pose, light, args.samples, args.seed, args.contact_gap)
        x, y, v = game_packets(args.game / (shot + ".photons"))
        cup = next(o for o in pose["objects"] if o["name"] == "Tumbler")
        center = np.array(cup["world_from_local"])[3, [0, 2]]
        values = {}
        for label, pos, power, var in (("reference", a, b, None), ("game", x, y, v)):
            outside = np.linalg.norm(pos[:, [0, 2]] - center, axis=1) > 0.045
            values[label] = {
                "upper_counter": metrics(pos, power, var),
                "outside_glass_base": metrics(
                    pos[outside], power[outside], None if var is None else var[outside]
                ),
            }
        if shot == "diffuse" and args.empty is not None:
            values["camera"] = image_comparison(
                args.game,
                args.empty,
                shot,
                pose,
                a,
                b,
                args.contact_gap,
                args.output,
                args.seed,
                args.frame_budget_ms,
            )
        if args.verify:
            first = game_packets(args.game / (shot + "-first.photons"))
            verify(shot, values, metrics(*first))
        values.update(
            mitsuba=mi.__version__,
            seed=args.seed,
            launched=args.samples,
            contact_gap_m=args.contact_gap,
        )
        (args.output / f"{shot}-{args.seed}.json").write_text(
            json.dumps(values, indent=2)
        )
        print(shot, values["reference"], values["game"], flush=True)


if __name__ == "__main__":
    main()
