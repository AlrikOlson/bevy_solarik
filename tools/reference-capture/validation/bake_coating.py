"""Bake the renderer's GGX directional and hemispherical albedos into an RGBA16F volume."""
import argparse
from pathlib import Path

import numpy as np


def visible_reflections(alpha, cosine, u, phi):
    """Sample spherical caps in stretched space (Dupuy & Benyoub, 2023)."""
    v = max(cosine, 1e-7)
    vx = np.sqrt(1 - v*v)
    stretched = np.hypot(alpha*vx, v)
    sz = v / stretched
    z = 1 - u * (1 + sz)
    radial = np.sqrt(1 - z*z)
    hx = alpha * (alpha*vx / stretched + radial*np.cos(phi))
    hy = alpha * radial*np.sin(phi)
    hz = sz + z
    length = np.sqrt(hx*hx + hy*hy + hz*hz)
    vh = np.clip((vx*hx + v*hz) / length, 0, 1)
    nl = np.maximum(2 * vh*hz / length - v, 0)
    # Reflection BRDF divided by the VNDF's solid-angle PDF, excluding Fresnel.
    gl = np.sqrt(alpha*alpha + (1-alpha*alpha) * nl*nl)
    weight = (v + stretched) * nl / (stretched*nl + v*gl)
    return vh, weight


def bake():
    count = 4096
    indices = np.arange(count)
    u = (indices + 0.5) / count
    reverse = sum(((indices >> bit) & 1) << (11-bit) for bit in range(12))
    phi = (reverse + 0.5) * (2 * np.pi / count)
    reflectance = np.linspace(0, 1, 17)
    ior = ((1 + 0.4*reflectance) / (1 - 0.4*reflectance))[:, None]
    f0 = (0.4*reflectance)**2
    cosines = np.linspace(0, 1, 64)**2
    table = np.empty((17, 32, 64, 4))
    for j, roughness in enumerate(np.linspace(0, 1, 32)):
        for i, cosine in enumerate(cosines):
            if roughness == 0:
                vh, weight = np.array([cosine]), np.ones(1)
            else:
                vh, weight = visible_reflections(roughness**2, cosine, u, phi)
            ct = np.sqrt(np.maximum(1 - (1 - vh*vh) / (ior*ior), 0))
            rs = (vh - ior*ct) / np.maximum(vh + ior*ct, 1e-12)
            rp = (ior*vh - ct) / np.maximum(ior*vh + ct, 1e-12)
            fresnel = 0.5 * (rs*rs + rp*rp)
            fresnel[0] = 0  # Equal indices at grazing incidence.
            energy = weight.mean()
            table[:, j, i, 0] = (weight*fresnel).mean(axis=1) * (1 + f0*(1/energy - 1))
            schlick = (1-vh)**5
            table[:, j, i, 2] = np.mean(weight*(1-schlick))
            table[:, j, i, 3] = np.mean(weight*schlick)
        # Integrate the piecewise linear angular table exactly in sqrt(cosine),
        # with the cosine-weighted solid angle 2 mu dmu = 4 x^3 dx.
        x = np.linspace(0, 1, 64)
        a, b = x[:-1], x[1:]
        right = ((4/5)*(b**5-a**5) - a*(b**4-a**4)) / (b-a)
        left = b**4-a**4-right
        rows = table[:, j, :, 0]
        table[:, j, :, 1] = (rows[:, :-1] @ left + rows[:, 1:] @ right)[:, None]
    return table.astype("<f2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    bake().tofile(parser.parse_args().output)
