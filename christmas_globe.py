from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

TAU = math.tau

# Globe & scene proportions
GLOBE_CENTER = np.array([0.0, 0.22, 0.0])
R_GLASS = 1.38
R_IN = 1.35
GLASS_BOTTOM = -0.68
FLOOR_Y = -0.56
BASE_Y = -1.24
PIVOT = np.array([0.0, BASE_Y, 0.0])

# Animation timeline (seconds)
T_PEDESTAL = (0.0, 1.15)
T_GLASS = (0.35, 1.65)
T_SNOW_FILL = (1.15, 2.25)
T_TREE = (2.05, 4.35)
T_ROPE = (4.10, 5.35)
T_GIFTS = (5.10, 6.00)
T_ORNAMENTS = (5.60, 6.55)
T_LIGHTS = 6.35
T_STAR = 7.15
T_SNOW_FALL = 7.45
T_SHAKE = 8.40
SHAKE_EVERY = 13.0

# Material IDs
(
    TREE,
    SNOW,
    WOOD,
    METAL,
    ROPE_GOLD,
    ROPE_RED,
    GIFT,
    RIBBON,
    ORNAMENT,
    LIGHT,
    STAR,
) = range(11)

C = lambda ch: ord(ch) - 32

# High-coverage, clearly visible ASCII glyph pools (4 brightness tiers x 12 variants)
POOLS = [
    ["^v*A", "*AMW", "AMW#", "MW#@"],       # 0: pine foliage
    ["~=+*", "=+*#", "+*#@", "*#@%"],       # 1: bright snow
    ["=+HM", "+HM#", "HM#@", "M#@%"],       # 2: pedestal wood / gift wrap
    [":=+*", "=+*#", "+#%@", "#&@%"],       # 3: gold trim / ribbons / star
    ["S&@O", "&@O#", "@O#%", "O#%@"],       # 4: braided tinsel rope
    ["oO0@", "O0@*", "0@*#", "@*#%"],       # 5: glossy ornaments
]

POOL_MAP = np.array([0, 1, 2, 3, 4, 4, 2, 3, 5, 3, 3])
FILL = np.array(
    [[[C(p[lv][j % len(p[lv])]) for j in range(12)] for lv in range(4)] for p in POOLS],
    dtype=np.uint8,
)

# Silhouette & major boundary outlining
OUTLINED = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1], dtype=bool)
HARD = np.isin(np.arange(11), (WOOD, METAL, GIFT, ORNAMENT, STAR))

# Material lighting & warm light receptivity
AMB = np.array([0.55, 0.72, 0.48, 0.50, 0.62, 0.58, 0.62, 0.66, 0.52, 1.00, 0.94])
DIF = np.array([0.65, 0.38, 0.62, 0.62, 0.56, 0.58, 0.54, 0.50, 0.62, 0.00, 0.32])
SPK = np.array([0.10, 0.22, 0.25, 0.85, 0.55, 0.45, 0.22, 0.65, 0.95, 0.00, 0.85])
POW = np.array([8, 8, 16, 24, 16, 16, 8, 16, 24, 1, 24])
WARMS = np.array([1.00, 0.90, 0.40, 0.35, 0.45, 0.45, 0.60, 0.55, 0.55, 0.00, 0.00])

SLOPE_GLYPHS = np.array([C(c) for c in "-/|\\-"], dtype=np.uint8)

KEY = np.array([-0.44, 0.78, 0.64])
KEY /= np.linalg.norm(KEY)
FILL_LIGHT = np.array([0.64, 0.28, 0.46])
FILL_LIGHT /= np.linalg.norm(FILL_LIGHT)

PALETTES = np.array(
    [
        [[1.00, 0.24, 0.20], [1.00, 0.88, 0.24], [1.00, 0.96, 0.78]],
        [[1.00, 0.88, 0.32], [0.22, 1.00, 0.56], [1.00, 0.28, 0.24]],
        [[0.26, 0.92, 1.00], [0.88, 0.48, 1.00], [1.00, 0.84, 0.34]],
    ]
)

# 6 classic overlapping pine tiers tapering cleanly to the star stem
TREE_LAYERS = [
    (-0.22, 0.70, 0.42),
    (-0.02, 0.60, 0.40),
    (0.17, 0.50, 0.38),
    (0.35, 0.40, 0.36),
    (0.52, 0.30, 0.34),
    (0.68, 0.19, 0.31),
]


def smooth(a, b, t):
    q = np.clip((t - a) / max(b - a, 1e-6), 0.0, 1.0)
    return float(q * q * (3.0 - 2.0 * q))


def smooth_arr(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotate_y(pts, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.asarray(pts, float).copy()
    out[..., 0] = pts[..., 0] * c + pts[..., 2] * s
    out[..., 2] = -pts[..., 0] * s + pts[..., 2] * c
    return out


def fib_sphere(n):
    i = np.arange(n) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    a = i * (math.pi * (3.0 - math.sqrt(5.0)))
    return np.column_stack((r * np.cos(a), y, r * np.sin(a)))


def slope_glyph(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    return SLOPE_GLYPHS[np.digitize(ang, [24, 70, 110, 156])]


def outline_glyph(gx, gy):
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(
        ax > 2 * ay,
        C("|"),
        np.where(
            ay > 2 * ax,
            np.where(gy > 0, C("_"), C("-")),
            np.where(gx * gy > 0, C("/"), C("\\")),
        ),
    )
    return np.where(ax + ay == 0, C("+"), c)


def palette_wave(t, y_vals):
    q = (t * 0.32 - np.asarray(y_vals) * 0.65) % len(PALETTES)
    i = np.floor(q).astype(int)
    f = (q - i)[..., None, None]
    f = f * f * (3.0 - 2.0 * f)
    return PALETTES[i] * (1.0 - f) + PALETTES[(i + 1) % len(PALETTES)] * f


class Geometry:
    def __init__(self):
        self.centers = []
        self.offsets = []
        self.normals = []
        self.colors = []
        self.materials = []
        self.ao = []
        self.appear = []
        self.glyph = []
        self.group = []
        self.pop = []
        self.spark = []

    def add(
        self,
        p,
        n,
        color,
        material,
        appear,
        ao=1.0,
        center=None,
        glyph=-1,
        group=0,
        pop=False,
        spark=False,
    ):
        p = np.asarray(p, float).reshape(-1, 3)
        m = len(p)
        if m == 0:
            return
        n = unit(np.broadcast_to(np.asarray(n, float), (m, 3)).copy())
        color = np.broadcast_to(np.asarray(color, float), (m, 3)).copy()
        cen = p if center is None else np.broadcast_to(np.asarray(center, float), (m, 3)).copy()
        self.centers.append(cen)
        self.offsets.append(p - cen)
        self.normals.append(n)
        self.colors.append(color)
        self.materials.append(np.full(m, material, np.int8))
        self.ao.append(np.broadcast_to(np.asarray(ao, float), (m,)).copy())
        self.appear.append(np.broadcast_to(np.asarray(appear, float), (m,)).copy())
        self.glyph.append(np.broadcast_to(np.asarray(glyph, int), (m,)).copy())
        self.group.append(np.broadcast_to(np.asarray(group, int), (m,)).copy())
        self.pop.append(np.broadcast_to(np.asarray(pop, bool), (m,)).copy())
        self.spark.append(np.broadcast_to(np.asarray(spark, bool), (m,)).copy())

    def sphere(self, center, radius, color, material, appear, count=120, glyph=-1, group=0, pop=True):
        n = fib_sphere(count)
        self.add(n * radius + center, n, color, material, appear, center=center, glyph=glyph, group=group, pop=pop)

    def tube(self, path, radius, color, material, appear, sides=8, spark=False):
        p = np.asarray(path, float)
        tangent = unit(np.gradient(p, axis=0))
        axis = np.cross(tangent, [0.0, 1.0, 0.0])
        bad = np.linalg.norm(axis, axis=1) < 0.02
        axis[bad] = np.cross(tangent[bad], [1.0, 0.0, 0.0])
        axis = unit(axis)
        second = unit(np.cross(tangent, axis))
        a = np.linspace(0.0, TAU, sides, endpoint=False)
        normals = (
            axis[:, None, :] * np.cos(a)[None, :, None]
            + second[:, None, :] * np.sin(a)[None, :, None]
        )
        pts = (p[:, None, :] + radius * normals).reshape(-1, 3)
        app = np.repeat(np.broadcast_to(np.asarray(appear, float), (len(p),)), sides)
        self.add(pts, normals.reshape(-1, 3), color, material, app, spark=spark)

    def gift_box(self, center, size, box_color, ribbon_color, yaw, appear):
        center = np.asarray(center, float)
        size = np.asarray(size, float)
        # Dense 42x42 per-face sampling so zero gaps appear on any face or ribbon
        u, v = np.meshgrid(np.linspace(-0.5, 0.5, 42), np.linspace(-0.5, 0.5, 42))
        for axis in range(3):
            others = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                p = np.zeros(u.shape + (3,))
                p[..., axis] = sign * 0.5
                p[..., others[0]], p[..., others[1]] = u, v
                is_rib = (np.abs(u) < 0.13) | (np.abs(v) < 0.13)
                p[..., axis] += sign * np.where(is_rib, 0.012, 0.0)
                n = np.zeros(3)
                n[axis] = sign

                # Clear 3D box-face brightness separation (top lid brightest)
                face_ao = 1.18 if (axis == 1 and sign > 0) else (0.98 if sign > 0 else 0.85)
                pts = rotate_y(p.reshape(-1, 3) * size, yaw) + center
                nrm = rotate_y(np.broadcast_to(n, (pts.shape[0], 3)), yaw)
                rib_mask = is_rib.ravel()

                self.add(
                    pts[~rib_mask],
                    nrm[~rib_mask],
                    box_color,
                    GIFT,
                    appear,
                    ao=face_ao,
                    center=center,
                    pop=True,
                )
                self.add(
                    pts[rib_mask],
                    nrm[rib_mask],
                    ribbon_color,
                    RIBBON,
                    appear + 0.05,
                    ao=face_ao * 1.05,
                    center=center,
                    pop=True,
                )

        # Prominent 3D double-loop bow + center knot on top of the gift lid
        bow_top = center + np.array([0.0, size[1] * 0.5 + 0.008, 0.0])
        self.sphere(bow_top + np.array([0.0, 0.012, 0.0]), 0.024, ribbon_color, RIBBON, appear + 0.12, count=64)
        for side in (-1, 1):
            a = np.linspace(0.0, TAU, 90)
            local = np.column_stack(
                (
                    side * 0.092 * (1.0 - np.cos(a)),
                    0.022 + 0.062 * (np.sin(a) ** 2),
                    0.048 * np.sin(a),
                )
            )
            path = rotate_y(local, yaw) + bow_top
            self.tube(path, 0.016, ribbon_color, RIBBON, appear + 0.14, sides=7)

    def finish(self):
        return tuple(
            np.concatenate(x)
            for x in (
                self.centers,
                self.offsets,
                self.normals,
                self.colors,
                self.materials,
                self.ao,
                self.appear,
                self.glyph,
                self.group,
                self.pop,
                self.spark,
            )
        )


def canopy_radius(y, a):
    y, a = np.broadcast_arrays(np.asarray(y, float), np.asarray(a, float))
    radius = np.zeros_like(y)
    for j, (bottom, r, h) in enumerate(TREE_LAYERS):
        u = (bottom + h - y) / h
        valid = (u >= 0.0) & (u <= 1.0)
        cand = r * (np.clip(u, 0.0, 1.0) ** 0.88) * (1.0 + 0.055 * np.cos(a * 11.0 + j * 0.8))
        radius = np.maximum(radius, np.where(valid, cand, 0.0))
    return radius


def build_pedestal(g: Geometry):
    profile = np.array(
        [
            (0.990, GLASS_BOTTOM + 0.02),
            (1.015, GLASS_BOTTOM - 0.01),
            (0.985, -0.73),
            (0.995, -0.76),
            (1.055, -0.79),
            (1.060, -0.84),
            (1.025, -0.88),
            (1.035, -1.03),
            (1.090, -1.06),
            (1.095, -1.12),
            (1.120, -1.18),
            (1.125, BASE_Y),
        ]
    )
    seg = np.hypot(*np.diff(profile, axis=0).T)
    s = np.linspace(0.0, seg.sum(), 84)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    r_prof = np.interp(s, cum, profile[:, 0])
    y_prof = np.interp(s, cum, profile[:, 1])
    dr, dy = np.gradient(r_prof), np.gradient(y_prof)
    nr_prof, ny_prof = unit(np.column_stack((-dy, dr))).T

    phi = np.linspace(0.0, TAU, 240, endpoint=False)
    phi_g, idx_g = np.meshgrid(phi, np.arange(len(s)))
    rr = r_prof[idx_g]
    yy = y_prof[idx_g]
    nr = nr_prof[idx_g]
    ny = ny_prof[idx_g]

    pts = np.stack((rr * np.cos(phi_g), yy, rr * np.sin(phi_g)), axis=-1).reshape(-1, 3)
    nrm = np.stack((nr * np.cos(phi_g), ny, nr * np.sin(phi_g)), axis=-1).reshape(-1, 3)

    yf = yy.ravel()
    phif = phi_g.ravel()
    brass = (
        (yf >= GLASS_BOTTOM - 0.015)
        | ((yf <= -0.785) & (yf >= -0.845))
        | ((yf <= -1.055) & (yf >= -1.125))
    )
    app = T_PEDESTAL[0] + (T_PEDESTAL[1] - T_PEDESTAL[0]) * np.clip((yf - BASE_Y) / (GLASS_BOTTOM - BASE_Y), 0.0, 1.0)
    grain = 0.88 + 0.12 * np.sin(yf * 180.0 + 2.0 * np.sin(phif * 3.0))

    g.add(pts[~brass], nrm[~brass], np.array([0.78, 0.18, 0.22]) * grain[~brass, None], WOOD, app[~brass], spark=True)
    g.add(pts[brass], nrm[brass], np.array([1.00, 0.86, 0.30]), METAL, app[brass], spark=True)


def build_snow_bed(g: Geometry):
    sp = fib_sphere(18000) * R_IN + GLOBE_CENTER
    basin = (sp[:, 1] <= FLOOR_Y + 0.008) & (sp[:, 1] >= GLASS_BOTTOM - 0.01)
    sp = sp[basin]
    fill_t = T_SNOW_FILL[0] + 0.65 * np.clip((sp[:, 1] - GLASS_BOTTOM) / (FLOOR_Y - GLASS_BOTTOM), 0.0, 1.0)
    g.add(sp, unit(sp - GLOBE_CENTER), np.array([0.88, 0.95, 1.00]), SNOW, fill_t, ao=0.98)

    max_r = math.sqrt(R_IN ** 2 - (FLOOR_Y - GLOBE_CENTER[1]) ** 2) - 0.01
    a, r = np.meshgrid(np.linspace(0.0, TAU, 240, endpoint=False), np.sqrt(np.linspace(0.0, 1.0, 60)) * max_r)
    y = FLOOR_Y + 0.055 * np.exp(-(r * r) / 0.32) + 0.006 * np.cos(a * 3.0) * r
    pts = np.stack((r * np.cos(a), y, r * np.sin(a)), axis=-1).reshape(-1, 3)
    nrm = unit(np.stack((0.30 * r * np.cos(a), np.ones_like(r), 0.30 * r * np.sin(a)), axis=-1)).reshape(-1, 3)
    floor_t = T_SNOW_FILL[0] + 0.40 + 0.70 * (1.0 - r.ravel() / max_r)
    g.add(pts, nrm, np.array([0.94, 0.98, 1.00]), SNOW, floor_t, ao=1.08)


def build_tree_and_decor(g: Geometry):
    # Sturdy brown trunk from snow floor up to the star stem
    a_t, y_t = np.meshgrid(np.linspace(0.0, TAU, 48, endpoint=False), np.linspace(-0.54, 1.03, 64))
    trunk_r = np.where(y_t > 0.85, 0.042, 0.075)
    trunk_p = np.stack((trunk_r * np.cos(a_t), y_t, trunk_r * np.sin(a_t)), axis=-1).reshape(-1, 3)
    trunk_n = np.stack((np.cos(a_t), np.zeros_like(a_t), np.sin(a_t)), axis=-1).reshape(-1, 3)
    trunk_app = T_TREE[0] + 0.95 * np.clip((trunk_p[:, 1] + 0.54) / 1.57, 0.0, 1.0)
    g.add(trunk_p, trunk_n, np.array([0.66, 0.36, 0.16]), WOOD, trunk_app, spark=True)

    # 6 dense, gap-free emerald pine tiers with snow-frosted outer tips
    for j, (bottom, radius, height) in enumerate(TREE_LAYERS):
        a, u = np.meshgrid(np.linspace(0.0, TAU, 210, endpoint=False), np.linspace(0.02, 1.0, 42))
        scallop = 1.0 + 0.055 * np.cos(a * 11.0 + j * 0.8)
        r = radius * (u ** 0.88) * scallop
        y = bottom + height * (1.0 - u) + 0.020 * (u ** 1.8) * np.sin(a * 11.0 + j * 0.8)
        pts = np.stack((r * np.cos(a), y, r * np.sin(a)), axis=-1).reshape(-1, 3)
        nrm = unit(np.stack((height * np.cos(a), np.full_like(a, radius), height * np.sin(a)), axis=-1)).reshape(-1, 3)

        # Tier-to-tier contrast: darker under upper tier, vivid emerald mid-bough, snow rim
        ao = (0.64 + 0.42 * u) * (0.90 + 0.10 * np.sin(a * 9.0 + u * 16.0))
        pine_rgb = np.zeros(pts.shape) + np.array([0.16, 0.80 + j * 0.025, 0.36])
        frost = (u > 0.88 + 0.025 * np.sin(a * 5.0 + j)).ravel()

        t_start = T_TREE[0] + 0.15 + j * 0.32
        app = t_start + 0.35 * u.ravel()

        g.add(pts[~frost], nrm[~frost], pine_rgb[~frost], TREE, app[~frost], ao=ao.ravel()[~frost], spark=True)
        g.add(pts[frost], nrm[frost], np.array([0.94, 0.99, 1.00]), SNOW, app[frost] + 0.05, ao=1.12)

    # Thick braided gold & crimson tinsel rope tied spirally around the tree
    rq = np.linspace(0.0, 1.0, 480)
    ry = -0.19 + 1.11 * rq
    ra = rq * TAU * 3.6 + 0.40
    rr = canopy_radius(ry, ra) + 0.042
    centerline = np.column_stack((rr * np.cos(ra), ry, rr * np.sin(ra)))

    tangent = unit(np.gradient(centerline, axis=0))
    n_rad = np.cross(tangent, [0.0, 1.0, 0.0])
    bad = np.linalg.norm(n_rad, axis=1) < 0.02
    n_rad[bad] = np.cross(tangent[bad], [1.0, 0.0, 0.0])
    n_rad = unit(n_rad)
    b_binorm = unit(np.cross(tangent, n_rad))

    rope_app = T_ROPE[0] + (T_ROPE[1] - T_ROPE[0]) * rq
    for strand_idx, (mat_id, col_rgb) in enumerate(
        (
            (ROPE_GOLD, np.array([1.00, 0.88, 0.24])),
            (ROPE_RED, np.array([1.00, 0.24, 0.22])),
        )
    ):
        twist = rq * TAU * 16.0 + strand_idx * math.pi
        offset = 0.017 * (np.cos(twist)[:, None] * n_rad + np.sin(twist)[:, None] * b_binorm)
        g.tube(centerline + offset, 0.021, col_rgb, mat_id, rope_app, sides=8, spark=True)

    # 3 large, bright 3D wrapped gift boxes resting clearly on top of the snow floor
    gifts = [
        # Front-left: Crimson Red box + Bright Gold ribbon & bow
        ([-0.46, -0.37, 0.48], [0.34, 0.28, 0.30], [1.00, 0.20, 0.24], [1.00, 0.90, 0.26], 0.48),
        # Front-right: Royal/Sky Blue box + Crisp White/Gold ribbon & bow
        ([0.48, -0.38, 0.46], [0.35, 0.26, 0.30], [0.22, 0.66, 1.00], [1.00, 0.96, 0.62], -0.52),
        # Back-center: Vibrant Magenta-Gold box + Bright Gold ribbon & bow
        ([0.08, -0.37, -0.58], [0.32, 0.28, 0.28], [0.96, 0.26, 0.70], [1.00, 0.88, 0.28], 0.36),
    ]
    for idx, (pos, sz, box_c, rib_c, yaw) in enumerate(gifts):
        g.gift_box(pos, sz, box_c, rib_c, yaw, T_GIFTS[0] + idx * 0.24)

    # Glossy round ornaments hanging on the boughs
    orn_colors = (
        np.array([1.00, 0.22, 0.26]),
        np.array([1.00, 0.88, 0.22]),
        np.array([0.24, 0.86, 1.00]),
        np.array([1.00, 0.36, 0.78]),
    )
    for j, oy in enumerate(np.linspace(-0.12, 0.82, 6)):
        cnt = 5 if j < 4 else 4
        rad_orn = 0.048 if j < 4 else 0.038
        for k in range(cnt):
            oa = TAU * (k / cnt + j * 0.15)
            orad = float(canopy_radius(oy, oa)) + 0.036
            ocen = np.array([orad * math.cos(oa), oy, orad * math.sin(oa)])
            ocol = orn_colors[(k + j) % len(orn_colors)]
            oapp = T_ORNAMENTS[0] + (T_ORNAMENTS[1] - T_ORNAMENTS[0]) * ((oy + 0.12) / 0.96)
            g.sphere(ocen, rad_orn, ocol, ORNAMENT, oapp, count=120, pop=True)

    # Glowing fairy lights spiraling up the canopy
    lq = np.linspace(0.0, 1.0, 76)
    la = lq * TAU * 4.8 + 1.55
    ly = -0.18 + 1.16 * lq
    lr = canopy_radius(ly, la) + 0.030
    light_centers = np.column_stack((lr * np.cos(la), ly, lr * np.sin(la)))
    for idx, lcen in enumerate(light_centers):
        lapp = T_LIGHTS + 0.80 * (idx / len(light_centers))
        g.sphere(
            lcen,
            0.022,
            np.array([1.0, 0.96, 0.80]),
            LIGHT,
            lapp,
            count=28,
            glyph=C("*"),
            group=idx,
            pop=True,
        )

    # Crisp 3D 5-pointed golden star crowning the tree apex (clear dark sky behind all 5 points)
    star_y = 1.21
    star_cen = np.array([0.0, star_y, 0.0])
    angles = np.arange(10) * math.pi / 5.0 + math.pi / 2.0
    rr = np.where(np.arange(10) % 2 == 0, 0.215, 0.086)
    ring = np.column_stack((rr * np.cos(angles), star_y + rr * np.sin(angles), np.zeros(10)))
    # Faceted pyramid center for clear 3D star definition
    for z_off, nrm in ((0.036, [0.0, 0.0, 1.0]), (-0.036, [0.0, 0.0, -1.0])):
        c_apex = np.array([0.0, star_y, z_off])
        for i in range(10):
            a_pt, b_pt = ring[i].copy(), ring[(i + 1) % 10].copy()
            u, v = np.meshgrid(np.linspace(0.0, 1.0, 26), np.linspace(0.0, 1.0, 26))
            ok = u + v <= 1.0
            pts = c_apex + u[ok, None] * (a_pt - c_apex) + v[ok, None] * (b_pt - c_apex)
            facet_n = unit(np.cross(a_pt - c_apex, b_pt - c_apex))
            if facet_n[2] * z_off < 0:
                facet_n = -facet_n
            g.add(pts, facet_n, np.array([1.00, 0.90, 0.28]), STAR, T_STAR, center=star_cen, pop=True)

    return light_centers, star_cen


def build_scene():
    g = Geometry()
    build_pedestal(g)
    build_snow_bed(g)
    lights, star_cen = build_tree_and_decor(g)
    arrays = g.finish()
    order = np.argsort(arrays[6], kind="stable")
    return tuple(a[order] for a in arrays), lights, star_cen


class Renderer:
    def __init__(self):
        # Compact, tightly-packed cells for smooth, continuous ASCII detail
        self.cw, self.ch = 6, 9
        self.cols, self.rows = 148, 108
        self.width, self.height = self.cols * self.cw, self.rows * self.ch

        self.surface = pygame.Surface((self.width, self.height), depth=32)
        self.glow_surface = pygame.Surface((self.width, self.height), depth=32)

        self.eye = np.array([0.0, 0.48, 5.45])
        target = np.array([0.0, 0.16, 0.0])
        self.forward = unit(target - self.eye)
        self.right = unit(np.cross(self.forward, [0.0, 1.0, 0.0]))
        self.up = np.cross(self.right, self.forward)
        self.basis = np.stack((self.right, self.up, self.forward))
        self.eye_cam = self.basis @ self.eye
        self.focal = self.height * 1.50

        geo, self.light_centers, self.star_center = build_scene()
        (
            self.cen,
            self.off,
            self.n0,
            self.color,
            self.mat,
            self.ao,
            self.appear,
            self.glyph,
            self.group,
            self.pop,
            self.spark,
        ) = geo
        self.pos = self.cen + self.off

        self.amb_p = AMB[self.mat]
        self.dif_p = DIF[self.mat]
        self.spk_p = SPK[self.mat]
        self.warmth = self._compute_light_bounce()

        # Crisp 10px bold monospace glyphs tightly centered in 6x9 cells
        font = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew,monospace", 10, bold=True)
        alphas = []
        for code in range(32, 127):
            tile = pygame.Surface((self.cw, self.ch), depth=32)
            tile.fill((0, 0, 0))
            glyph = font.render(chr(code), True, (255, 255, 255))
            tile.blit(glyph, ((self.cw - glyph.get_width()) // 2, (self.ch - glyph.get_height()) // 2))
            arr = pygame.surfarray.array3d(tile)
            alphas.append(arr[:, :, 0:1].astype(np.uint16))
        self.atlas_a = np.stack(alphas)

        self.bg_cells = self._build_backdrop()
        self.rays = self._build_rays()

        r_grid, c_grid = np.mgrid[0 : self.rows, 0 : self.cols]
        self.hash_grid = (r_grid * 7919 + c_grid * 104729) % 9973

        self.chars = np.zeros((self.rows, self.cols), np.uint8)
        self.rgb = np.zeros((self.rows, self.cols, 3), np.float32)
        self.glow_mask = np.zeros((self.rows, self.cols), bool)

        rng = np.random.default_rng(2026)
        self.calm_flakes = rng.random((180, 5))
        self.shaken_flakes = rng.random((650, 6))
        self.bg_stars = rng.random((105, 4))
        self.outer_snow = rng.random((85, 5))
        self.table_pts, self.table_lum, self.table_col = self._build_table_reflection()

    def _compute_light_bounce(self):
        w = np.zeros(len(self.pos), float)
        for lc in self.light_centers:
            d = lc - self.pos
            d2 = (d * d).sum(axis=1)
            w += np.exp(-d2 / 0.032) * np.clip((self.n0 * unit(d)).sum(axis=1) + 0.35, 0.0, 1.2)
        return np.clip(w, 0.0, 1.2) * WARMS[self.mat]

    def _build_backdrop(self):
        xs = np.linspace(-1.0, 1.0, self.width)[:, None]
        ys = np.linspace(-1.0, 1.0, self.height)[None, :]
        dist2 = xs * xs + (ys + 0.04) ** 2
        aura = np.exp(-dist2 / 0.65)
        bg = np.empty((self.width, self.height, 3), np.uint8)
        bg[:, :, 0] = np.clip(4 + 9 * aura, 0, 255)
        bg[:, :, 1] = np.clip(7 + 16 * aura, 0, 255)
        bg[:, :, 2] = np.clip(18 + 30 * aura, 0, 255)
        return bg.reshape(self.cols, self.cw, self.rows, self.ch, 3).transpose(2, 0, 1, 3, 4).copy()

    def _build_rays(self):
        cx = ((np.arange(self.cols) + 0.5) * self.cw - self.width * 0.5) / self.focal
        cy = (self.height * 0.5 - (np.arange(self.rows) + 0.5) * self.ch) / self.focal
        X, Y = np.meshgrid(cx, cy)
        return unit(np.stack((X, Y, np.ones_like(X)), axis=-1))

    def _build_table_reflection(self):
        a, r = np.meshgrid(np.linspace(0.0, TAU, 180, endpoint=False), np.linspace(0.98, 1.68, 22))
        pts = np.stack((r * np.cos(a), np.full_like(r, BASE_Y), r * np.sin(a)), axis=-1).reshape(-1, 3)
        rr = r.ravel()
        fade = np.exp(-((rr - 0.98) / 0.38) ** 2)
        glint = np.exp(-((rr - 1.18) / 0.08) ** 2)
        col = (
            np.array([0.56, 0.18, 0.22]) * (0.52 * fade)[:, None]
            + np.array([0.96, 0.78, 0.36]) * (0.36 * glint)[:, None]
        )
        return pts, 0.38 * fade + 0.30 * glint, col

    def project(self, pts):
        cam = pts @ self.basis.T - self.eye_cam
        z = cam[..., 2]
        zz = np.maximum(z, 0.2)
        sx = (self.width * 0.5 + self.focal * cam[..., 0] / zz) / self.cw
        sy = (self.height * 0.5 - self.focal * cam[..., 1] / zz) / self.ch
        return sx, sy, z

    def shake_age(self, t, manual_shake_t):
        ages = []
        if t >= T_SHAKE:
            ages.append((t - T_SHAKE) % SHAKE_EVERY)
        if manual_shake_t is not None and t >= manual_shake_t:
            ages.append(t - manual_shake_t)
        return min(ages) if ages else None

    def transform(self, t, yaw, manual_shake_t):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        a = self.shake_age(t, manual_shake_t)
        tilt = (
            0.0
            if a is None
            else float(0.115 * math.sin(TAU * 1.75 * a) * math.exp(-1.85 * a) * smooth(0.0, 0.06, a))
        )
        ct, st = math.cos(tilt), math.sin(tilt)
        T = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
        return T @ R, PIVOT - T @ PIVOT, T

    def _globe_cells(self, cam_center, T):
        D = self.rays
        b = D @ cam_center
        disc = b * b - (cam_center @ cam_center - R_GLASS ** 2)
        hit = disc > 0.0
        t_hit = b - np.sqrt(np.clip(disc, 0.0, None))
        P = D * t_hit[..., None]
        globe_up = self.basis @ (T @ np.array([0.0, 1.0, 0.0]))
        local_y = (P - cam_center) @ globe_up
        hit = hit & (local_y >= (GLASS_BOTTOM - GLOBE_CENTER[1]) - 0.01)
        return hit, P, (P - cam_center) / R_GLASS, local_y, globe_up

    def _raster_scene(self, t, M, shift, shake_boost):
        nv = int(np.searchsorted(self.appear, t, side="right"))
        depth = np.full((self.rows, self.cols), np.inf)
        if nv == 0:
            return depth, []

        FLASH = 0.50
        recent = np.arange(int(np.searchsorted(self.appear, t - FLASH - 0.15)), nv)
        age = t - self.appear[recent]

        A = self.basis @ M
        b = self.basis @ shift - self.eye_cam
        cam = self.pos[:nv] @ A.T + b

        pop_m = self.pop[recent]
        if pop_m.any():
            k = recent[pop_m]
            g = smooth_arr(age[pop_m] / 0.18) * (1.0 + 0.22 * np.clip(1.0 - age[pop_m] / FLASH, 0.0, 1.0) ** 2)
            cam[k] = (self.cen[k] + self.off[k] * g[:, None]) @ A.T + b

        z = cam[:, 2]
        zz = np.maximum(z, 0.2)
        sx = (self.width * 0.5 + self.focal * cam[:, 0] / zz) / self.cw
        sy = (self.height * 0.5 - self.focal * cam[:, 1] / zz) / self.ch
        ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
        ok = np.flatnonzero((ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows) & (z > 0.3))
        if not len(ok):
            return depth, []

        cells = iy[ok] * self.cols + ix[ok]
        order = np.argsort(-z[ok])
        owner = np.full(self.rows * self.cols, -1, dtype=int)
        owner[cells[order]] = ok[order]
        owner = owner.reshape(self.rows, self.cols)

        body = owner >= 0
        g_idx = np.maximum(owner, 0)
        prt = np.where(body, self.mat[g_idx], -1)
        dep = np.where(body, z[g_idx], np.inf)
        own_glyph = np.where(body, self.glyph[g_idx], -1)

        # Clean silhouette & inter-part outlines
        solid = body & (own_glyph < 0) & OUTLINED[np.maximum(prt, 0)]
        pp = np.pad(prt, 1, constant_values=-1)
        pd = np.pad(dep, 1, constant_values=np.inf)
        edge = np.zeros_like(body)
        gx = np.zeros((self.rows, self.cols))
        gy = np.zeros((self.rows, self.cols))

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nb = pp[1 + dy : self.rows + 1 + dy, 1 + dx : self.cols + 1 + dx]
                nz = pd[1 + dy : self.rows + 1 + dy, 1 + dx : self.cols + 1 + dx]
                other = (nb >= 0) & (nb != prt)
                seam = HARD[np.maximum(prt, 0)] & other & HARD[np.maximum(nb, 0)] & (prt < nb)
                out = solid & ((nb < 0) | (other & (nz > dep + 0.045)) | seam)
                gx += dx * out
                gy += dy * out
                if dx == 0 or dy == 0:
                    edge |= out

        at = owner[body]
        nrm = self.n0[at]
        key_m = M.T @ KEY
        fill_m = M.T @ FILL_LIGHT
        view_m = M.T @ unit(self.eye - shift)
        half_m = unit(key_m + view_m)

        diff = np.clip(nrm @ key_m, 0.0, 1.0)
        fill = np.clip(nrm @ fill_m, 0.0, 1.0)
        shine = np.clip(nrm @ half_m, 0.0, 1.0)

        lum = self.ao[at] * (self.amb_p[at] + self.dif_p[at] * diff + 0.16 * fill)
        s2 = shine * shine
        s8 = s2 * s2
        s8 *= s8
        s16 = s8 * s8
        pw_map = {8: s8, 16: s16, 24: s16 * s8}
        for p_exp, pw_arr in pw_map.items():
            mask_p = (self.spk_p[at] > 0.0) & (POW[self.mat[at]] == p_exp)
            lum[mask_p] += self.spk_p[at][mask_p] * pw_arr[mask_p]

        rgb = self.color[at].copy()
        glyph = self.glyph[at].copy()

        # Twinkling fairy lights + warm light spill onto tree & snow
        lit_prog = smooth(T_LIGHTS, T_LIGHTS + 0.85, t)
        is_light = self.mat[at] == LIGHT
        if is_light.any():
            pal = palette_wave(t, self.pos[at[is_light], 1])
            fam = self.group[at[is_light]] % 3
            tw = 0.90 + 0.28 * np.sin(t * 3.5 + self.group[at[is_light]] * 1.9) + 0.25 * shake_boost
            rgb[is_light] = pal[np.arange(is_light.sum()), fam]
            lum[is_light] = 1.24 * tw
            glyph[is_light] = np.where(tw > 1.06, C("@"), C("*"))

        if lit_prog > 0.0:
            w = self.warmth[at] * lit_prog * (1.0 + 0.35 * shake_boost)
            lum += 0.42 * w
            warm_tint = np.array([1.00, 0.86, 0.50])
            rgb += (warm_tint - rgb) * np.clip(0.50 * w, 0.0, 0.42)[:, None]

        # Growing edge sparks & brief white-hot pop-in flash
        age_at = t - self.appear[at]
        sparks = self.spark[at] & (age_at < 0.11)
        glyph[sparks] = C("*")
        lum[sparks] = 1.32
        rgb[sparks] = np.array([1.0, 0.99, 0.94])

        flash = np.clip(1.0 - age_at / FLASH, 0.0, 1.0) ** 2
        if np.any(flash > 0.01):
            rgb += (np.array([1.0, 0.99, 0.94]) - rgb) * (0.62 * flash)[:, None]
            lum += 0.50 * flash

        h_body = self.hash_grid[body]
        level = np.clip(((lum - 0.45) * 4.0).astype(int), 0, 3)
        pool_idx = POOL_MAP[self.mat[at]]
        inside_glyph = FILL[pool_idx, level, (h_body + int(t * 1.4)) % 12]

        edge_body = edge[body]
        out_chars = outline_glyph(gx[body], gy[body])
        final_glyph = np.where(glyph >= 0, glyph, np.where(edge_body, out_chars, inside_glyph))

        # High minimum luminance so every character & color is vivid and readable
        final_lum = np.where(glyph >= 0, lum, np.where(edge_body, np.maximum(1.00, lum), np.clip(lum, 0.72, 1.35)))
        shaded_rgb = np.clip((rgb ** 0.82) * final_lum[:, None], 0.0, 1.0)

        self.chars[body] = final_glyph
        self.rgb[body] = shaded_rgb
        self.glow_mask[body] = is_light | (self.mat[at] == STAR) | ((self.mat[at] == ORNAMENT) & (shine > 0.92))

        flares = []
        if t >= T_STAR:
            s_age = t - T_STAR
            pulse = 0.72 + 0.24 * math.sin(t * 3.6) + 0.75 * max(0.0, 1.0 - s_age / 0.7) ** 2 + 0.28 * shake_boost
            flares.append((self.star_center @ M.T + shift, 3, pulse, np.array([1.00, 0.92, 0.48]), False))

        if lit_prog > 0.25:
            w_lights = self.light_centers @ M.T + shift
            sel = np.flatnonzero(np.sin(t * 2.8 + np.arange(len(w_lights)) * 2.39996) > 0.92)
            for idx in sel:
                flares.append((w_lights[idx], 2, 0.58 * lit_prog, np.array([1.00, 0.88, 0.52]), False))

        return dep, flares

    def _draw_inside_snow(self, t, T, manual_shake_t, depth):
        groups = []
        if t > T_SNOW_FALL:
            c = self.calm_flakes
            top = GLOBE_CENTER[1] + R_IN - 0.12
            span = top - FLOOR_Y
            fall = (t * (0.065 + 0.075 * c[:, 2]) + c[:, 3] * span) % span
            y = top - fall
            ang = c[:, 0] * TAU + 0.35 * np.sin(0.45 * t + c[:, 4] * TAU)
            dy = y - GLOBE_CENTER[1]
            rad = 0.94 * np.sqrt(c[:, 1]) * np.sqrt(np.clip((R_IN - 0.05) ** 2 - dy * dy, 0.0, None))
            p = np.stack((np.cos(ang) * rad, y, np.sin(ang) * rad), axis=1)
            k = (
                (0.60 + 0.40 * c[:, 2])
                * smooth_arr(fall / 0.12)
                * smooth_arr((span - fall) / 0.05)
                * smooth(T_SNOW_FALL, T_SNOW_FALL + 0.9, t)
            )
            groups.append((p, c[:, 2], k))

        a = self.shake_age(t, manual_shake_t)
        if a is not None and a < 11.8:
            s = self.shaken_flakes
            lift = 0.32 + 0.45 * s[:, 5]
            top_y = GLOBE_CENTER[1] + R_IN - 0.14
            peak = FLOOR_Y + 0.14 + (top_y - FLOOR_Y - 0.14) * (s[:, 1] ** 0.76)
            v = 0.065 + 0.105 * s[:, 2]
            rise = 1.0 - (1.0 - np.clip(a / lift, 0.0, 1.0)) ** 3
            y = np.where(a < lift, FLOOR_Y + (peak - FLOOR_Y) * rise, peak - v * (a - lift))
            swirl = 5.6 * (1.0 - math.exp(-a / 1.2)) * (0.65 + 0.65 * s[:, 4])
            ang = s[:, 0] * TAU + swirl + 0.25 * np.sin(0.75 * a + s[:, 3] * TAU)
            dy = np.maximum(y, FLOOR_Y) - GLOBE_CENTER[1]
            rad = np.clip(0.22 + 0.74 * s[:, 3] + 0.07 * np.sin(1.3 * a + s[:, 4] * 9.0), 0.0, 0.96) * np.sqrt(
                np.clip((R_IN - 0.05) ** 2 - dy * dy, 0.0, None)
            )
            p = np.stack((np.cos(ang) * rad, np.maximum(y, FLOOR_Y), np.sin(ang) * rad), axis=1)
            k = (0.60 + 0.40 * s[:, 2]) * smooth_arr((y - FLOOR_Y) / 0.05) * smooth_arr(a / 0.12 + 0.35)
            groups.append((p, s[:, 2], k))

        to_world = lambda pts: pts @ T.T + (PIVOT - T @ PIVOT)
        for p, size, k in groups:
            sx, sy, z = self.project(to_world(p))
            ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
            ok = np.flatnonzero((ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows) & (k > 0.12))
            ok = ok[z[ok] < depth[iy[ok], ix[ok]]]
            if not len(ok):
                continue
            ok = ok[np.argsort(k[ok])]
            x, yc = ix[ok], iy[ok]
            sz = size[ok]
            self.chars[yc, x] = np.where(sz > 0.72, C("*"), np.where(sz > 0.38, C("+"), C("o")))
            self.rgb[yc, x] = np.array([0.94, 0.98, 1.00]) * np.clip(k[ok], 0.62, 1.0)[:, None]
            self.glow_mask[yc, x] |= sz > 0.80

    def _draw_glass(self, t, hit, P, N, local_y, globe_up, cam_center, depth, flares):
        prog = smooth(T_GLASS[0], T_GLASS[1], t)
        if prog <= 0.0:
            return
        front = hit & (P[..., 2] < depth + 0.025)
        span_y = R_GLASS - (GLASS_BOTTOM - GLOBE_CENTER[1])
        up = np.clip((local_y - (GLASS_BOTTOM - GLOBE_CENTER[1])) / span_y, 0.0, 1.0)
        vis = up <= prog + 0.015

        if prog < 0.995:
            ring = front & (np.abs(up - prog) < 0.032)
            self.chars[ring] = C("~")
            self.rgb[ring] = np.array([0.84, 0.96, 1.00])
            self.glow_mask[ring] = True

        pad = np.pad(hit, 1, constant_values=False)
        rim = hit & (~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:])
        rim_vis = rim & front & vis
        flash = float(np.clip(1.0 - (t - T_GLASS[1]) / 0.5, 0.0, 1.0) ** 2) if t >= T_GLASS[1] else 0.0
        rim_col = np.array([0.70, 0.92, 1.00]) + np.array([0.30, 0.08, 0.00]) * flash
        self.chars[rim_vis] = slope_glyph(-N[..., 1], N[..., 0])[rim_vis]
        self.rgb[rim_vis] = np.clip(rim_col * (0.96 + 0.34 * flash), 0.0, 1.0)
        self.glow_mask[rim_vis] |= flash > 0.15

        if flash > 0.05:
            top = cam_center + globe_up * R_GLASS
            sx, sy, _ = self.project((top + self.eye_cam) @ self.basis)
            flares.append(((int(sy), int(sx)), int(3 + 8 * flash), 1.2 * flash, np.array([0.88, 0.96, 1.00]), True))

        sheen = smooth(T_GLASS[1] - 0.3, T_GLASS[1] + 0.5, t)
        if sheen <= 0.0:
            return

        cosv = np.clip(-(self.rays * N).sum(axis=-1), 0.0, 1.0)
        edge = front & (~rim) & vis & (cosv < 0.24)
        fres = np.clip((0.24 - cosv) / 0.24, 0.0, 1.0) * sheen
        empty_e = edge & (self.chars == 0) & (fres > 0.45)
        self.chars[empty_e] = C(".")
        self.rgb[empty_e] = np.array([0.58, 0.84, 1.00]) * (0.40 * fres[empty_e])[:, None]

        ang = np.degrees(np.arctan2(N[..., 1], N[..., 0]))
        arc1 = front & (~rim) & (cosv > 0.17) & (cosv < 0.28) & (ang > 118.0) & (ang < 168.0)
        arc1_k = np.sin(np.clip((ang - 118.0) / 50.0, 0.0, 1.0) * math.pi) * sheen
        m1 = arc1 & (arc1_k > 0.25)
        self.chars[m1] = slope_glyph(-N[..., 1], N[..., 0])[m1]
        self.rgb[m1] = np.maximum(self.rgb[m1], np.array([0.92, 0.98, 1.00]) * (0.88 * arc1_k[m1])[:, None])
        self.glow_mask[m1] = True

    def _draw_backdrop_and_table(self, t, hit, depth):
        vis = smooth(0.1, 1.1, t)
        if vis > 0.0:
            sx, sy, z = self.project(self.table_pts)
            ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
            ok = np.flatnonzero((ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows) & (z > 0.3))
            ok = ok[(self.chars[iy[ok], ix[ok]] == 0) & (z[ok] < depth[iy[ok], ix[ok]])]
            if len(ok):
                x, y = ix[ok], iy[ok]
                self.chars[y, x] = np.where(self.table_lum[ok] > 0.34, C("-"), C("."))
                self.rgb[y, x] = self.table_col[ok] * vis

        s = self.bg_stars
        ix = np.clip((s[:, 0] * self.cols).astype(int), 0, self.cols - 1)
        iy = np.clip((s[:, 1] * int(self.rows * 0.84)).astype(int), 0, self.rows - 1)
        free = (self.chars[iy, ix] == 0) & (~hit[iy, ix])
        ix, iy, s = ix[free], iy[free], s[free]
        tw = 0.28 + 0.68 * (0.5 + 0.5 * np.sin(t * (1.2 + 2.0 * s[:, 2]) + s[:, 3] * TAU)) ** 2
        self.chars[iy, ix] = np.where(tw > 0.74, C("+"), C("."))
        tint = np.where((s[:, 3] > 0.70)[:, None], np.array([1.00, 0.92, 0.74]), np.array([0.78, 0.92, 1.00]))
        self.rgb[iy, ix] = tint * (tw * 0.92)[:, None]

        o = self.outer_snow
        y = ((o[:, 1] + t * (0.048 + 0.055 * o[:, 2])) % 0.92) * self.rows
        x = (o[:, 0] * self.cols + np.sin(t * (0.7 + 0.6 * o[:, 3]) + o[:, 4] * TAU) * 1.4) % self.cols
        fx, fy = np.floor(x).astype(int), np.floor(y).astype(int)
        free = (self.chars[fy, fx] == 0) & (~hit[fy, fx])
        fx, fy, br = fx[free], fy[free], o[free, 2]
        self.chars[fy, fx] = np.where(br > 0.74, C("+"), C("."))
        self.rgb[fy, fx] = np.array([0.82, 0.94, 1.00]) * (0.38 + 0.45 * br)[:, None]

    def _draw_flares(self, flares, depth):
        for p, reach, strength, rgb, force in flares:
            if isinstance(p, tuple):
                cy, cx = p
            else:
                sx, sy, z = self.project(np.asarray(p, float)[None])
                cx, cy = int(sx[0]), int(sy[0])
                if not (0 <= cx < self.cols and 0 <= cy < self.rows and z[0] <= depth[cy, cx] + 0.12):
                    continue
            for dist in range(1, reach + 1):
                fade = (1.0 - dist / (reach + 1)) * strength
                arms = [(0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")]
                if dist <= reach // 2:
                    arms += [(1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")]
                for dy, dx, ch in arms:
                    yy, xx = cy + dy * dist, cx + dx * dist * (2 if dy == 0 else 1)
                    k = fade * (0.7 if dx and dy else 1.0)
                    if 0 <= yy < self.rows and 0 <= xx < self.cols and (force or self.chars[yy, xx] == 0):
                        self.chars[yy, xx] = C(ch)
                        self.rgb[yy, xx] = np.clip(rgb * k, 0.0, 1.0)
                        self.glow_mask[yy, xx] = True

    def _composite_and_glow(self):
        cells = self.bg_cells.copy()
        occ = self.chars > 0
        if occ.any():
            a = self.atlas_a[self.chars[occ]]
            fg = (np.clip(self.rgb[occ], 0.0, 1.0) * 255.0).astype(np.uint16)[:, None, None, :]
            bg = cells[occ].astype(np.uint16)
            cells[occ] = ((fg * a + bg * (255 - a)) // 255).astype(np.uint8)
        pixel = cells.transpose(1, 2, 0, 3, 4).reshape(self.width, self.height, 3)
        pygame.surfarray.blit_array(self.surface, pixel)

        glow_occ = self.glow_mask & occ
        if glow_occ.any():
            g_cells = np.zeros_like(cells)
            ga = self.atlas_a[self.chars[glow_occ]]
            gfg = (np.clip(self.rgb[glow_occ], 0.0, 1.0) * 255.0).astype(np.uint16)[:, None, None, :]
            g_cells[glow_occ] = (gfg * ga // 255).astype(np.uint8)
            g_pix = g_cells.transpose(1, 2, 0, 3, 4).reshape(self.width, self.height, 3)
            pygame.surfarray.blit_array(self.glow_surface, g_pix)

            small = pygame.transform.smoothscale(self.glow_surface, (self.width // 6, self.height // 6))
            if hasattr(pygame.transform, "gaussian_blur"):
                small = pygame.transform.gaussian_blur(small, 2)
            halo = pygame.transform.smoothscale(small, (self.width, self.height))
            halo.fill((160, 160, 160), special_flags=pygame.BLEND_RGB_MULT)
            self.surface.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw(self, t, yaw, manual_shake_t):
        self.chars.fill(0)
        self.rgb.fill(0.0)
        self.glow_mask.fill(False)

        M, shift, T = self.transform(t, yaw, manual_shake_t)
        s_age = self.shake_age(t, manual_shake_t)
        shake_boost = 0.0 if s_age is None or s_age > 4.0 else math.exp(-s_age / 1.5)

        depth, flares = self._raster_scene(t, M, shift, shake_boost)

        world_center = GLOBE_CENTER @ M.T + shift
        cam_center = self.basis @ world_center - self.eye_cam
        hit, P, N, local_y, globe_up = self._globe_cells(cam_center, T)

        self._draw_backdrop_and_table(t, hit, depth)
        self._draw_inside_snow(t, T, manual_shake_t, depth)
        self._draw_glass(t, hit, P, N, local_y, globe_up, cam_center, depth, flares)
        self._draw_flares(flares, depth)
        self._composite_and_glow()
        return self.surface


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-spin", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed < 0.0:
        parser.error("--speed must be a finite, nonnegative number")

    pygame.init()
    try:
        renderer = Renderer()
        info = pygame.display.Info()
        k = 1.0
        if info.current_w > 0 and info.current_h > 0:
            k = min(1.0, 0.88 * info.current_h / renderer.height, 0.94 * info.current_w / renderer.width)
        base_size = (int(renderer.width * k), int(renderer.height * k))
        window = pygame.display.set_mode(base_size, pygame.RESIZABLE)
        pygame.display.set_caption("Christmas Snow Globe | S shake | H controls")
        hud = pygame.font.SysFont("consolas,menlo,dejavusansmono,monospace", 15)
        clock = pygame.time.Clock()

        paused, controls, fullscreen = False, False, False
        automatic = not args.no_spin
        t, yaw, speed = 0.0, -0.22, args.speed
        manual_shake_t = None
        running = True

        while running:
            dt = clock.tick(30) / 1000.0
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_SPACE:
                        paused = not paused
                    elif e.key == pygame.K_r:
                        t, yaw, manual_shake_t = 0.0, -0.22, None
                    elif e.key == pygame.K_s:
                        manual_shake_t = t
                    elif e.key == pygame.K_p:
                        pygame.image.save(
                            renderer.surface,
                            str(Path(__file__).with_name(f"christmas_globe_{int(time.time())}.png")),
                        )
                    elif e.key == pygame.K_h:
                        controls = not controls
                    elif e.key == pygame.K_a:
                        automatic = not automatic
                    elif e.key == pygame.K_UP:
                        speed = min(3.0, speed + 0.2)
                    elif e.key == pygame.K_DOWN:
                        speed = max(0.0, speed - 0.2)
                    elif e.key == pygame.K_f:
                        fullscreen = not fullscreen
                        window = (
                            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                            if fullscreen
                            else pygame.display.set_mode(base_size, pygame.RESIZABLE)
                        )
            if not running:
                break

            if not paused:
                t += min(dt, 1.0 / 15.0) * speed
                if automatic:
                    yaw += dt * 0.24 * speed
            keys = pygame.key.get_pressed()
            yaw += (int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])) * dt * 0.85

            art = renderer.draw(t, yaw, manual_shake_t)
            w, h = window.get_size()
            scale = min(w / renderer.width, h / renderer.height)
            out_size = (max(1, round(renderer.width * scale)), max(1, round(renderer.height * scale)))
            shown = art if out_size == art.get_size() else pygame.transform.smoothscale(art, out_size)

            window.fill((4, 7, 18))
            window.blit(shown, ((w - out_size[0]) // 2, (h - out_size[1]) // 2))
            if controls:
                lines = [
                    "SPACE pause | R restart | S shake globe | P screenshot | A auto-spin",
                    f"LEFT/RIGHT rotate | UP/DOWN speed ({speed:.1f}x) | F fullscreen | H hide",
                ]
                for i, text in enumerate(lines):
                    window.blit(hud.render(text, True, (220, 232, 248), (4, 7, 18)), (16, h - 48 + i * 22))

            pygame.mouse.set_visible(not fullscreen)
            pygame.display.flip()
    finally:
        pygame.mouse.set_visible(True)
        pygame.quit()


if __name__ == "__main__":
    main()