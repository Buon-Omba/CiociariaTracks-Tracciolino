#!/usr/bin/env python3
"""Pista Assetto Corsa (A2B, solo pratica, senza AI) da GeoJSON + DEM terrarium + dati OpenStreetMap.

uv run --no-project --with scipy --with numpy --with pillow --with shapely python build_track_osm.py \
    itinerario.geojson OUT --dem DIR_TILE_TERRARIUM --osm osm.json
"""
import argparse, collections, glob, io, json, math, os, re, struct, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter

R_EARTH = 6378137.0
TILE = 1000.0          # dimensione blocchi mesh (m)
NEAR_STEP, FAR_STEP = 4.0, 20.0
NEAR_DIST, FAR_DIST = 70.0, 1700.0
VFADE = (250.0, 1500.0)   # passaggio da --vscale (vicino alla strada) a --vscale-far (sfondo), metri
RNG = np.random.default_rng(42)
START_SIGN_MIN = 70.0  # nessun cartello prima di questa progressiva (zona partenza)
ROAD_DROP = 0.10      # dislivello (m) tra bordo asfalto e terreno circostante / bordo banchina
# rotonde di inversione ai due capi della strada (geometria comune; il layout "circuito" le usa per girare)
RING_RO, RING_RI = 32.0, 20.0   # raggio esterno della carreggiata e dell'isola centrale (corsia da 12 m)
RING_STUB = 12.0                # tratto rettilineo tra la fine della strada e la corona
RING_FILLET = 12.0              # raccordo tra il tratto rettilineo e la corona
FLAT_END = 40.0                 # ultimi metri della strada portati gradualmente a pendenza zero
DECK = 1.2                      # spessore dell'impalcato dei ponti sotto il piano stradale (m)
CONC_TILE = 2.5                 # metri coperti da una ripetizione della texture del calcestruzzo
WATER_W = {"river": 12.0, "stream": 3.0}   # larghezza dei corsi d'acqua OSM senza tag width (m)
RIVER_STEP = 2.0                # passo di campionamento dell'asse dei fiumi (m)
STREAM_TOL = 3.0                # torrenti: acqua solo dove il livello è entro questi m dal terreno del DEM
RIVER_LOWW = 6.0                # peso dei punti del DEM sotto il livello stimato (vedi fiumi)
RIVER_REACH = 60.0              # distanza massima dall'asse entro cui l'alveo modifica il terreno (m)

# ============================================================================ util geometria
def smooth1d(a, sigma_m, step):
    r = int(3 * sigma_m / step)
    if r < 1: return a
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / sigma_m) ** 2); k /= k.sum()
    a2 = a if a.ndim == 2 else a[:, None]
    pad = np.concatenate([np.repeat(a2[:1], r, 0), a2, np.repeat(a2[-1:], r, 0)])
    out = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(a2.shape[1])], 1)
    return out if a.ndim == 2 else out[:, 0]

def limit_grade(y, max_pct, step):
    """Profilo più vicino a y (in norma max) con pendenza <= max_pct: media degli inviluppi
    lipschitziani inferiore (taglia i dossi) e superiore (riempie gli avvallamenti)."""
    d = max_pct / 100 * step
    lo, hi = y.astype(float).copy(), y.astype(float).copy()
    for idx in (range(1, len(y)), range(len(y) - 2, -1, -1)):
        for i in idx:
            j = i - 1 if idx.step == 1 else i + 1
            lo[i] = min(lo[i], lo[j] + d); hi[i] = max(hi[i], hi[j] - d)
    return (lo + hi) / 2

def isotonic_dec(y, w=None):
    """regressione isotonica pesata (pool adjacent violators): profilo non crescente più vicino a y ai minimi quadrati."""
    v, ww, n = [], [], []
    for yi, wi in zip(-np.asarray(y, float), np.ones(len(y)) if w is None else w):
        v.append(yi); ww.append(float(wi)); n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            t = ww[-2] + ww[-1]; vv = (v[-2] * ww[-2] + v[-1] * ww[-1]) / t
            v[-2:] = [vv]; ww[-2:] = [t]; n[-2:] = [n[-2] + n[-1]]
    return -np.repeat(v, n)

def resample(pts, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], 1)

def area2(a, b, c):  # >0 => triangolo (a,b,c) con normale verso +Y (convenzione kn5)
    return (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1])

def poly_area(p):
    return sum(area2(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)) / 2

def triangulate(poly):
    """Ear clipping su lista di (x,z). Restituisce terne di indici con normale verso l'alto."""
    n = len(poly)
    idx = list(range(n))
    if poly_area(poly) < 0: idx.reverse()
    tris = []; guard = 0
    while len(idx) > 3 and guard < 5000:
        guard += 1
        m = len(idx); found = False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if area2(a, b, c) <= 1e-9: continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2): continue
                p = poly[j]
                if area2(a, b, p) >= 0 and area2(b, c, p) >= 0 and area2(c, a, p) >= 0:
                    ok = False; break
            if ok:
                tris.append((i0, i1, i2)); idx.pop(k); found = True; break
        if not found: break
    if len(idx) == 3 and area2(*[poly[i] for i in idx]) > 0: tris.append(tuple(idx))
    return tris

def pip(px, pz, poly):
    """point in polygon vettoriale."""
    inside = np.zeros(len(px), bool)
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]; x2, z2 = poly[(i + 1) % n]
        cond = ((z1 > pz) != (z2 > pz)) & (px < (x2 - x1) * (pz - z1) / (z2 - z1 + 1e-12) + x1)
        inside ^= cond
    return inside

# ============================================================================ texture
def write_dds(img, fmt=None):
    """DDS compresso a blocchi (DXT1 opaco, DXT5 con alfa) con catena completa di mipmap."""
    if fmt is None:
        fmt = "DXT5" if img.mode == "RGBA" and img.getextrema()[3][0] < 255 else "DXT1"
    img = img.convert("RGBA" if fmt == "DXT5" else "RGB")
    w, h = img.size; data = []; cur = img
    while True:
        b = io.BytesIO(); cur.save(b, "DDS", pixel_format=fmt); data.append(b.getvalue()[128:])
        if cur.size == (1, 1): break
        cur = cur.resize((max(1, cur.size[0] // 2), max(1, cur.size[1] // 2)), Image.LANCZOS)
    hdr = struct.pack("<4s7I44x", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000, h, w, len(data[0]), 0, len(data))
    pf = struct.pack("<2I4s5I", 32, 0x4, fmt.encode(), 0, 0, 0, 0, 0)
    caps = struct.pack("<4I4x", 0x1000 | 0x8 | 0x400000, 0, 0, 0)
    return hdr + pf + caps + b"".join(data)

TEXDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dati", "texture")   # vedi scarica_texture.py
def photo(name, size, like):
    """texture fotografica CC0 (dati/texture/NAME.jpg) ridimensionata e riportata al colore medio 'like'."""
    f = os.path.join(TEXDIR, name + ".jpg")
    if not os.path.exists(f): return None
    im = Image.open(f).convert("RGB")
    if im.size != tuple(size): im = im.resize(tuple(size), Image.LANCZOS)
    a = np.asarray(im, float)
    a *= np.asarray(like, float) / np.maximum(a.reshape(-1, 3).mean(0), 1)
    return np.clip(a, 0, 255)

def mean_rgb(img): return np.asarray(img.convert("RGB"), float).reshape(-1, 3).mean(0)

def photo_like(name, size, fallback):
    """foto con la stessa tinta media della texture generata; se manca, la texture generata."""
    ph = photo(name, size, mean_rgb(fallback))
    return fallback if ph is None else Image.fromarray(ph.astype(np.uint8))

def noise(size, scale, seed, octaves=5):
    rng = np.random.default_rng(seed)
    acc = np.zeros(size[::-1]); tot = 0
    for o in range(octaves):
        f = 2 ** o
        small = rng.random((max(2, size[1] * f // scale), max(2, size[0] * f // scale)))
        # tile-able: avvolgi i bordi
        small = np.pad(small, ((0, 1), (0, 1)), mode="wrap")
        im = Image.fromarray((small * 255).astype(np.uint8)).resize((size[0] + size[0] // (small.shape[1] - 1), size[1] + size[1] // (small.shape[0] - 1)), Image.BICUBIC)
        acc += np.asarray(im, float)[:size[1], :size[0]] / 255 / f; tot += 1 / f
    acc /= tot
    acc -= acc.min(); acc /= max(acc.max(), 1e-9)
    return acc

def colorize(v, c0, c1):
    c0, c1 = np.array(c0, float), np.array(c1, float)
    return Image.fromarray(np.clip(c0 + v[..., None] * (c1 - c0), 0, 255).astype(np.uint8))

def tex_asphalt(markings=True):
    # u: larghezza carreggiata, v: 12 m. Foto 1024 px ripetuta: ~3.4 x 3 m (principale), ~2.5 x 6 m (laterali)
    W, H, rep, name = (2048, 4096, (4, 2), "asphalt") if markings else (1024, 2048, (2, 1), "asphalt_side")
    ph = photo(name, (1024, 1024), (66, 66, 68))
    if ph is not None:
        rgb = np.tile(ph, (rep[0], rep[1], 1)) * (0.93 + 0.14 * noise((W, H), 256, 5, 3))[..., None]
    else:
        W, H = 512, 1024
        n = noise((W, H), 64, 1) * 0.5 + np.random.default_rng(2).random((H, W)) * 0.5
        base = 50 + n * 32
        rgb = np.stack([base, base, base * 1.03], -1)
    if markings:  # u: 0..1 attraverso la carreggiata (larghezza variabile), v: 12 m
        lw = int(W * 0.018); e = int(W * 0.035)
        def stripe(c0, c1, v0=0, v1=H):
            rgb[v0:v1, c0:c1] = rgb[v0:v1, c0:c1] * 0.15 + 220 * 0.85
        stripe(e, e + lw); stripe(W - e - lw, W - e)
        stripe(W // 2 - lw // 2, W // 2 + lw // 2, 0, int(H * 4.5 / 12))
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

def tex_ground(kind):
    S = 512
    n1 = noise((S, S), 48, hash(kind) % 1000); n2 = noise((S, S), 8, hash(kind) % 1000 + 1, 3)
    f = np.random.default_rng(len(kind)).random((S, S))
    v = n1 * 0.55 + n2 * 0.25 + f * 0.2
    pal = {
        "grass": ((55, 78, 30), (120, 140, 62)),
        "field": ((110, 100, 60), (170, 158, 104)),
        "forest": ((40, 44, 24), (92, 88, 50)),
        "urban": ((84, 90, 62), (146, 142, 116)),
        "far": ((52, 66, 34), (104, 112, 70)),
        "water": ((40, 62, 70), (70, 98, 104)),
        "dirt": ((96, 84, 62), (150, 134, 104)),
    }[kind]
    img = colorize(v, *pal)
    if kind == "field":  # solchi
        a = np.asarray(img, float)
        rows = (np.sin(np.arange(S) / S * 2 * np.pi * 24) * 0.5 + 0.5)[None, :, None]
        img = Image.fromarray(np.clip(a * (0.85 + 0.15 * rows), 0, 255).astype(np.uint8))
    out = photo_like(kind, (2048, 2048), img)
    return bombed(out, 4096, seed=len(kind)) if kind in BOMBED and out is not img else out

BOMBED = ("grass", "field", "forest", "urban")   # 4096 px = 2x2 piastrelle della foto (CLS_UV raddoppiato)
def bombed(img, out=4096, n=48, seed=0):
    """texture bombing ripetibile: 2x2 piastrelle + macchie ruotate/specchiate a bordi sfumati
    + variazione di colore a bassa frequenza, per nascondere la ripetizione della foto."""
    A = np.asarray(img.resize((out // 2, out // 2), Image.LANCZOS), np.float32)
    A = np.tile(A, (2, 2, 1)); r = np.random.default_rng(seed)
    for _ in range(n):
        R = int(r.uniform(0.07, 0.15) * out); ar = np.arange(2 * R)
        sy, sx = r.integers(0, out, 2); dy, dx = r.integers(0, out, 2)
        patch = A[np.ix_((sy - R + ar) % out, (sx - R + ar) % out)]
        patch = np.rot90(patch, int(r.integers(4)))
        if r.random() < 0.5: patch = patch[:, ::-1]
        d = np.hypot(*np.meshgrid(ar - R + 0.5, ar - R + 0.5)) / R
        m = np.clip((1 - d) * 2.5, 0, 1); m = (m * m * (3 - 2 * m))[..., None]
        ys, xs = (dy - R + ar) % out, (dx - R + ar) % out
        A[np.ix_(ys, xs)] = A[np.ix_(ys, xs)] * (1 - m) + patch * m
    A *= (0.88 + 0.24 * noise((out, out), out // 3, seed + 7, 3)).astype(np.float32)[..., None]
    return Image.fromarray(np.clip(A, 0, 255).astype(np.uint8))

class ScaledDraw:
    """ImageDraw con coordinate (e spessori) moltiplicati per k: disegni pensati a 512 px resi a 512*k."""
    def __init__(self, img, k): self.d, self.k = ImageDraw.Draw(img), k
    def _xy(self, xy):
        if xy and isinstance(xy[0], (tuple, list)): return [tuple(c * self.k for c in p) for p in xy]
        return [c * self.k for c in xy]
    def rectangle(self, xy, **kw): self.d.rectangle(self._xy(xy), **kw)
    def ellipse(self, xy, **kw): self.d.ellipse(self._xy(xy), **kw)
    def polygon(self, xy, **kw): self.d.polygon(self._xy(xy), **kw)
    def line(self, xy, width=1, **kw): self.d.line(self._xy(xy), width=max(1, int(width * self.k)), **kw)

WALL_STYLES = [   # (foto intonaco, colore medio, colore persiane o None = capannone, persiane chiuse)
    ("wall_0", (214, 200, 170), (58, 84, 52), False), ("wall_1", (205, 168, 112), (96, 64, 40), False),
    ("wall_2", (214, 160, 130), (58, 84, 52), True), ("wall_3", (226, 220, 206), (96, 64, 40), False),
    ("wall_0", (196, 184, 160), (92, 94, 90), True), ("wall_1", (220, 190, 140), (58, 84, 52), False),
    ("wall_2", (190, 140, 115), (96, 64, 40), False), ("wall_4", (160, 158, 152), None, False)]

def tex_facade(i):
    """facciata di un piano (4 m x 3 m, 1024 px): intonaco fotografico + finestra con strombatura, vetro,
    telaio, davanzale e architrave in pietra, persiane a lamelle, colature e umidità. Stile 7: capannone."""
    photo_name, color, shutter, closed = WALL_STYLES[i]
    W = H = 1024; mx, my = W / 4, H / 3
    v = noise((512, 512), 32, sum(color)) * 0.6 + np.random.default_rng(sum(color)).random((512, 512)) * 0.4
    fb = Image.fromarray(np.clip(np.array(color, float)[None, None] * (0.86 + 0.2 * v[..., None]), 0, 255).astype(np.uint8))
    a = np.asarray(photo_like(photo_name, (W, H), fb).resize((W, H)), np.float32).copy()
    r = np.random.default_rng(100 + i); c = np.array(color, np.float32)
    yy = (np.arange(H, dtype=np.float32) / H)[:, None, None]
    a *= 1 - 0.12 * np.clip((yy - 0.82) / 0.18, 0, 1)                       # umidità alla base
    def soft(x0, y0, x1, y1, sig):
        m = np.zeros((H, W), np.float32); m[max(y0, 0):y1, max(x0, 0):x1] = 1
        return gaussian_filter(m, sig)[..., None]
    def glass(y0, y1, x0, x1):
        g = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None, None]
        top, bot = np.array((88, 102, 118), np.float32), np.array((30, 36, 44), np.float32)
        gl = top * (1 - g) + bot * g
        xx = np.arange(x1 - x0)[None, :]; yv = np.arange(y1 - y0)[:, None]
        refl = (((xx + yv * 0.8) % 260) < 70).astype(np.float32)[..., None] * 22   # riflesso diagonale
        a[y0:y1, x0:x1] = gl + refl + r.normal(0, 3, (y1 - y0, x1 - x0, 1))
    def slats(y0, y1, x0, x1, col):
        col = np.array(col, np.float32); a[y0:y1, x0:x1] = col
        for yv in range(y0 + 10, y1 - 10, 16):
            a[yv:yv + 3, x0 + 8:x1 - 8] = col * 1.3; a[yv + 10:yv + 14, x0 + 8:x1 - 8] = col * 0.55
        a[y0:y1, x0:x0 + 8] = col * 0.8; a[y0:y1, x1 - 8:x1] = col * 0.8
        a[y0:y0 + 8, x0:x1] = col * 0.85; a[y1 - 8:y1, x0:x1] = col * 0.7
    if shutter is None:                                                       # capannone: finestra a nastro
        y0, y1 = int(H * (1 - 2.6 / 3)), int(H * (1 - 1.5 / 3))
        a *= 1 - 0.35 * soft(0, y0 - 8, W, y1 + 8, 14)
        glass(y0, y1, 0, W)
        for xv in range(0, W, int(mx)):                                       # montanti ogni metro
            a[y0:y1, max(xv - 7, 0):xv + 7] = (150, 152, 156)
        a[y0:y0 + 10] = (140, 142, 146); a[y1 - 10:y1] = (120, 122, 126)
        a[y1:y1 + 14] = (190, 188, 182)
    else:
        x0, x1 = int(W / 2 - 0.6 * mx), int(W / 2 + 0.6 * mx)                 # 1.2 m
        y0, y1 = int(H * (1 - 2.35 / 3)), int(H * (1 - 0.85 / 3))             # da 0.85 a 2.35 m
        a *= 1 - 0.28 * soft(x0 - 12, y0 - 12, x1 + 12, y1 + 12, 20)          # ombra attorno all'apertura
        a[y0:y1, x0:x1] = c * 0.42                                            # strombatura
        a[y0:y1, x1 - 26:x1] = c * 0.62; a[y1 - 18:y1, x0:x1] = c * 0.66     # lati in luce
        gx0, gy0, gx1, gy1 = x0 + 30, y0 + 30, x1 - 26, y1 - 18
        if closed:
            slats(gy0 - 10, gy1, gx0 - 6, (gx0 + gx1) // 2, shutter); slats(gy0 - 10, gy1, (gx0 + gx1) // 2, gx1 + 4, shutter)
        else:
            glass(gy0, gy1, gx0, gx1)
            fr = np.array((228, 224, 214), np.float32)
            a[gy0:gy0 + 16, gx0:gx1] = fr; a[gy1 - 16:gy1, gx0:gx1] = fr * 0.92
            a[gy0:gy1, gx0:gx0 + 16] = fr; a[gy0:gy1, gx1 - 16:gx1] = fr * 0.9
            cxm = (gx0 + gx1) // 2; a[gy0:gy1, cxm - 8:cxm + 8] = fr * 0.95
            ty = gy0 + int((gy1 - gy0) * 0.28); a[ty:ty + 12, gx0:gx1] = fr * 0.95
            pw = (x1 - x0) // 2 - 4                                           # persiane aperte contro il muro
            for sx0 in (x0 - pw - 8, x1 + 8):
                a *= 1 - 0.25 * soft(sx0 + 8, y0 + 6, sx0 + pw + 10, y1 + 8, 6)
                slats(y0, y1, sx0, sx0 + pw, shutter)
        st = np.array((222, 216, 202), np.float32)
        a[y0 - 24:y0, x0 - 14:x1 + 14] = st * 0.94                           # architrave
        a *= 1 - 0.38 * soft(x0 - 30, y1 + 26, x1 + 30, y1 + 52, 10)          # ombra del davanzale
        a[y1:y1 + 26, x0 - 30:x1 + 30] = st; a[y1:y1 + 5, x0 - 30:x1 + 30] = st * 1.08
        for xs in (x0 - 18, x1 + 18, int(r.uniform(x0, x1))):                # colature sotto il davanzale
            L = int(r.uniform(160, 300)); w_ = int(r.uniform(14, 34))
            fade = np.linspace(1, 0, L, dtype=np.float32)[:, None, None] ** 1.5
            ys = slice(y1 + 26, min(y1 + 26 + L, H)); n_ = ys.stop - ys.start
            a[ys, xs - w_ // 2:xs + w_ // 2] *= 1 - 0.16 * fade[:n_]
    a[H - 26:H] = c * 0.8; a[H - 26:H - 22] = c * 0.95                        # marcapiano
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def tex_roof_tiles():
    W = H = 512
    v = noise((W, H), 32, 77) * 0.5 + np.random.default_rng(78).random((H, W)) * 0.5
    a = np.stack([150 + v * 50, 70 + v * 30, 45 + v * 20], -1)
    rows = (np.arange(H) % 32) / 32.0
    cols = np.abs(np.sin(np.arange(W) / 20.0 * np.pi))
    a *= (0.7 + 0.3 * rows[:, None, None]) * (0.85 + 0.15 * cols[None, :, None])
    return photo_like("roof_tiles", (1024, 1024), Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))

def tex_steel():
    W, H = 512, 512
    r = np.random.default_rng(31)
    v = noise((W, H), 32, 31) * 0.5 + r.random((H, W)) * 0.25 + np.repeat(r.random((1, W)), H, 0) * 0.25  # striature
    a = 138 + v * 52
    return Image.fromarray(np.clip(np.stack([a, a * 1.01, a * 1.04], -1), 0, 255).astype(np.uint8))

def _font(px):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
              "/usr/share/fonts/noto/NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try: return ImageFont.truetype(f, px)
        except OSError: pass
    return ImageFont.load_default(size=px)

SIGN_CELLS = {(200, 1): 0, (100, 1): 1, (50, 1): 2, "back": 3, (200, -1): 4, (100, -1): 5, (50, -1): 6, "post": 7}
def tex_signs():
    """atlante 4x2 celle 256x512: cartelli di avvicinamento curva (numero + freccia), retro, palo."""
    CW, CHt = 256, 512; atlas = Image.new("RGB", (CW * 4, CHt * 2), (90, 90, 90)); f = _font(120)
    for key, cell in SIGN_CELLS.items():
        im = Image.new("RGB", (CW, CHt), (245, 245, 240)); d = ImageDraw.Draw(im)
        if key == "back": im.paste((120, 122, 124), (0, 0, CW, CHt)); ImageDraw.Draw(im).rectangle([4, 4, CW - 5, CHt - 5], outline=(90, 92, 94), width=8)
        elif key == "post": im.paste((70, 72, 76), (0, 0, CW, CHt))
        else:
            dist, turn = key
            d.rectangle([0, 0, CW - 1, CHt - 1], outline=(20, 20, 20), width=14)
            d.text((CW / 2, CHt * 0.27), str(dist), font=f, fill=(15, 15, 15), anchor="mm")
            d.rectangle([14, CHt // 2, CW - 15, CHt - 15], fill=(250, 196, 0))
            cy, cx, w = CHt * 0.75, CW / 2, 70
            for off in (-48, 48):   # doppia freccia (chevron) verso la direzione della curva
                x0 = cx + off   # turn=+1 (sinistra): punta a sinistra
                pts = [(x0 + w * 0.5 * turn, cy - 80), (x0 - w * 0.5 * turn, cy), (x0 + w * 0.5 * turn, cy + 80)]
                d.line(pts, fill=(15, 15, 15), width=26, joint="curve")
        atlas.paste(im, ((cell % 4) * CW, (cell // 4) * CHt))
    return atlas

def tex_finish():
    """atlante 2x2 celle 1024x256: striscione ARRIVO (scacchi ai lati), scacchiera per la linea a terra,
    acciaio verniciato, lampada (emissiva di notte via CSP)."""
    W_, H_ = 1024, 256; atlas = Image.new("RGB", (W_ * 2, H_ * 2), (0, 0, 0))
    ban = Image.new("RGB", (W_, H_), (250, 250, 250)); d = ImageDraw.Draw(ban); q = H_ // 4
    for side_x in (0, W_ - 2 * q):                       # blocchi a scacchi alle estremità
        for yy in range(4):
            for xx in range(2):
                if (xx + yy) % 2 == 0: d.rectangle([side_x + xx * q, yy * q, side_x + (xx + 1) * q - 1, (yy + 1) * q - 1], fill=(15, 15, 15))
    d.rectangle([2 * q, 0, W_ - 2 * q - 1, H_ - 1], fill=(200, 16, 30))
    d.text((W_ / 2, H_ / 2), "ARRIVO", font=_font(170), fill=(255, 255, 255), anchor="mm")
    chk = Image.new("RGB", (W_, H_), (245, 245, 245)); d = ImageDraw.Draw(chk); q = H_ // 2
    for xx in range(W_ // q):
        for yy in range(2):
            if (xx + yy) % 2 == 0: d.rectangle([xx * q, yy * q, (xx + 1) * q - 1, (yy + 1) * q - 1], fill=(18, 18, 18))
    steel = Image.new("RGB", (W_, H_), (176, 178, 182))
    lamp = Image.new("RGB", (W_, H_), (255, 236, 200))
    for im, (cx, cy) in ((ban, (0, 0)), (chk, (1, 0)), (steel, (0, 1)), (lamp, (1, 1))): atlas.paste(im, (cx * W_, cy * H_))
    return atlas
FIN_CELL = {"banner": (0, 0), "checker": (1, 0), "steel": (0, 1), "lamp": (1, 1)}   # celle dell'atlante (u, v) 0.5 x 0.5

def box_mesh(c, ex, ey, ez, h, cell=None):
    """parallelepipedo centrato in c con assi ex, ey, ez (unitari) e semi-dimensioni h; normali verso l'esterno.
    cell: cella (u, v) dell'atlante tex_finish usata per tutte le facce."""
    c = np.asarray(c, float); ax = [np.asarray(e, float) for e in (ex, ey, ez)]
    u0, v0 = (cell[0] * 0.5, cell[1] * 0.5) if cell else (0.0, 0.0); du = dv = 0.5 if cell else 1.0
    V, N_, U, I = [], [], [], []
    for k_ in range(3):
        for sg in (1, -1):
            n = ax[k_] * sg; a1, a2 = ax[(k_ + 1) % 3] * h[(k_ + 1) % 3], ax[(k_ + 2) % 3] * h[(k_ + 2) % 3]
            fc = c + n * h[k_]
            q = [fc - a1 - a2, fc + a1 - a2, fc + a1 + a2, fc - a1 + a2]
            o = len(V); V += [tuple(x) for x in q]; N_ += [tuple(n)] * 4
            U += [(u0 + 0.01, v0 + dv - 0.01), (u0 + du - 0.01, v0 + dv - 0.01), (u0 + du - 0.01, v0 + 0.01), (u0 + 0.01, v0 + 0.01)]
            t1 = [o, o + 1, o + 2, o, o + 2, o + 3]
            if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n) < 0: t1 = [o, o + 2, o + 1, o, o + 3, o + 2]
            I += t1
    return V, N_, U, I

def facing_quad(c, facing, half_w, y0, y1, uv_rect, up=np.array([0, 1.0, 0])):
    """quad verticale leggibile da chi guarda verso -facing (testo non specchiato)."""
    lx = np.cross(up, facing); lx /= np.linalg.norm(lx)
    q = [c - lx * half_w + up * y0, c + lx * half_w + up * y0, c + lx * half_w + up * y1, c - lx * half_w + up * y1]
    u0, v0, u1, v1 = uv_rect
    U = [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]
    t1 = [0, 1, 2, 0, 2, 3]
    if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), facing) < 0: t1 = [0, 2, 1, 0, 3, 2]
    return [tuple(x) for x in q], [tuple(facing)] * 4, U, t1

TREE_ATLAS = None   # {"cols", "rows", "ratio"} se esiste l'atlante renderizzato da genera_alberi.py
TREE_FALLBACK = {0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 2, 6: 3, 7: 0}   # varianti -> atlante generato 2x2
def tex_trees():
    global TREE_ATLAS
    f = os.path.join(TEXDIR, "trees_atlas.png")
    if os.path.exists(f) and os.path.exists(f[:-4] + ".json"):
        TREE_ATLAS = json.load(open(f[:-4] + ".json")); return Image.open(f).convert("RGBA")
    return tex_tree_atlas()

def tex_tree_atlas(K=2):
    S = 512; atlas = Image.new("RGBA", (S * 2 * K, S * 2 * K), (0, 0, 0, 0))   # disegno a 512 px, reso a 512*K
    def tree(kind, seed):
        r = np.random.default_rng(seed)
        im = Image.new("RGBA", (S * K, S * K), (0, 0, 0, 0)); d = ScaledDraw(im, K)
        if kind == "cypress":
            d.rectangle([248, 460, 264, 512], fill=(70, 52, 38, 255))
            for _ in range(2600):
                y = r.uniform(10, 480); half = 70 * math.sin(math.pi * min(1, (y - 10) / 470) ** 0.8) + 4
                x = 256 + r.normal(0, half / 2)
                if abs(x - 256) > half: continue
                g = r.uniform(0.6, 1.0) * (0.6 + 0.4 * (1 - y / 512))
                d.ellipse([x - 6, y - 8, x + 6, y + 8], fill=(int(30 * g), int(62 * g), int(30 * g), 255))
            return im
        olive = kind == "olive"
        d.polygon([(240, 512), (272, 512), (266, 300), (250, 300)], fill=(84, 66, 50, 255))
        for _ in range(6):
            a = r.uniform(-2.4, -0.7); L = r.uniform(80, 150)
            d.line([256, 330, 256 + math.cos(a) * L, 330 + math.sin(a) * L], fill=(80, 62, 48, 255), width=8)
        cx, cy, rx, ry = 256, (230 if olive else 200), (230 if olive else 205), (150 if olive else 190)
        base = np.array((96, 110, 78) if olive else ((52, 86, 34) if kind == "broad1" else (64, 92, 40)), float)
        blobs = r.normal(0, 1, (60, 2)) * [rx * 0.45, ry * 0.4] + [cx, cy]
        for _ in range(5000):
            b = blobs[r.integers(len(blobs))]
            x, y = b + r.normal(0, 1, 2) * [rx * 0.22, ry * 0.22]
            if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 > 1: continue
            shade = 0.55 + 0.45 * (1 - (y - cy + ry) / (2 * ry)) + r.uniform(-0.15, 0.15)
            c = np.clip(base * shade, 0, 255).astype(int)
            s = r.uniform(5, 11)
            d.ellipse([x - s, y - s * 0.8, x + s, y + s * 0.8], fill=(*c, 255))
        return im
    for k, (kind, seed) in enumerate([("broad1", 1), ("broad2", 2), ("cypress", 3), ("olive", 4)]):
        atlas.paste(tree(kind, seed), ((k % 2) * S * K, (k // 2) * S * K))
    a = np.asarray(atlas).copy(); a[..., 3] = np.where(a[..., 3] > 128, 255, 0)
    # riempie il colore dei pixel trasparenti per evitare aloni neri nei mipmap
    rgb = Image.fromarray(a[..., :3]).filter(ImageFilter.MaxFilter(8 * K + 1))
    out = np.asarray(rgb).copy(); m = a[..., 3] > 0; out[m] = a[..., :3][m]
    return Image.fromarray(np.dstack([out, a[..., 3]]).astype(np.uint8), "RGBA")

# ============================================================================ KN5
class KN5:
    def __init__(self):
        self.textures, self.materials, self.nodes = [], [], []
    @staticmethod
    def s(x):
        b = x.encode("latin1"); return struct.pack("<i", len(b)) + b
    def tex(self, name, data): self.textures.append((name, data)); return name
    def mat(self, name, texs, shader="ksPerPixel", amb=0.4, dif=0.6, spec=0.05, sexp=10, alphatest=False, extra=()):
        props = [("ksAmbient", amb), ("ksDiffuse", dif), ("ksSpecular", spec), ("ksSpecularEXP", sexp),
                 ("ksEmissive", 0.0), ("ksAlphaRef", 0.5 if alphatest else 0.0), *extra]
        self.materials.append((name, shader, alphatest, props, texs)); return len(self.materials) - 1
    def dummy(self, name, m): self.nodes.append((1, name, m))
    def mesh(self, name, v, n, uv, idx, mat, lod_out=0.0, shadows=True, visible=True):
        self.nodes.append((2, name, (v, n, uv, idx, mat, lod_out, shadows, visible)))
    def save(self, path, root):
        # AC risolve le superfici fisiche per nome: nomi duplicati => collisioni perse
        dup = [n for n, c in collections.Counter(n for _, n, _ in self.nodes).items() if c > 1]
        assert not dup, f"nomi di nodo duplicati: {sorted(dup)[:10]}"
        o = bytearray(b"sc6969" + struct.pack("<ii", 6, 0))
        o += struct.pack("<i", len(self.textures))
        for n, d in self.textures: o += struct.pack("<i", 1) + self.s(n) + struct.pack("<i", len(d)) + d
        o += struct.pack("<i", len(self.materials))
        for name, sh, at, props, texs in self.materials:
            o += self.s(name) + self.s(sh) + bytes([0, 1 if at else 0]) + struct.pack("<i", 0)
            o += struct.pack("<i", len(props))
            for pn, pv in props:   # valore scalare + vec2 + vec3 + vec4; ksEmissive è un colore (vec3)
                v3 = (pv, pv, pv) if pn == "ksEmissive" else (0, 0, 0)
                o += self.s(pn) + struct.pack("<f2f3f4f", pv, 0, 0, *v3, 0, 0, 0, 0)
            o += struct.pack("<i", len(texs))
            for slot, (sn, tn) in enumerate(texs): o += self.s(sn) + struct.pack("<i", slot) + self.s(tn)
        o += struct.pack("<i", 1) + self.s(root) + struct.pack("<i", len(self.nodes)) + b"\1"
        o += struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
        for kind, name, data in self.nodes:
            if kind == 1:
                o += struct.pack("<i", 1) + self.s(name) + struct.pack("<i", 0) + b"\1" + struct.pack("<16f", *data)
                continue
            v, n, uv, idx, mat, lod_out, shadows, visible = data
            tan = np.zeros_like(v); tan[:, 0] = 1
            # UV piccole: con valori di migliaia la GPU perde precisione e la texture risulta sgranata.
            # Lo spostamento intero è invisibile perché le texture si ripetono.
            uv = uv - np.floor(uv.min(0))
            o += struct.pack("<i", 2) + self.s(name) + struct.pack("<i", 0) + b"\1"
            # 'visible' False => isRenderable = 0. isVisible resta sempre 1: AC esclude dalla fisica i nodi
            # con isVisible = 0 (era la causa dei guardrail/muri invisibili attraversabili)
            o += bytes([1 if shadows else 0, 1, 0]) + struct.pack("<i", len(v))
            o += np.concatenate([v, n, uv, tan], 1).astype("<f4").tobytes()
            o += struct.pack("<i", len(idx)) + np.asarray(idx).astype("<u2").tobytes()
            c = (v.min(0) + v.max(0)) / 2; r = float(np.linalg.norm(v - c, axis=1).max())
            o += struct.pack("<ii", mat, 0) + struct.pack("<ff", 0.0, lod_out) + struct.pack("<4f", *c, r) + bytes([1 if visible else 0])
        with open(path, "wb") as f: f.write(bytes(o))

class Batch:
    """Accumula geometria per (nome, materiale) e la divide in mesh < 65k vertici."""
    def __init__(self, k): self.k, self.buf = k, {}
    def add(self, key, mat, v, n, uv, idx, lod=0.0, shadows=True, visible=True):
        lst = self.buf.setdefault((key, mat, lod, shadows, visible), [[]])
        cur = lst[-1]
        cnt = sum(len(x[0]) for x in cur)
        if cnt + len(v) > 65000 and cur: lst.append([]); cur = lst[-1]
        cur.append((np.asarray(v, np.float32), np.asarray(n, np.float32), np.asarray(uv, np.float32), np.asarray(idx)))
    def flush(self):
        nmesh = 0
        nmat = {}   # materiali per chiave: con più materiali il nome deve includerne l'indice
        for (key, mat, lod, shadows, vis) in self.buf: nmat[key] = nmat.get(key, 0) + 1
        for (key, mat, lod, shadows, vis), parts in self.buf.items():
            if nmat[key] > 1: key = f"{key}_m{mat}"
            for pi, part in enumerate(parts):
                if not part: continue
                off = 0; V, N, U, I = [], [], [], []
                for v, n, uv, idx in part:
                    V.append(v); N.append(n); U.append(uv); I.append(idx + off); off += len(v)
                self.k.mesh(f"{key}_{pi}", np.concatenate(V), np.concatenate(N), np.concatenate(U),
                            np.concatenate(I), mat, lod, shadows, vis); nmesh += 1
        return nmesh

def dummy_matrix(pos, fwd, up=(0, 1, 0)):
    f = np.array(fwd, float); f /= np.linalg.norm(f)
    x = np.cross(up, f); x /= np.linalg.norm(x); u = np.cross(f, x)
    return [*x, 0, *u, 0, *f, 0, *pos, 1]

# ============================================================================ dati
class Geo:
    def __init__(self, lat0, lon0): self.lat0, self.lon0 = lat0, lon0; self.c = math.cos(math.radians(lat0))
    def to_xz(self, lat, lon):
        lat = np.asarray(lat, float); lon = np.asarray(lon, float)
        return np.radians(lon - self.lon0) * R_EARTH * self.c, -np.radians(lat - self.lat0) * R_EARTH
    def to_ll(self, x, z):
        return self.lat0 + np.degrees(-np.asarray(z) / R_EARTH), self.lon0 + np.degrees(np.asarray(x) / (R_EARTH * self.c))

class SAT:
    """mosaico satellitare RGB da tessere web-mercator NN_x_y.jpg (vedi scarica_satellite.py)."""
    def __init__(self, folder):
        tiles = {}
        for f in glob.glob(os.path.join(folder, "*.jpg")):
            z, x, y = map(int, os.path.basename(f)[:-4].split("_")); tiles[(x, y)] = f; self.z = z
        xs = sorted({k[0] for k in tiles}); ys = sorted({k[1] for k in tiles})
        self.x0, self.y0 = xs[0], ys[0]
        self.A = np.zeros((len(ys) * 256, len(xs) * 256, 3), np.uint8)
        for (x, y), f in tiles.items():
            self.A[(y - self.y0) * 256:(y - self.y0 + 1) * 256, (x - self.x0) * 256:(x - self.x0 + 1) * 256] = \
                np.asarray(Image.open(f).convert("RGB"))
    def __call__(self, lat, lon):
        n = 2 ** self.z * 256
        gx = (np.ravel(lon) + 180) / 360 * n - self.x0 * 256 - 0.5
        gy = (1 - np.arcsinh(np.tan(np.radians(np.ravel(lat)))) / np.pi) / 2 * n - self.y0 * 256 - 0.5
        out = np.stack([map_coordinates(self.A[..., c], [gy, gx], order=1, mode="nearest", output=np.float32)
                        for c in range(3)], -1)
        return out.reshape(*np.shape(lat), 3)

SAT_CREDIT = ("Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH "
              "(Contains modified Copernicus Sentinel data 2016), CC BY 4.0")

class DEM:
    def __init__(self, folder):
        tiles = {}
        for f in glob.glob(os.path.join(folder, "*.png")):
            z, x, y = map(int, os.path.basename(f)[:-4].split("_")); tiles[(x, y)] = f; self.z = z
        xs = sorted({k[0] for k in tiles}); ys = sorted({k[1] for k in tiles})
        self.x0, self.y0 = xs[0], ys[0]
        A = np.zeros((len(ys) * 256, len(xs) * 256), np.float32)
        for (x, y), f in tiles.items():
            a = np.asarray(Image.open(f).convert("RGB"), np.float32)
            A[(y - self.y0) * 256:(y - self.y0 + 1) * 256, (x - self.x0) * 256:(x - self.x0 + 1) * 256] = \
                a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        self.A = gaussian_filter(A, 1.2)
        self.scale, self.ref = 1.0, 0.0   # esagerazione verticale attorno alla quota ref
    def __call__(self, lat, lon, scale=None):
        n = 2 ** self.z * 256
        gx = (np.asarray(lon) + 180) / 360 * n - self.x0 * 256 - 0.5
        gy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - self.y0 * 256 - 0.5
        h = map_coordinates(self.A, [np.ravel(gy), np.ravel(gx)], order=1, mode="nearest").reshape(np.shape(lat))
        sc = self.scale if scale is None else np.reshape(scale, np.shape(h))
        return self.ref + (h - self.ref) * sc
    def covers(self, lat, lon):
        n = 2 ** self.z * 256
        gx = (np.asarray(lon) + 180) / 360 * n - self.x0 * 256
        gy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - self.y0 * 256
        return (gx > 2) & (gy > 2) & (gx < self.A.shape[1] - 2) & (gy < self.A.shape[0] - 2)

def load_route(path):
    d = json.load(open(path))
    if d.get("type") == "FeatureCollection": d = d["features"][0]
    g = d.get("geometry", d); c = g["coordinates"]
    if g["type"] == "MultiLineString": c = [p for l in c for p in l]
    out = []
    for p in c:
        if not out or (p[0], p[1]) != (out[-1][0], out[-1][1]): out.append(p)
    return out

def assemble_rings(ways):
    """unisce segmenti (liste di punti) in anelli chiusi."""
    ways = [list(w) for w in ways if len(w) >= 2]; rings = []
    while ways:
        cur = ways.pop(0)
        changed = True
        while cur[0] != cur[-1] and changed:
            changed = False
            for i, w in enumerate(ways):
                if w[0] == cur[-1]: cur += w[1:]
                elif w[-1] == cur[-1]: cur += w[::-1][1:]
                elif w[-1] == cur[0]: cur = w[:-1] + cur
                elif w[0] == cur[0]: cur = w[::-1][:-1] + cur
                else: continue
                ways.pop(i); changed = True; break
        if len(cur) >= 4: rings.append(cur)
    return rings

LANDCLASS = {  # 0 prato, 1 campo, 2 bosco, 3 urbano, 4 acqua, 5 macchia, 6 frutteto/oliveto, 7 edificio, 8 strada
    ("landuse", "farmland"): 1, ("landuse", "meadow"): 1, ("landuse", "grass"): 0, ("landuse", "village_green"): 0,
    ("landuse", "forest"): 2, ("natural", "wood"): 2,
    ("landuse", "residential"): 3, ("landuse", "industrial"): 3, ("landuse", "commercial"): 3, ("landuse", "retail"): 3,
    ("landuse", "cemetery"): 3, ("landuse", "quarry"): 3, ("landuse", "railway"): 3, ("landuse", "farmyard"): 3,
    ("landuse", "construction"): 3,
    ("landuse", "reservoir"): 4, ("landuse", "basin"): 4, ("natural", "water"): 4,
    ("natural", "scrub"): 5, ("natural", "heath"): 5, ("natural", "grassland"): 0,
    ("landuse", "orchard"): 6, ("landuse", "vineyard"): 6,
}
DRAW_ORDER = [3, 1, 0, 6, 5, 2, 4]
ROAD_W = {"motorway": 10, "trunk": 8, "primary": 7, "secondary": 6.5, "tertiary": 6, "unclassified": 5,
          "residential": 5, "living_street": 4.5, "service": 3.5, "road": 5, "track": 3,
          "motorway_link": 5, "trunk_link": 5, "primary_link": 5, "secondary_link": 5, "tertiary_link": 5}

def parse_width(t, hw):
    w = t.get("width")
    if w:
        m = re.match(r"\s*([\d.]+)", w.replace(",", "."))
        if m:
            v = float(m.group(1))
            if 2.5 <= v <= 14: return v
    if hw in ROAD_W: return ROAD_W[hw]
    return None

# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("geojson"); ap.add_argument("out")
    ap.add_argument("--dem", required=True); ap.add_argument("--osm", required=True)
    ap.add_argument("--dem-far", default=None, help="tile terrarium a bassa risoluzione per l'orizzonte")
    ap.add_argument("--name", default="tracciolino"); ap.add_argument("--title", default="Roccasecca - Casalvieri")
    ap.add_argument("--max-trees", type=int, default=70000)
    ap.add_argument("--dbgt-comuni", default="Castrocielo, Esperia, Pontecorvo, Roccasecca",
                    help="comuni con edifici DBGT Regione Lazio (per CREDITS.md)")
    ap.add_argument("--max-grade", type=float, default=14.0,
                    help="pendenza massima della strada in %% (0 = nessun limite); i tratti più ripidi vengono addolciti")
    ap.add_argument("--buildings", default=None,
                    help="GeoJSON di edifici Overture Maps (sostituisce gli edifici OSM)")
    ap.add_argument("--width-scale", type=float, default=1.2705,
                    help="fattore di allargamento della carreggiata rispetto a OSM")
    ap.add_argument("--vscale", type=float, default=1.0,
                    help="esagerazione verticale del rilievo (1 = reale) per strada e terreno vicino")
    ap.add_argument("--sat", default=None,
                    help="tessere Sentinel-2 cloudless 2016 (scarica_satellite.py): colori reali di terreno e montagne")
    ap.add_argument("--vscale-far", type=float, default=1.0,
                    help="esagerazione verticale delle montagne sullo sfondo: si passa gradualmente da --vscale "
                         f"a questo valore tra {VFADE[0]:.0f} e {VFADE[1]:.0f} m dalla strada")
    a = ap.parse_args()

    route = load_route(a.geojson)
    lat0 = float(np.mean([p[1] for p in route])); lon0 = float(np.mean([p[0] for p in route]))
    geo = Geo(lat0, lon0); dem = DEM(a.dem)
    def vs(d):   # esagerazione verticale in funzione della distanza dalla strada
        t = np.clip((np.asarray(d, float) - VFADE[0]) / (VFADE[1] - VFADE[0]), 0, 1); t = t * t * (3 - 2 * t)
        return a.vscale + (a.vscale_far - a.vscale) * t
    def dem_xz(x, z, d=None): return dem(*geo.to_ll(x, z), scale=None if d is None else vs(d))
    if a.vscale != 1.0 or a.vscale_far != 1.0:   # scala attorno al punto più basso del percorso: la quota minima resta reale
        dem.ref = float(dem(np.array([p[1] for p in route]), np.array([p[0] for p in route])).min())
        dem.scale = a.vscale
        print(f"esagerazione verticale x{a.vscale:g} vicino alla strada, x{a.vscale_far:g} sullo sfondo (riferimento {dem.ref:.0f} m)")
    osm = json.load(open(a.osm))["elements"]

    # ------------------------------------------------------------- tracciato in pianta
    rx, rz = geo.to_xz([p[1] for p in route], [p[0] for p in route])
    STEP = 2.0
    P2 = resample(np.stack([rx, rz], 1), STEP)
    P2 = resample(smooth1d(P2, 6.0, STEP), STEP)
    seg = np.linalg.norm(np.diff(P2, axis=0), axis=1); S = np.concatenate([[0], np.cumsum(seg)]); L = S[-1]
    N = len(P2)

    # ------------------------------------------------------------- abbinamento con le strade OSM
    hw_ways = [e for e in osm if e["type"] == "way" and "highway" in e.get("tags", {}) and "geometry" in e]
    car = [e for e in hw_ways if e["tags"]["highway"] in ROAD_W]
    seg_pts, seg_dir, seg_way = [], [], []
    for wi, e in enumerate(car):
        x, z = geo.to_xz([g["lat"] for g in e["geometry"]], [g["lon"] for g in e["geometry"]])
        p = np.stack([x, z], 1)
        for i in range(len(p) - 1):
            d = p[i + 1] - p[i]; l = np.linalg.norm(d)
            if l < 1e-3: continue
            k = max(1, int(l / 2))
            for t in np.linspace(0, 1, k + 1)[:-1]:
                seg_pts.append(p[i] + d * t); seg_dir.append(d / l); seg_way.append(wi)
    seg_pts = np.array(seg_pts); seg_dir = np.array(seg_dir); seg_way = np.array(seg_way)
    ktree = cKDTree(seg_pts)
    tang = np.gradient(P2, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    dd, ii = ktree.query(P2, k=8, distance_upper_bound=12)
    match = np.full(N, -1)
    for n in range(N):
        best = None
        for d_, i_ in zip(dd[n], ii[n]):
            if not np.isfinite(d_): break
            if abs(np.dot(seg_dir[i_], tang[n])) > 0.85: best = seg_way[i_]; break
        match[n] = -1 if best is None else best
    matched_ways = set(match[match >= 0].tolist())
    print(f"campioni abbinati a OSM: {np.mean(match >= 0) * 100:.0f}%")
    width = np.full(N, np.nan); bridge = np.zeros(N, bool); tunnel = np.zeros(N, bool)
    types = {}
    for n in range(N):
        if match[n] < 0: continue
        t = car[match[n]]["tags"]; w = parse_width(t, t["highway"])
        if t.get("lanes") and w: w = max(w, 3.0 * int((re.match(r"\d+", t["lanes"]) or re.match("1", "1")).group()))
        width[n] = w if w else np.nan
        bridge[n] = t.get("bridge", "no") not in ("no",); tunnel[n] = t.get("tunnel", "no") not in ("no",)
        types[t["highway"]] = types.get(t["highway"], 0) + 1
    print("tipi di strada lungo il percorso:", {k: f"{v * STEP / 1000:.1f} km" for k, v in types.items()})
    print(f"ponti: {bridge.sum() * STEP:.0f} m, gallerie: {tunnel.sum() * STEP:.0f} m")
    for mk, nmk in ((bridge, "ponte"), (tunnel, "galleria")):
        ed = np.flatnonzero(np.diff(np.concatenate([[0], mk.astype(int), [0]])))
        for b0, b1 in zip(ed[::2], ed[1::2]): print(f"  {nmk}: {b0 * STEP:.0f}-{b1 * STEP:.0f} m")
    idxs = np.arange(N); ok = np.isfinite(width)
    width = np.interp(idxs, idxs[ok], width[ok]) if ok.any() else np.full(N, 6.0)
    width = np.clip(smooth1d(width, 40, STEP), 4.5, 9.0)
    width *= a.width_scale
    HW = width / 2

    # ------------------------------------------------------------- profilo altimetrico
    Y = dem_xz(P2[:, 0], P2[:, 1])
    raw_Y = Y.copy()
    for mask in (bridge | tunnel,):
        m = mask.copy()
        # allarga di 10 m per includere le spalle
        m = np.convolve(m.astype(float), np.ones(11), "same") > 0
        if m.any(): Y[m] = np.interp(idxs[m], idxs[~m], Y[~m])
    Y = smooth1d(Y, 35.0, STEP)
    if a.max_grade > 0:
        # margine del 5%: la smussatura finale (gaussiana) non aumenta la pendenza massima
        Yc = smooth1d(limit_grade(Y, a.max_grade * 0.95, STEP), 15.0, STEP)
        dv = Yc - Y
        print(f"pendenza limitata a {a.max_grade:g}%: scostamento dal terreno max {np.abs(dv).max():.1f} m "
              f"(trincea {-dv.min():.1f} m, rilevato {dv.max():.1f} m), tratti modificati {(np.abs(dv) > 0.5).sum() * STEP:.0f} m")
        Y = Yc
    # estremità: la pendenza cala linearmente a zero negli ultimi FLAT_END m (raccordo con le rotonde piane)
    M = int(FLAT_END / STEP)
    for rev_ in (False, True):
        y_ = Y[::-1] if rev_ else Y     # vista: le modifiche valgono anche per Y
        s0 = (y_[M + 1] - y_[M - 1]) / (2 * STEP); t_ = (M - np.arange(M + 1)) * STEP   # t_: distanza dal punto M verso l'estremità
        y_[:M + 1] = y_[M] - s0 * t_ + s0 * t_ * t_ / (2 * M * STEP)                    # dy/dt = -s0 (1 - t / FLAT_END)
    g_ = np.abs(np.diff(smooth1d(Y, 10, STEP))) / STEP * 100
    for j in np.argsort(g_)[::-1][:1]: print(f"  pendenza max {g_[j]:.1f}% a {j * STEP:.0f} m")
    base = Y.min() - 5
    Y -= base
    grade = np.diff(Y) / STEP * 100
    print(f"dislivello: {Y.max() - Y.min():.0f} m, pendenza max ~{np.abs(smooth1d(grade, 10, STEP)).max():.1f}%")
    P = np.stack([P2[:, 0], Y, P2[:, 1]], 1)

    d3 = np.gradient(P, axis=0); fwd = d3 / np.linalg.norm(d3, axis=1, keepdims=True)
    flat = np.stack([fwd[:, 0], np.zeros(N), fwd[:, 2]], 1); flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    side = np.cross([0, 1, 0], flat)
    nrm = np.cross(fwd, side); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    # albero KD sul tracciato fine (1 m) per distanze
    Pf = resample(np.concatenate([P, HW[:, None], bridge[:, None].astype(float)], 1), 1.0)
    rtree = cKDTree(Pf[:, [0, 2]])

    # ------------------------------------------------------------- rotonde ai due capi (in pianta)
    import shapely
    from shapely.geometry import Point, Polygon as SPolygon, LineString as SLine
    from shapely.ops import linemerge
    rings = []
    for nm, e_, sgn_f in (("A", 0, -1), ("B", N - 1, 1)):   # A: dietro la partenza dell'andata, B: oltre l'arrivo
        E2 = P[e_, [0, 2]]; fo = flat[e_, [0, 2]] * sgn_f; fo /= np.linalg.norm(fo)
        lat = np.array([fo[1], -fo[0]]); hw_ = float(HW[e_])
        C = E2 + fo * (RING_STUB + RING_RO)
        rect = SPolygon([E2 - fo * 30 + lat * hw_, C + lat * hw_, C - lat * hw_, E2 - fo * 30 - lat * hw_])
        full = rect.union(Point(C).buffer(RING_RO, quad_segs=48)).buffer(RING_FILLET, quad_segs=16).buffer(-RING_FILLET, quad_segs=16)
        half = SPolygon([E2 + lat * 400, E2 + lat * 400 + fo * 400, E2 - lat * 400 + fo * 400, E2 - lat * 400])
        island = Point(C).buffer(RING_RI, quad_segs=48)
        disc = full.intersection(half)                       # area pavimentata + isola, oltre la fine della strada
        paved = disc.difference(island)
        edge = full.exterior.intersection(half)             # bordo esterno: da un lato della strada all'altro
        if edge.geom_type != "LineString": edge = linemerge(edge)   # shapely 2: linemerge rifiuta una LineString singola
        assert edge.geom_type == "LineString", edge.geom_type
        ep = resample(np.asarray(edge.coords), 2.0)
        if np.dot(ep[0] - E2, lat) < 0: ep = ep[::-1]       # parte dal lato +lat
        # rotonda staccata dal resto della strada
        far_road = np.ones(len(Pf), bool)
        if e_ == 0: far_road[:150] = False      # Pf è campionato a 1 m: esclusi i 150 m attaccati alla rotonda
        else: far_road[-150:] = False
        dmin = shapely.distance(disc, shapely.points(Pf[far_road][:, [0, 2]])).min()
        print(f"rotonda {nm}: quota {P[e_, 1]:.1f} m, distanza dal resto della strada {dmin:.0f} m")
        if dmin < 15: print(f"  ATTENZIONE: rotonda {nm} troppo vicina alla strada")
        rings.append(dict(nm=nm, e=e_, E=E2, fo=fo, lat=lat, hw=hw_, C=C, y=float(P[e_, 1]), disc=disc, paved=paved,
                          edge=ep, bbox=(C - RING_RO - 70, C + RING_RO + 70)))

    def ring_crown(R, x, z):
        """colmo della strada (+4 cm al centro) che si raccorda a zero nei primi 8 m oltre la fine."""
        q = np.stack([x, z], -1) - R["E"]; al = q @ R["fo"]; la = np.abs(q @ R["lat"])
        return 0.04 * np.clip(1 - la / R["hw"], 0, 1) * np.clip(1 - al / 8.0, 0, 1)

    def ring_dist(x, z, key="disc"):
        """distanza (m) dall'area delle rotonde (inf lontano)."""
        x = np.ravel(np.asarray(x, float)); z = np.ravel(np.asarray(z, float)); out = np.full(len(x), np.inf)
        for R in rings:
            (bx0, bz0), (bx1, bz1) = R["bbox"]; m = (x > bx0) & (x < bx1) & (z > bz0) & (z < bz1)
            if m.any(): out[m] = np.minimum(out[m], shapely.distance(R[key], shapely.points(x[m], z[m])))
        return out

    def road_proj(q):
        """proiezione di punti (x,z) sul tracciato: distanza e quota/semilarghezza interpolate sul segmento."""
        _, i = rtree.query(q)
        best_d = np.full(len(q), np.inf); best_y = np.zeros(len(q)); best_w = np.zeros(len(q))
        for j0 in (np.maximum(i - 1, 0), i):
            j1 = np.minimum(j0 + 1, len(Pf) - 1)
            a_, b_ = Pf[j0][:, [0, 2]], Pf[j1][:, [0, 2]]; ab = b_ - a_
            t = np.clip(np.einsum("ij,ij->i", q - a_, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
            dd = np.linalg.norm(q - (a_ + ab * t[:, None]), axis=1)
            m = dd < best_d
            best_d[m] = dd[m]
            best_y[m] = (Pf[j0, 1] + (Pf[j1, 1] - Pf[j0, 1]) * t)[m]
            best_w[m] = (Pf[j0, 3] + (Pf[j1, 3] - Pf[j0, 3]) * t)[m]
        return best_d, best_y, best_w, i

    # ------------------------------------------------------------- fiumi e torrenti: livello dell'acqua e alveo
    # livello dal DEM (minimo in sezione), mai crescente verso valle (in OSM il verso della way è quello della corrente).
    # Ordine: prima i corsi più larghi; un affluente si ferma al bordo dell'acqua in cui sfocia e non scende sotto il suo livello.
    wways = [e for e in osm if e["type"] == "way" and e.get("tags", {}).get("waterway") in WATER_W and "geometry" in e
             and e["tags"].get("tunnel", "no") == "no"]
    wways.sort(key=lambda e: (-(parse_width(e["tags"], None) or WATER_W[e["tags"]["waterway"]]), -len(e["geometry"])))
    riv_P, riv_lvl, riv_hw = [], [], []
    stats = collections.defaultdict(float)
    for e in wways:
        t = e["tags"]; kind = t["waterway"]
        x, z = geo.to_xz([g["lat"] for g in e["geometry"]], [g["lon"] for g in e["geometry"]])
        c2 = resample(np.stack([x, z], 1), RIVER_STEP)
        if len(c2) >= 8: c2 = resample(smooth1d(c2, 8.0 if kind == "river" else 4.0, RIVER_STEP), RIVER_STEP)
        la_, lo_ = geo.to_ll(c2[:, 0], c2[:, 1]); cov = dem.covers(la_, lo_)
        if cov.sum() < 5: continue
        c2 = c2[np.flatnonzero(cov)[0]:np.flatnonzero(cov)[-1] + 1]
        w_ = parse_width(t, None) or WATER_W[kind]
        # tratti dentro corsi d'acqua già posati (confluenze): tolti, il resto in pezzi contigui;
        # livello minimo alla confluenza = quello del corso ricevente
        pieces = [(c2, -np.inf)]
        if riv_P:
            prevP, prevL, prevH = np.concatenate(riv_P), np.concatenate(riv_lvl), np.concatenate(riv_hw)
            dp, ip = cKDTree(prevP).query(c2)
            wet = dp < prevH[ip] + 0.5      # l'acqua dell'affluente arriva dentro quella del ricevente
            if wet.any():
                keep = np.flatnonzero(~wet)
                runs = np.split(keep, np.where(np.diff(keep) != 1)[0] + 1) if len(keep) else []
                pieces = []
                for r_ in runs:
                    if len(r_) < 5: continue
                    nb = [k_ for k_ in (r_[-1] + 1,) if k_ < len(c2) and wet[k_]]   # solo se sfocia a valle
                    pieces.append((c2[r_], float(max(prevL[ip[k_]] for k_ in nb)) + 0.05 if nb else -np.inf))   # +5 cm: niente z-fighting
        for c2, floor_ in pieces:
            tg = np.gradient(c2, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
            gmin = np.full(len(c2), np.inf); ro = 20.0 if kind == "river" else 6.0
            for off in np.linspace(-ro, ro, 9):
                q = c2 + nr * off; dq, _ = rtree.query(q)
                gmin = np.minimum(gmin, dem_xz(q[:, 0], q[:, 1], dq) - base)
            # nelle gole il DEM sbaglia per eccesso (fondovalle stretto riempito): adattamento spostato verso il basso
            # (i punti sotto il profilo pesano RIVER_LOWW volte), meglio una gola scavata che un argine artificiale
            lvl = isotonic_dec(gmin)
            if kind == "river":
                for _ in range(8): lvl = isotonic_dec(gmin, np.where(gmin < lvl, RIVER_LOWW, 1.0))
            if len(lvl) > 8: lvl = smooth1d(lvl, 30.0 if kind == "river" else 10.0, RIVER_STEP)
            # sotto i ponti della strada principale: pelo dell'acqua almeno 4 m sotto l'impalcato, raccordo al 5% (torrenti 40%)
            if bridge.any():
                dbr, ibr = cKDTree(c2).query(P[bridge][:, [0, 2]])
                for dq, iq, yq in zip(dbr, ibr, P[bridge][:, 1]):
                    if dq < w_ / 2 + 2: lvl = np.minimum(lvl, yq - DECK - 4.0 + np.abs(np.arange(len(c2)) - iq) * RIVER_STEP * (0.05 if kind == "river" else 0.4))
            lvl = np.maximum(np.minimum.accumulate(lvl), floor_)
            if kind != "river":
                # torrenti: l'acqua solo dove il livello sta entro STREAM_TOL m dal terreno reale (altrove "sotterraneo":
                # la traccia OSM attraversa dossi del DEM e scavare trincee nei versanti sarebbe peggio)
                ok_ = np.abs(gmin - lvl) < STREAM_TOL
                runs = [r_ for r_ in np.split(np.flatnonzero(ok_), np.where(np.diff(np.flatnonzero(ok_)) != 1)[0] + 1) if len(r_) >= 10]
                for r_ in runs:
                    riv_P.append(c2[r_]); riv_lvl.append(lvl[r_]); riv_hw.append(np.full(len(r_), w_ / 2))
                    stats["n"] += 1; stats["km"] += len(r_) * RIVER_STEP / 1000
                stats["tot"] += len(c2) * RIVER_STEP / 1000
                continue
            riv_P.append(c2); riv_lvl.append(lvl); riv_hw.append(np.full(len(c2), w_ / 2))
            if kind == "river":
                print(f"fiume {t.get('name', e['id'])}: {len(c2) * RIVER_STEP / 1000:.1f} km nel DEM, larghezza {w_:.0f} m, "
                      f"livello {lvl[0]:.1f} -> {lvl[-1]:.1f} m")
    if stats: print(f"torrenti: {stats['tot']:.1f} km nel DEM, con acqua {stats['km']:.1f} km in {int(stats['n'])} tratti, larghezza {WATER_W['stream']:.0f} m")
    if riv_P:
        riv_seg = [np.full(len(p), i) for i, p in enumerate(riv_P)]
        riv_P, riv_lvl, riv_hw, riv_seg = (np.concatenate(v) for v in (riv_P, riv_lvl, riv_hw, riv_seg))
        riv_dep = np.minimum(1.0, 0.4 * riv_hw)          # profondità dell'alveo sotto il pelo dell'acqua (oltre 0.3 m)
        wtree = cKDTree(riv_P)
    else:
        wtree = None

    def river_carve(xr, zr, h, e_bl, brg):
        """alveo: entro il bordo dell'acqua (hw + 3 m) il terreno segue esattamente il profilo dell'alveo
        (fondo 1.3 m sotto il pelo dell'acqua, sponde a 45°); oltre resta tra la sponda che sale a 45° e un
        argine che scende a 45°: il DEM nelle gole oscilla di decine di metri, così l'acqua non resta sospesa
        né scava canyon. Mai sotto la strada o le rotonde (e_bl < 4 m); sotto i ponti sempre."""
        if wtree is None: return h
        dw, iw = wtree.query(np.stack([xr, zr], 1), distance_upper_bound=RIVER_REACH)
        m = np.flatnonzero(np.isfinite(dw))
        if not len(m): return h
        dr, lv, hwr, dep = dw[m], riv_lvl[iw[m]], riv_hw[iw[m]], riv_dep[iw[m]]
        top = lv - 0.3 - dep * np.clip(1 - (dr / hwr) ** 2, 0, 1) + np.maximum(dr - hwr, 0) * 1.0
        bot = np.where(dr <= hwr + 3, top, lv + 2.7 - (dr - hwr - 3) * 1.0)
        wgt = np.where(brg[m], 1.0, np.clip((e_bl[m] - 4.0) / 6.0, 0, 1))
        h = h.copy(); h[m] += wgt * (np.clip(h[m], bot, top) - h[m])
        return h

    def H(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        d, ry, hw, i = road_proj(np.stack([x.ravel(), z.ravel()], 1))
        g = dem_xz(x.ravel(), z.ravel(), d) - base
        # e_in: distanza dal bordo dell'asfalto; e_bl: distanza dalla zona spianata (strada, o rotonda con l'isola)
        e_in = d - hw; e_bl = e_in.copy(); yr = ry.copy(); brg = Pf[i, 4] > 0.5
        xr, zr = x.ravel(), z.ravel()
        for R in rings:
            (bx0, bz0), (bx1, bz1) = R["bbox"]; m = np.flatnonzero((xr > bx0) & (xr < bx1) & (zr > bz0) & (zr < bz1))
            if not len(m): continue
            pts = shapely.points(xr[m], zr[m])
            eb = shapely.distance(R["disc"], pts); sel = eb < e_bl[m]; m = m[sel]
            e_in[m] = shapely.distance(R["paved"], pts[sel]); e_bl[m] = eb[sel]; yr[m] = R["y"]; brg[m] = False
        # sotto l'asfalto il terreno resta nascosto (-0.35); oltre la banchina sale a -ROAD_DROP
        inner = yr - 0.35 + (0.35 - ROAD_DROP) * np.clip(e_in / 2.5, 0, 1)
        t = np.clip((e_bl - 3.5) / 35.0, 0, 1); t = t * t * (3 - 2 * t)
        h = np.where(e_in < 2.5, inner, (yr - ROAD_DROP) * (1 - t) + g * t)
        # sotto i ponti: terreno naturale, sempre 3 m sotto l'impalcato; il limite sale a 45° allontanandosi
        # (prima valeva per tutti i punti il cui punto di strada più vicino è un ponte, fino a 1.7 km: buche nei versanti)
        brg_cap = ry - 3.0 + np.maximum(e_in - 10.0, 0)
        h = np.where(brg, np.minimum(g, brg_cap), h)
        h = river_carve(xr, zr, h, e_bl, brg)
        h = np.where(brg, np.minimum(h, brg_cap), h)
        return h.reshape(x.shape), d.reshape(x.shape)

    # ------------------------------------------------------------- griglia / raster classi
    X0 = math.floor((P[:, 0].min() - FAR_DIST) / TILE) * TILE; X1 = math.ceil((P[:, 0].max() + FAR_DIST) / TILE) * TILE
    Z0 = math.floor((P[:, 2].min() - FAR_DIST) / TILE) * TILE; Z1 = math.ceil((P[:, 2].max() + FAR_DIST) / TILE) * TILE
    RW, RH = int((X1 - X0) / NEAR_STEP), int((Z1 - Z0) / NEAR_STEP)
    cls_img = Image.new("L", (RW, RH), 0); cd = ImageDraw.Draw(cls_img)
    def to_px(x, z): return list(zip(((np.asarray(x) - X0) / NEAR_STEP).tolist(), ((np.asarray(z) - Z0) / NEAR_STEP).tolist()))
    def way_xz(geom): return geo.to_xz([g["lat"] for g in geom], [g["lon"] for g in geom])

    polys_by_cls = {c: [] for c in DRAW_ORDER}
    for e in osm:
        t = e.get("tags", {})
        c = next((LANDCLASS[(k, t[k])] for k in ("landuse", "natural") if (k, t.get(k)) in LANDCLASS), None)
        if c is None: continue
        if e["type"] == "way" and "geometry" in e and len(e["geometry"]) >= 4:
            polys_by_cls[c].append(([way_xz(e["geometry"])], []))
        elif e["type"] == "relation":
            outer = [[(g["lat"], g["lon"]) for g in m["geometry"]] for m in e.get("members", []) if m.get("role") == "outer" and "geometry" in m]
            inner = [[(g["lat"], g["lon"]) for g in m["geometry"]] for m in e.get("members", []) if m.get("role") == "inner" and "geometry" in m]
            conv = lambda rings: [geo.to_xz([p[0] for p in r], [p[1] for p in r]) for r in assemble_rings(rings)]
            polys_by_cls[c].append((conv(outer), conv(inner)))
    for c in DRAW_ORDER:
        for outers, inners in polys_by_cls[c]:
            for x, z in outers: cd.polygon(to_px(x, z), fill=c)
            for x, z in inners: cd.polygon(to_px(x, z), fill=0)

    if wtree is not None:   # alveo dei fiumi: classe acqua (fondo sotto il pelo dell'acqua, niente alberi)
        for i in np.unique(riv_seg):
            c2 = riv_P[riv_seg == i]; hw0 = float(riv_hw[riv_seg == i][0])
            cd.line(to_px(c2[:, 0], c2[:, 1]), fill=4, width=max(1, int(2 * (hw0 + 1.0) / NEAR_STEP + 1)), joint="curve")
    # strade laterali (geometria + raster classe 8)
    side_roads = []
    for e in hw_ways:
        t = e["tags"]; ht = t["highway"]
        if ht not in ROAD_W: continue
        if t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no": continue
        x, z = way_xz(e["geometry"])
        w = parse_width(t, ht) or 4
        side_roads.append((np.stack([x, z], 1), w, ht == "track" or t.get("surface") in ("unpaved", "gravel", "dirt", "ground", "compacted")))
        cd.line(to_px(x, z), fill=8, width=max(1, int(w / NEAR_STEP + 1)))
    # edifici
    buildings = []
    if a.buildings:   # Overture Maps (OSM + Microsoft ML Buildings, con altezze stimate)
        for fi, f in enumerate(json.load(open(a.buildings))["features"]):
            pr, gm = f["properties"], f["geometry"]
            if pr.get("is_underground"): continue
            polys = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
            t = {"building": pr.get("class") or "yes"}
            if pr.get("group"):   # DBGT Regione Lazio (prepara_edifici_lazio.py): altezza misurata, unità dello stesso edificio
                t["group"] = pr["group"]; t["source"] = pr.get("source", "")
            if pr.get("height"): t["height"] = f"{pr['height']:.2f}"
            elif pr.get("num_floors"): t["building:levels"] = str(pr["num_floors"])
            for ring in (pl[0] for pl in polys):   # solo l'anello esterno
                if t["building"] in ("roof", "ruins", "construction"): continue
                x, z = geo.to_xz([c[1] for c in ring], [c[0] for c in ring])
                pts = list(zip(x.tolist(), z.tolist()))
                if pts[0] == pts[-1]: pts = pts[:-1]
                if len(pts) < 3 or abs(poly_area(pts)) < 6: continue
                # unità dello stesso edificio: stesso id (facciata e tetto uguali)
                buildings.append((int(re.sub(r"\D", "", t["group"]) or fi) if "group" in t else fi, pts, t))
    for e in ([] if a.buildings else osm):
        t = e.get("tags", {})
        if e["type"] != "way" or "building" not in t or "geometry" not in e: continue
        if t["building"] in ("roof", "ruins", "construction"): continue
        x, z = way_xz(e["geometry"])
        pts = list(zip(x.tolist(), z.tolist()))
        if pts[0] == pts[-1]: pts = pts[:-1]
        if len(pts) < 3 or abs(poly_area(pts)) < 6: continue
        buildings.append((e["id"], pts, t))
    keep_b = []
    for bid, pts, t in buildings:
        p = np.array(pts); c = p.mean(0); rad = np.linalg.norm(p - c, axis=1).max()
        near = rtree.query_ball_point(c, rad + 6)
        if near:
            q = Pf[near]
            dist_to_poly = np.min(np.linalg.norm(q[:, None, [0, 2]] - p[None], axis=2), axis=1)
            # almeno 1 m oltre il guardrail (a 1.5 m dal bordo): muri fisici vicini fra loro confondono AC
            if pip(q[:, 0], q[:, 2], pts).any() or (dist_to_poly < q[:, 3] + 2.5).any(): continue
        if np.isfinite(ring_dist(c[0], c[1])[0]) and (ring_dist(p[:, 0], p[:, 1]) < 3.5).any(): continue   # rotonde
        keep_b.append((bid, pts, t))
    n_road = len(buildings) - len(keep_b)
    # edifici sovrapposti (stesso edificio da fonti diverse, OSM / ML): resta il più grande
    from shapely.geometry import Polygon, LineString
    from shapely.strtree import STRtree
    from shapely.ops import unary_union
    shp = [Polygon(pts).buffer(0) for _, pts, _ in keep_b]
    stree = STRtree(shp); alive = np.ones(len(shp), bool)
    for i in np.argsort([-g.area for g in shp]):
        if not alive[i]: continue
        for j in stree.query(shp[i]):
            if j != i and alive[j] and shp[j].area <= shp[i].area and shp[i].intersection(shp[j]).area > 0.3 * shp[j].area:
                alive[j] = False
    keep_b = [b for b, a_ in zip(keep_b, alive) if a_]; shp = [g for g, a_ in zip(shp, alive) if a_]
    a.dbgt = any("group" in t for _, _, t in keep_b)
    for _, pts, _ in keep_b:
        p = np.array(pts); cd.polygon(to_px(p[:, 0], p[:, 1]), fill=7)
    # pareti condivise / interne ad altri edifici: escluse dalla collisione
    stree = STRtree(shp); b_cover = []
    for i, g in enumerate(shp):
        nb = [j for j in stree.query(g.buffer(0.5)) if j != i]
        b_cover.append(unary_union([shp[j].buffer(0.4) for j in nb]) if nb else None)
    print(f"edifici: {len(keep_b)} (scartati {n_road} vicini alla strada, {int((~alive).sum())} duplicati sovrapposti)")
    for R in rings:   # rotonde e isola: prato
        cd.polygon(to_px(*np.asarray(R["disc"].buffer(6).exterior.coords).T), fill=0)
    CLS = np.asarray(cls_img)
    def cls_at(x, z):
        ix = np.clip(((np.asarray(x) - X0) / NEAR_STEP).astype(int), 0, RW - 1)
        iz = np.clip(((np.asarray(z) - Z0) / NEAR_STEP).astype(int), 0, RH - 1)
        return CLS[iz, ix]

    # ------------------------------------------------------------- materiali
    k = KN5(); B = Batch(k)
    def dds(name, img): return k.tex(name, write_dds(img))
    m_road = k.mat("road", [("txDiffuse", dds("asphalt.dds", tex_asphalt(True)))], amb=0.35, dif=0.55, spec=0.08, sexp=20)
    m_side = k.mat("road_side", [("txDiffuse", dds("asphalt_plain.dds", tex_asphalt(False)))], amb=0.35, dif=0.55, spec=0.06, sexp=15)
    gimg = {kk: tex_ground(kk) for kk in ("grass", "field", "forest", "urban", "water", "dirt", "far")}
    gtex = {kk: dds(f"g_{kk}.dds", v) for kk, v in gimg.items()}
    m_g = {kk: k.mat(f"terrain_{kk}", [("txDiffuse", v)], amb=0.42, dif=0.6, spec=0.0, sexp=1) for kk, v in gtex.items()}
    CLS_MAT = {0: "grass", 1: "field", 2: "forest", 3: "urban", 4: "water", 5: "grass", 6: "field", 7: "urban", 8: "grass"}
    CLS_UV = {"grass": 7, "field": 14, "forest": 6, "urban": 6, "water": 10, "dirt": 4, "far": 60}
    for kk in BOMBED:
        if os.path.exists(os.path.join(TEXDIR, kk + ".jpg")): CLS_UV[kk] *= 2   # texture 2x2 piastrelle
    m_wall = [k.mat(f"wall_{i}", [("txDiffuse", dds(f"wall_{i}.dds", tex_facade(i)))], amb=0.4, dif=0.6, spec=0.02) for i in range(len(WALL_STYLES))]
    m_roof = k.mat("roof_tiles", [("txDiffuse", dds("roof_tiles.dds", tex_roof_tiles()))], amb=0.4, dif=0.6, spec=0.03)
    m_flat = k.mat("roof_flat", [("txDiffuse", dds("roof_flat.dds", photo_like("roof_flat", (1024, 1024), colorize(noise((256, 256), 16, 9), (110, 108, 104), (150, 146, 140)))))], amb=0.4, dif=0.6)
    m_conc = k.mat("concrete", [("txDiffuse", dds("concrete.dds", photo_like("concrete", (1024, 1024), colorize(noise((256, 256), 16, 11) * 0.6 + np.random.default_rng(12).random((256, 256)) * 0.4, (128, 126, 120), (176, 174, 166)))))], amb=0.4, dif=0.6, spec=0.03)
    m_steel = k.mat("guardrail", [("txDiffuse", dds("steel.dds", tex_steel()))], amb=0.45, dif=0.55, spec=0.35, sexp=25)
    # collisioni invisibili: alpha test su texture completamente trasparente (doppia sicurezza oltre a isRenderable=0)
    m_col = k.mat("collider", [("txDiffuse", dds("collider.dds", Image.new("RGBA", (4, 4), (0, 0, 0, 0))))], shader="ksPerPixelAT", amb=0, dif=0, spec=0, alphatest=True)
    m_sign = k.mat("signs", [("txDiffuse", dds("signs.dds", tex_signs()))], amb=0.55, dif=0.5, spec=0.05, sexp=10)
    m_tree = k.mat("trees", [("txDiffuse", dds("trees.dds", tex_trees()))], shader="ksPerPixelAT", amb=0.5, dif=0.45, spec=0.0, alphatest=True)

    def tile_key(x, z): return f"{int((x - X0) // TILE)}_{int((z - Z0) // TILE)}"

    # ------------------------------------------------------------- strada principale + banchine
    CH = 250
    up = np.array([0, 1, 0.0])
    period = 12.0
    for ci, i0 in enumerate(range(0, N - 1, CH)):
        sl = slice(i0, min(i0 + CH + 1, N))
        c, sd, nn, hw = P[sl], side[sl], nrm[sl], HW[sl][:, None]
        v = S[sl] / period; crown = up * 0.04
        Lr, Cr, Rr = c + sd * hw, c + crown, c - sd * hw
        for part, (A_, B_, u0, u1) in enumerate([(Lr, Cr, 0, .5), (Cr, Rr, .5, 1)]):
            vv, uv, ii = strip(A_, B_, v, u0, u1)
            k.mesh(f"1ROAD_{ci}_{part}", vv, np.repeat(nn, 2, 0), uv, ii, m_road)
        brg = bridge[sl]
        runs = np.split(np.arange(len(c)), np.where(np.diff(brg.astype(int)) != 0)[0] + 1)
        for ri, r_ in enumerate(runs):
            r_ = np.arange(max(r_[0] - 1, 0), r_[-1] + 1) if r_[0] > 0 else r_   # chiudi il buco tra run
            if len(r_) < 2: continue
            cc, sdd, nnn, hww, ss = c[r_], sd[r_], nn[r_], hw[r_], S[sl][r_]
            for sgn, nm in ((1, "L"), (-1, "R")):
                e0 = cc + sgn * sdd * hww
                if not brg[r_[-1]]:
                    e1 = cc + sgn * sdd * (hww + 1.6) - up * ROAD_DROP
                    A_, B_ = (e1, e0) if sgn > 0 else (e0, e1)
                    vv, uv, ii = strip(A_, B_, ss / 4, 0, 0.4)
                    # banchina: superficie propria, senza sporco sugli pneumatici (DIRT_ADDITIVE=0)
                    k.mesh(f"1SHOULDER_verge{nm}_{ci}_{ri}", vv, np.repeat(nnn, 2, 0), uv, ii, m_g["dirt"])
                else:
                    # sezione dell'impalcato (offset dal bordo asfalto verso l'esterno, quota): marciapiede/cordolo
                    # calpestabile, parapetto in cemento (faccia interna, cimasa, faccia esterna), fianco della
                    # soletta fino a -DECK e intradosso fino all'asse. UV in metri, normali per faccia.
                    out_ = sgn * sdd
                    prof = [((0.0, 0.0), (0.6, 0.0), up), ((0.6, 0.0), (0.6, 0.85), -out_), ((0.6, 0.85), (0.95, 0.85), up),
                            ((0.95, 0.85), (0.95, 0.70), out_), ((0.95, 0.70), (1.05, 0.70), up),      # gocciolatoio
                            ((1.05, 0.70), (1.05, -DECK), out_), ((1.05, -DECK), (-hww[:, 0], -DECK), -up)]
                    vs_ = ss / CONC_TILE
                    for pi_, ((l0, h0), (l1, h1), fac) in enumerate(prof):
                        l0 = np.reshape(l0, (-1, 1)); l1 = np.reshape(l1, (-1, 1))
                        A_ = e0 + out_ * l0 + up * h0; B_ = e0 + out_ * l1 + up * h1
                        seglen = float(np.mean(np.linalg.norm(B_ - A_, axis=1)))
                        vv, vn, uv, ii = oriented_strip(A_, B_, vs_, 0, seglen / CONC_TILE, fac)
                        # il marciapiede è fisico (niente buco tra asfalto e parapetto); il resto solo grafica
                        nm_mesh = f"1SHOULDER_bridgewalk{nm}_{ci}_{ri}" if pi_ == 0 else f"bridge{nm}_{ci}_{ri}_{pi_}"
                        k.mesh(nm_mesh, vv, vn, uv, ii, m_conc)
                    vv, vn, ii = solid_slab(cc + sgn * sdd * (hww + 0.6), sgn * sdd, 0.3, -0.2, 0.9)
                    k.mesh(f"1WALL_bridgecol{nm}_{ci}_{ri}", vv, vn, np.zeros((len(vv), 2)), ii, m_col, shadows=False, visible=False)

    # ------------------------------------------------------------- terreno
    nbx, nbz = int((X1 - X0) / FAR_STEP), int((Z1 - Z0) / FAR_STEP)
    bcx, bcz = np.meshgrid(X0 + (np.arange(nbx) + .5) * FAR_STEP, Z0 + (np.arange(nbz) + .5) * FAR_STEP)
    bd, _ = rtree.query(np.stack([bcx.ravel(), bcz.ravel()], 1)); bd = bd.reshape(nbz, nbx)
    near_b = bd < NEAR_DIST
    for R in rings: near_b |= np.hypot(bcx - R["C"][0], bcz - R["C"][1]) < RING_RO + 60   # rotonde e raccordi
    if wtree is not None:   # griglia fine lungo i fiumi (alveo e sponde), solo dove c'è il terreno dettagliato
        dwb, _ = wtree.query(np.stack([bcx.ravel(), bcz.ravel()], 1)); dwb = dwb.reshape(nbz, nbx)
        near_b |= (dwb < float(riv_hw.max()) + 40) & (bd < FAR_DIST)
    far_b = (bd < FAR_DIST) & ~near_b
    print(f"terreno: blocchi vicini {near_b.sum()}, lontani {far_b.sum()}")
    R5 = int(FAR_STEP / NEAR_STEP)
    ntiles_x, ntiles_z = int((X1 - X0) / TILE), int((Z1 - Z0) / TILE)
    BPT = int(TILE / FAR_STEP)
    tri_count = 0

    SAT_MATS = ("grass", "field", "forest", "urban")   # l'acqua resta col materiale semplice
    grassfx_mats = ["terrain_grass", "terrain_field"]
    a.grassfx_mats = grassfx_mats   # usata da write_data (ext_config.ini)
    if a.sat:
        sat = SAT(a.sat)
        def sat_xz(x, z): return sat(*geo.to_ll(x, z))
        # colore medio del satellite per classe (sulla stessa griglia delle classi, campionata)
        sx, sz = np.meshgrid(X0 + (np.arange(0, RW, 8) + .5) * NEAR_STEP, Z0 + (np.arange(0, RH, 8) + .5) * NEAR_STEP)
        scls = np.vectorize(lambda c: CLS_MAT[c])(cls_at(sx, sz)); srgb = sat_xz(sx, sz)
        sat_mean = {m: srgb[scls == m].mean(0) if (scls == m).any() else srgb.reshape(-1, 3).mean(0) for m in SAT_MATS}
        print("satellite, colore medio per classe:", {m: tuple(int(c) for c in v) for m, v in sat_mean.items()})
        # colore assoluto del satellite riportato alla luminosità media delle foto di dettaglio
        lum = lambda c: float(np.dot(c, (0.299, 0.587, 0.114)))
        det_mean = {m: mean_rgb(gimg[m]) for m in SAT_MATS}
        sat_gain = np.mean([lum(det_mean[m]) for m in ("grass", "field", "forest")]) / lum(srgb.reshape(-1, 3).mean(0))
        SAT_W = 0.75   # peso del colore reale (satellite) rispetto al colore medio della classe OSM
        MAGIC, CM = 2.0, 256          # ksMultilayer: colore = mappa * dettaglio * magicMult
        m_mask = dds("mask_r.dds", Image.new("RGBA", (4, 4), (255, 0, 0, 0)))
        cm_cache, tmat = {}, {}
        def tile_mat(tx, tz, mname):
            """materiale ksMultilayer_objsp del blocco: mappa colore = variazione relativa del satellite
            rispetto alla media della classe (la foto CC0 di dettaglio dà grana e colore medio)."""
            if mname not in SAT_MATS: return m_g[mname]
            if (tx, tz) not in cm_cache:
                t = (np.arange(CM) + .5) / CM * TILE
                px, pz = np.meshgrid(X0 + tx * TILE + t, Z0 + tz * TILE + t)
                rgb = gaussian_filter(sat_xz(px, pz), (1.2, 1.2, 0))
                mm = np.vectorize(lambda c: CLS_MAT[c])(cls_at(px, pz))
                mm = np.where(np.isin(mm, SAT_MATS), mm, "grass")
                ref = np.stack([sat_mean[m] for m in mm.ravel()]).reshape(rgb.shape)
                det = np.stack([det_mean[m] for m in mm.ravel()]).reshape(rgb.shape)
                # obiettivo: in parte colore della classe modulato dal satellite, in parte colore reale del satellite
                tgt = (1 - SAT_W) * det * (rgb / np.maximum(ref, 1)) + SAT_W * rgb * sat_gain
                # dal satellite soprattutto la luminosità; la tinta solo in parte e senza il blu della foschia
                # (un rapporto per canale pieno tingeva di rosa/viola le foto di campi e prati)
                tgt[..., 2] *= 0.8
                lw = np.array((0.299, 0.587, 0.114))
                Lr = (tgt @ lw) / np.maximum(det @ lw, 1)
                chroma = 1 + 0.35 * (tgt / np.maximum(tgt @ lw, 1)[..., None] / (det / np.maximum(det @ lw, 1)[..., None]) - 1)
                ratio = np.clip(Lr[..., None] * chroma, 0.35, 1.9)
                cm_cache[(tx, tz)] = dds(f"cm_{tx}_{tz}.dds", Image.fromarray(np.clip(ratio / MAGIC * 255, 0, 255).astype(np.uint8)))
            key = (tx, tz, mname)
            if key not in tmat:
                det = gtex[mname]; mult = TILE / CLS_UV[mname]
                tmat[key] = k.mat(f"terrain_{mname}_{tx}_{tz}", [("txDiffuse", cm_cache[(tx, tz)]), ("txMask", m_mask),
                                  ("txDetailR", det), ("txDetailG", det), ("txDetailB", det), ("txDetailA", det)],
                                  shader="ksMultilayer_objsp", amb=0.42, dif=0.6, spec=0.0, sexp=1,
                                  extra=(("multR", mult), ("multG", mult), ("multB", mult), ("multA", mult),
                                         ("magicMult", MAGIC), ("boh", 0.0)))
                if mname in ("grass", "field"): grassfx_mats.append(f"terrain_{mname}_{tx}_{tz}")
            return tmat[key]

    def emit_grid(tx, tz, step, quadmask, fix_edges):
        nonlocal tri_count
        nq = quadmask.shape[0]
        qi = np.argwhere(quadmask)
        if not len(qi): return
        used = np.zeros((nq + 1, nq + 1), bool)
        for dz in (0, 1):
            for dx in (0, 1): used[qi[:, 0] + dz, qi[:, 1] + dx] = True
        vz, vx = np.nonzero(used)
        gx = X0 + tx * TILE + vx * step; gz = Z0 + tz * TILE + vz * step
        h, _ = H(gx, gz)
        if fix_edges:  # vertici su bordi di blocco confinanti con blocchi 'lontani': interpolazione lineare
            gbx = tx * BPT + vx // R5; gbz = tz * BPT + vz // R5
            onx = (vx % R5 == 0); onz = (vz % R5 == 0)
            def isfar(bz, bx):
                ok = (bz >= 0) & (bz < nbz) & (bx >= 0) & (bx < nbx)
                return ok & far_b[np.clip(bz, 0, nbz - 1), np.clip(bx, 0, nbx - 1)]
            # bordo verticale (x costante): blocchi a sinistra/destra
            mv = onx & ~onz & (isfar(gbz, gbx - 1) | isfar(gbz, gbx))
            mh = onz & ~onx & (isfar(gbz - 1, gbx) | isfar(gbz, gbx))
            if mv.any():
                z0 = Z0 + (gbz[mv]) * FAR_STEP; fz = (gz[mv] - z0) / FAR_STEP
                h[mv] = H(gx[mv], z0)[0] * (1 - fz) + H(gx[mv], z0 + FAR_STEP)[0] * fz
            if mh.any():
                x0 = X0 + (gbx[mh]) * FAR_STEP; fx = (gx[mh] - x0) / FAR_STEP
                h[mh] = H(x0, gz[mh])[0] * (1 - fx) + H(x0 + FAR_STEP, gz[mh])[0] * fx
        e = 1.5
        hx = (H(gx + e, gz)[0] - H(gx - e, gz)[0]) / (2 * e); hz = (H(gx, gz + e)[0] - H(gx, gz - e)[0]) / (2 * e)
        nv = np.stack([-hx, np.ones_like(hx), -hz], 1); nv /= np.linalg.norm(nv, axis=1, keepdims=True)
        vid = -np.ones((nq + 1, nq + 1), int); vid[vz, vx] = np.arange(len(vz))
        verts = np.stack([gx, h, gz], 1)
        qcls = cls_at(X0 + tx * TILE + (qi[:, 1] + .5) * step, Z0 + tz * TILE + (qi[:, 0] + .5) * step)
        qmat = np.array([CLS_MAT[c] for c in qcls])
        for mname in set(qmat.tolist()):
            sel = qi[qmat == mname]
            a_ = vid[sel[:, 0], sel[:, 1]]; b_ = vid[sel[:, 0], sel[:, 1] + 1]
            c_ = vid[sel[:, 0] + 1, sel[:, 1]]; d_ = vid[sel[:, 0] + 1, sel[:, 1] + 1]
            tri = np.stack([a_, c_, b_, c_, d_, b_], 1).reshape(-1)
            uniq, inv = np.unique(tri, return_inverse=True)
            sc = CLS_UV[mname]
            # spezza se troppi vertici
            for chunk in np.array_split(np.arange(len(tri) // 3), max(1, len(uniq) // 60000 + 1)):
                t3 = tri.reshape(-1, 3)[chunk].reshape(-1)
                u2, inv2 = np.unique(t3, return_inverse=True)
                vv = verts[u2]
                if a.sat and mname in SAT_MATS:   # UV 0-1 sul blocco: mappa colore; il dettaglio usa UV * mult
                    mat_, uv_ = tile_mat(tx, tz, mname), np.stack([(vv[:, 0] - X0 - tx * TILE) / TILE, (vv[:, 2] - Z0 - tz * TILE) / TILE], 1)
                else:
                    mat_, uv_ = m_g[mname], np.stack([vv[:, 0] / sc, vv[:, 2] / sc], 1)
                B.add(f"1GRASS_t{tx}_{tz}_{'n' if fix_edges else 'f'}_{mname}", mat_, vv, nv[u2], uv_, inv2)
                tri_count += len(t3) // 3

    for tz in range(ntiles_z):
        for tx in range(ntiles_x):
            nb = near_b[tz * BPT:(tz + 1) * BPT, tx * BPT:(tx + 1) * BPT]
            fb = far_b[tz * BPT:(tz + 1) * BPT, tx * BPT:(tx + 1) * BPT]
            if nb.any(): emit_grid(tx, tz, NEAR_STEP, np.kron(nb, np.ones((R5, R5), bool)), True)
            if fb.any(): emit_grid(tx, tz, FAR_STEP, fb, False)
    print(f"triangoli terreno: {tri_count}")
    if a.dem_far:
        demf = DEM(a.dem_far); demf.scale, demf.ref = dem.scale, dem.ref; HS = 150.0; HR = 9000.0
        hx0, hz0 = math.floor((P[:, 0].min() - HR) / HS) * HS, math.floor((P[:, 2].min() - HR) / HS) * HS
        nx_, nz_ = int((P[:, 0].max() + HR - hx0) / HS) + 1, int((P[:, 2].max() + HR - hz0) / HS) + 1
        gx, gz = np.meshgrid(hx0 + np.arange(nx_ + 1) * HS, hz0 + np.arange(nz_ + 1) * HS)
        # orizzonte con fisica (1GRASS): copre tutto il rettangolo oltre il terreno dettagliato.
        # Quote dal DEM dettagliato dove disponibile; nella fascia di sovrapposizione col terreno
        # dettagliato resta almeno 1 m sotto di esso (niente z-fighting né gradini che sporgono).
        glat, glon = geo.to_ll(gx, gz)
        dv, _ = rtree.query(np.stack([gx.ravel(), gz.ravel()], 1)); dv = dv.reshape(gx.shape)
        gs = vs(dv)
        gh = np.where(dem.covers(glat, glon), dem(glat, glon, gs), demf(glat, glon, gs)) - base
        ov = dv < FAR_DIST + HS
        gh[ov] = np.minimum(gh[ov], H(gx[ov], gz[ov])[0] - 1.0)
        qcx, qcz = gx[:-1, :-1] + HS / 2, gz[:-1, :-1] + HS / 2
        dq, _ = rtree.query(np.stack([qcx.ravel(), qcz.ravel()], 1)); dq = dq.reshape(qcx.shape)
        qm = dq > FAR_DIST - 2 * HS
        hgx = np.gradient(gh, HS, axis=1); hgz = np.gradient(gh, HS, axis=0)
        nv = np.stack([-hgx, np.ones_like(gh), -hgz], -1); nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        verts = np.stack([gx, gh, gz], -1).reshape(-1, 3); nv = nv.reshape(-1, 3)
        W1 = nx_ + 1; nh = 0
        m_far, EXX, EXZ = m_g["far"], nx_ * HS, nz_ * HS
        if a.sat:   # una sola texture satellitare sull'intero orizzonte (~8 m/px), luminosità allineata al terreno
            TW, TH = (min(8192, int(e / 8) // 4 * 4) for e in (EXX, EXZ))
            hpx, hpz = np.meshgrid(hx0 + (np.arange(TW) + .5) / TW * EXX, hz0 + (np.arange(TH) + .5) / TH * EXZ)
            rgb = sat_xz(hpx, hpz)
            lum = lambda c: float(np.dot(c, (0.299, 0.587, 0.114)))
            tgt = np.mean([lum(mean_rgb(gimg[m])) for m in ("grass", "field", "forest")])
            rgb *= tgt / lum(rgb.reshape(-1, 3).mean(0))
            m_far = k.mat("terrain_far_sat", [("txDiffuse", dds("far_sat.dds", Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))))],
                          amb=0.42, dif=0.6, spec=0.0, sexp=1)
            print(f"orizzonte satellitare: {TW}x{TH} px, {EXX / TW:.1f} m/px")
        for bz in range(0, nz_, 40):
            for bx in range(0, nx_, 40):
                qi = np.argwhere(qm[bz:bz + 40, bx:bx + 40]) + [bz, bx]
                if not len(qi): continue
                a_ = qi[:, 0] * W1 + qi[:, 1]; b_ = a_ + 1; c_ = a_ + W1; d_ = c_ + 1
                tri = np.stack([a_, c_, b_, c_, d_, b_], 1).reshape(-1)
                u2, inv2 = np.unique(tri, return_inverse=True)
                vv = verts[u2]
                huv = np.stack([(vv[:, 0] - hx0) / EXX, (vv[:, 2] - hz0) / EXZ], 1) if a.sat else np.stack([vv[:, 0] / 60, vv[:, 2] / 60], 1)
                B.add(f"1GRASS_horizon_{bx}_{bz}", m_far, vv, nv[u2], huv, inv2, shadows=False)
                nh += len(tri) // 3
        print(f"triangoli orizzonte: {nh}")
        # muro perimetrale invisibile (lastra chiusa spessa 2 m): impedisce di uscire dal mondo
        GH = gh.reshape(nz_ + 1, nx_ + 1)
        for side_i, (edge, inward) in enumerate((
                (np.stack([gx[0], GH[0], gz[0]], 1), (0, 0, 1)), (np.stack([gx[-1], GH[-1], gz[-1]], 1), (0, 0, -1)),
                (np.stack([gx[:, 0], GH[:, 0], gz[:, 0]], 1), (1, 0, 0)), (np.stack([gx[:, -1], GH[:, -1], gz[:, -1]], 1), (-1, 0, 0)))):
            vv, nn, ii = solid_slab(edge, np.tile(-np.array(inward, float), (len(edge), 1)), 2.0, -20, 60)
            k.mesh(f"1WALL_border_{side_i}", vv, nn, np.zeros((len(vv), 2)), ii, m_col, shadows=False, visible=False)

    # altezza esatta della mesh del terreno (per appoggiarci sopra strade/alberi)
    def mesh_h(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        bx = np.clip(((x - X0) // FAR_STEP).astype(int), 0, nbx - 1); bz = np.clip(((z - Z0) // FAR_STEP).astype(int), 0, nbz - 1)
        st = np.where(near_b[bz, bx], NEAR_STEP, FAR_STEP)
        qx = np.floor((x - X0) / st) * st + X0; qz = np.floor((z - Z0) / st) * st + Z0
        fx = (x - qx) / st; fz = (z - qz) / st
        ha = H(qx, qz)[0]; hb = H(qx + st, qz)[0]; hc = H(qx, qz + st)[0]; hd = H(qx + st, qz + st)[0]
        lo = fx + fz <= 1
        return np.where(lo, ha + fx * (hb - ha) + fz * (hc - ha), hd + (1 - fx) * (hc - hd) + (1 - fz) * (hb - hd))

    # controllo: il terreno non deve sporgere sopra la carreggiata
    chk = []
    for f_ in (-0.98, -0.5, 0.0, 0.5, 0.98):
        q = P[:, [0, 2]] + side[:, [0, 2]] * (HW[:, None] * f_)
        chk.append(P[:, 1] - mesh_h(q[:, 0], q[:, 1]))
    chk = np.min(chk, 0)
    print(f"margine strada-terreno: min {chk.min():.2f} m, punti con terreno sopra l'asfalto: {(chk < 0.02).sum()}")
    chs = []   # banchina: va da y strada (bordo asfalto) a y - ROAD_DROP a hw + 1.6
    for f_ in (0.2, 0.5, 0.8, 0.97):
        for sg in (1, -1):
            q = P[:, [0, 2]] + sg * side[:, [0, 2]] * (HW[:, None] + 1.6 * f_)
            chs.append(P[:, 1] - ROAD_DROP * f_ - mesh_h(q[:, 0], q[:, 1]))
    chs = np.min(chs, 0)[~(np.convolve(bridge, np.ones(5), "same") > 0)]
    print(f"margine banchina-terreno: min {chs.min():.2f} m, punti con terreno sopra la banchina: {(chs < 0.0).sum()}")
    # ------------------------------------------------------------- acqua dei fiumi
    if wtree is not None:
        wimg = noise((512, 512), 24, 77) * 0.6 + noise((512, 512), 6, 78, 3) * 0.4
        wtex = np.asarray(colorize(wimg, (22, 40, 40), (48, 72, 66)).convert("RGB"))
        wtex = np.dstack([wtex, np.full(wtex.shape[:2], 255, np.uint8)])   # alpha: riflessione piena (modulata dal fresnel)
        m_water = k.mat("river_water", [("txDiffuse", dds("river_water.dds", Image.fromarray(wtex, "RGBA")))],
                        shader="ksPerPixelReflection", amb=0.35, dif=0.45, spec=0.9, sexp=120,
                        extra=(("fresnelC", 0.08), ("fresnelEXP", 3.0), ("fresnelMaxLevel", 0.75), ("isAdditive", 0.0)))
        dq_, iq_ = rtree.query(riv_P)
        inside = dq_ < FAR_DIST - 40                      # solo dove c'è il terreno dettagliato
        # niente acqua sulla strada (tombini) né vicino alle rotonde: lì l'alveo non è scavato
        culvert = (dq_ < Pf[iq_, 3] + 10.0) & (Pf[iq_, 4] < 0.5)
        culvert |= ring_dist(riv_P[:, 0], riv_P[:, 1]) < 10.0
        inside &= ~culvert
        nw, wlen = 0, 0.0
        for i in np.unique(riv_seg):
            sel = (riv_seg == i) & inside
            runs = np.split(np.flatnonzero(sel), np.where(np.diff(np.flatnonzero(sel)) != 1)[0] + 1)
            for r_ in runs:
                if len(r_) < 4: continue
                c2, lv, hwr = riv_P[r_], riv_lvl[r_], riv_hw[r_][:, None] + 3.0   # bordo dentro la sponda
                tg = np.gradient(c2, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
                nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
                c3 = np.stack([c2[:, 0], lv, c2[:, 1]], 1); n3 = np.stack([nr[:, 0], np.zeros(len(nr)), nr[:, 1]], 1)
                Lw, Rw = c3 + n3 * hwr, c3 - n3 * hwr
                sv = np.arange(len(c2)) * RIVER_STEP / 8.0
                for j0 in range(0, len(c2) - 1, 2000):
                    sl = slice(j0, min(j0 + 2001, len(c2)))
                    vv, uv, ii = strip(Lw[sl], Rw[sl], sv[sl], 0, 2 * float(hwr.mean()) / 8.0)
                    if area2(vv[0, [0, 2]], vv[1, [0, 2]], vv[2, [0, 2]]) < 0: ii = ii.reshape(-1, 3)[:, ::-1].reshape(-1)
                    k.mesh(f"river_water_{nw}", vv, np.tile([0, 1.0, 0], (len(vv), 1)), uv, ii, m_water, shadows=False)
                    nw += 1
                wlen += len(r_) * RIVER_STEP
        # bordo dell'acqua nascosto nella sponda; spostamento del terreno rispetto al DEM sull'asse
        cp_ = riv_P[inside]; tg = np.gradient(cp_, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        nr = np.stack([-tg[:, 1], tg[:, 0]], 1); he = riv_hw[inside][:, None] + 3.0
        edge_gap = np.minimum(*(mesh_h(*(cp_ + sg * nr * he).T) - riv_lvl[inside] for sg in (1, -1)))
        dqi, _ = rtree.query(cp_)
        dz_ = H(cp_[:, 0], cp_[:, 1])[0] - (dem_xz(cp_[:, 0], cp_[:, 1], dqi) - base)
        print(f"alveo: bordo dell'acqua scoperto in {(edge_gap < 0.05).sum()} punti su {len(cp_)}; "
              f"terreno sull'asse rispetto al DEM: scavo max {-dz_.min():.1f} m, riempimento max {dz_.max():.1f} m, "
              f"|scostamento| > 5 m su {(np.abs(dz_) > 5).sum() * RIVER_STEP:.0f} m")
        # franco sotto i ponti della strada principale
        db_, ib_ = wtree.query(P[:, [0, 2]])
        cross = bridge & (db_ < riv_hw[ib_] + 2)
        fr = (P[cross, 1] - DECK - riv_lvl[ib_[cross]]) if cross.any() else np.array([np.inf])
        wet = (~bridge) & (db_ < riv_hw[ib_] + 1)
        print(f"acqua dei fiumi: {wlen / 1000:.1f} km, {nw} mesh; franco sotto i ponti min {fr.min():.1f} m; "
              f"campioni di strada non-ponte sopra l'alveo: {wet.sum()}")
    # ------------------------------------------------------------- strade laterali
    nside = 0
    for pts, w, dirt in side_roads:
        if len(pts) < 2: continue
        q = resample(pts, 2.5)
        d, i = rtree.query(q)
        keep = (d > Pf[i, 3] + 1.2) & (d < FAR_DIST - 50) & (ring_dist(q[:, 0], q[:, 1]) > 2.0)
        runs = np.split(np.arange(len(q)), np.where(np.diff(keep.astype(int)) != 0)[0] + 1)
        for r in runs:
            if not keep[r[0]] or len(r) < 2: continue
            c = q[r]; tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
            sd = np.stack([tg[:, 1], -tg[:, 0]], 1)  # = cross(up, fwd) in (x,z)
            Lx = c + sd * w / 2; Rx = c - sd * w / 2
            yl = mesh_h(Lx[:, 0], Lx[:, 1]) + 0.12; yr = mesh_h(Rx[:, 0], Rx[:, 1]) + 0.12
            yc = mesh_h(c[:, 0], c[:, 1]) + 0.12
            yl = np.maximum(yl, yc - 0.3); yr = np.maximum(yr, yc - 0.3)
            A_ = np.stack([Lx[:, 0], yl, Lx[:, 1]], 1); B_ = np.stack([Rx[:, 0], yr, Rx[:, 1]], 1)
            sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
            vv, uv, ii = strip(A_, B_, sl / (4 if dirt else 12), 0, (w / 4 if dirt else 1))
            nn = np.zeros_like(vv); nn[:, 1] = 1
            mid = c[len(c) // 2]
            B.add(f"{'1GRASS' if dirt else '1ROAD'}_side{tile_key(mid[0], mid[1])}", m_g["dirt"] if dirt else m_side, vv, nn, uv, ii)
            nside += 1
    print(f"tratti di strade laterali: {nside}")

    # ------------------------------------------------------------- guardrail e cartelli curve lente
    th = np.unwrap(np.arctan2(flat[:, 2], flat[:, 0]))
    kl = smooth1d(-np.gradient(th) / STEP, 6, STEP)        # curvatura con segno: >0 curva a sinistra (lato +side)
    Rc = 1 / np.maximum(np.abs(kl), 1e-6)
    RAIL_OFF = 1.5                                         # distanza del guardrail dal bordo asfalto (m)
    rail_ok = {1: ~bridge.copy(), -1: ~bridge.copy()}      # sui ponti c'è già il parapetto
    for sg in (1, -1):   # interno di tornanti troppo stretti per l'offset
        rail_ok[sg] &= ~((np.sign(kl) == sg) & (Rc < HW + RAIL_OFF + 2.5))
    # guardrail fino alle estremità: lì si raccorda con quello delle rotonde (e con gli sbarramenti dei layout A2B)
    # nessun varco agli incroci: le strade laterali restano chiuse dal guardrail
    print(f"guardrail: lunghezza {(rail_ok[1].sum() + rail_ok[-1].sum()) * STEP / 1000:.1f} km, "
          f"interrotto per tornanti stretti {sum(((np.sign(kl) == sg) & (Rc < HW + RAIL_OFF + 2.5) & ~bridge).sum() for sg in (1, -1)) * STEP:.0f} m, ponti {bridge.sum() * 2 * STEP:.0f} m")
    # profilo a doppia onda (laterale verso l'esterno, altezza) rivolto alla strada + retro piatto
    W_FRONT = [(0.0, 0.40), (-0.08, 0.47), (-0.02, 0.56), (-0.08, 0.65), (0.0, 0.72)]
    W_BACK = [(0.03, 0.72), (0.03, 0.40)]
    def ribbon(A_, B_, vcoord, facing, u0=0.0, u1=0.35):
        vv, uv, ii = strip(A_, B_, vcoord, u0, u1)
        tri = ii.reshape(-1, 3)
        fn = np.cross(vv[tri[:, 1]] - vv[tri[:, 0]], vv[tri[:, 2]] - vv[tri[:, 0]])
        flipm = np.einsum("ij,ij->i", fn, np.repeat(facing[:-1], 2, 0)) < 0
        tri[flipm] = tri[flipm][:, ::-1]
        nn = np.repeat(facing, 2, 0)
        return vv, nn, uv, tri.reshape(-1)
    def rail_geometry(rb, out, fl, vcoord, ends=(True, True)):
        """guardrail lungo la polilinea rb (base della lama, 3D) con 'out' orizzontale verso l'esterno
        (lontano dalla carreggiata) e tangente fl: lame (fronte a doppia onda + retro), paletti ogni 2 campioni,
        collisione (lastra chiusa invisibile spessa 0.3 m dietro il fronte della lama)."""
        blades = []
        for prof, fac in ((W_FRONT, -out), (W_BACK, out)):
            for (l0, h0), (l1, h1) in zip(prof[:-1], prof[1:]):
                blades.append(ribbon(rb + out * l0 + up * h0, rb + out * l1 + up * h1, vcoord, fac))
        col = solid_slab(rb, out, 0.3, -0.3, 0.95, ends=ends)
        pcs = rb + out * 0.10; pgy = mesh_h(pcs[:, 0], pcs[:, 2]) - 0.3
        V, Nn, U, I = [], [], [], []
        for pj in range(0, len(rb), 2):
            c = pcs[pj]; f_ = fl[pj]; o_ = out[pj]; gy = pgy[pj]
            cs = [c + o_ * a_ * 0.06 + f_ * b_ * 0.06 for a_, b_ in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
            for e in range(4):
                p0, p1 = cs[e], cs[(e + 1) % 4]; nrm_e = (p0 + p1) / 2 - c; nrm_e /= np.linalg.norm(nrm_e)
                q = [(p0[0], gy, p0[2]), (p1[0], gy, p1[2]), (p1[0], c[1] + 0.70, p1[2]), (p0[0], c[1] + 0.70, p0[2])]
                o = len(V); V += q; Nn += [tuple(nrm_e)] * 4; U += [(0, 0), (0.1, 0), (0.1, 0.25), (0, 0.25)]
                tv = np.array(q); t1 = [o, o + 1, o + 2, o, o + 2, o + 3]
                if np.dot(np.cross(tv[1] - tv[0], tv[2] - tv[0]), nrm_e) < 0: t1 = [o, o + 2, o + 1, o, o + 3, o + 2]
                I += t1
        return blades, col, (V, Nn, U, I)
    rail_tris = 0
    def add_rail(key, ckey, rb, out, fl, vcoord, ends=(True, True)):
        nonlocal rail_tris
        blades, (cv_, cn_, ci_), posts = rail_geometry(rb, out, fl, vcoord, ends)
        for vv, nn, uv, ii in blades: B.add(key, m_steel, vv, nn, uv, ii, lod=900, shadows=True); rail_tris += len(ii) // 3
        B.add(ckey, m_col, cv_, cn_, np.zeros((len(cv_), 2)), ci_, shadows=False, visible=False)
        B.add(key + "_posts", m_steel, *posts, lod=500, shadows=True); rail_tris += len(posts[3]) // 3
    for sg in (1, -1):
        mk = rail_ok[sg]
        ed = np.flatnonzero(np.diff(np.concatenate([[0], mk.astype(int), [0]])))
        for b0, b1 in zip(ed[::2], ed[1::2]):
            for c0 in range(b0, b1 - 1, CH):
                r_ = np.arange(c0, min(c0 + CH + 1, b1))
                if len(r_) < 2: continue
                out = side[r_] * sg                                  # orizzontale verso l'esterno
                rb = P[r_] + out * (HW[r_, None] + RAIL_OFF); rb[:, 1] = P[r_, 1] - ROAD_DROP * RAIL_OFF / 1.6
                add_rail(f"guardrail_{tile_key(*rb[len(rb) // 2, [0, 2]])}", f"1WALL_rail_{tile_key(*rb[0, [0, 2]])}",
                         rb, out, flat[r_], S[r_] / 4, ends=(c0 == b0 and b0 > 0, r_[-1] == b1 - 1 and b1 < N))

    # ------------------------------------------------------------- rotonde: asfalto, banchine, segnaletica, guardrail
    from scipy.spatial import Delaunay
    m_paint = k.mat("ring_paint", [("txDiffuse", dds("paint.dds", Image.new("RGB", (8, 8), (226, 226, 220))))], amb=0.4, dif=0.55, spec=0.08, sexp=20)
    def poly_mesh(poly, extra, spacing=3.0, edge=1.5):
        """triangolazione di un poligono con fori: bordi infittiti + griglia interna, Delaunay, scarto dei
        triangoli col baricentro fuori; normali verso l'alto."""
        b = [np.asarray(shapely.segmentize(r_, edge).coords)[:-1] for r_ in (poly.exterior, *poly.interiors)]
        x0_, z0_, x1_, z1_ = poly.bounds
        gx_, gz_ = np.meshgrid(np.arange(x0_, x1_, spacing), np.arange(z0_, z1_, spacing))
        g2 = np.stack([gx_.ravel(), gz_.ravel()], 1); g2 = g2[shapely.contains_xy(poly.buffer(-1.0), g2[:, 0], g2[:, 1])]
        pts = np.concatenate([*b, np.asarray(extra, float).reshape(-1, 2), g2])
        pts = np.unique(np.round(pts, 4), axis=0)
        tri = Delaunay(pts).simplices; cen = pts[tri].mean(1)
        tri = tri[shapely.contains_xy(poly, cen[:, 0], cen[:, 1])]
        a_, b_, c_ = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        ar = (b_[:, 1] - a_[:, 1]) * (c_[:, 0] - a_[:, 0]) - (b_[:, 0] - a_[:, 0]) * (c_[:, 1] - a_[:, 1])
        tri[ar < 0] = tri[ar < 0][:, ::-1]
        return pts, tri[np.abs(ar) > 1e-6]
    def poly_normals(pl, outside):
        """tangenti e normali orizzontali (3D) di una polilinea (x,z); le normali puntano verso 'outside'."""
        tg = np.gradient(pl, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        n2 = np.stack([tg[:, 1], -tg[:, 0]], 1)
        mid = len(pl) // 2
        if not outside(pl[mid] + n2[mid] * 0.5): n2 = -n2
        z0 = np.zeros(len(pl))
        return np.stack([tg[:, 0], z0, tg[:, 1]], 1), np.stack([n2[:, 0], z0, n2[:, 1]], 1)
    up_strip = lambda A_, B_, v, u0, u1: ribbon(A_, B_, v, np.tile(up, (len(A_), 1)), u0, u1)
    for R in rings:
        nm, Yr = R["nm"], R["y"]
        pts, tri = poly_mesh(R["paved"], [R["E"]])
        yv = Yr + ring_crown(R, pts[:, 0], pts[:, 1])
        vv = np.stack([pts[:, 0], yv, pts[:, 1]], 1)
        k.mesh(f"1ROAD_ring_{nm}_0", vv, np.tile(up, (len(vv), 1)), np.stack([pts[:, 0] / 6.0, pts[:, 1] / 12.0], 1), tri.reshape(-1), m_side)
        lowest = Yr - mesh_h(pts[:, 0], pts[:, 1])
        print(f"rotonda {nm}: {len(tri)} triangoli, margine asfalto-terreno min {lowest.min():.2f} m")
        # bordi: esterno (aperto, da un lato della strada all'altro) e isola (chiuso, normali verso il centro)
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        isl = R["C"] + RING_RI * np.stack([np.cos(th), np.sin(th)], 1); isl = np.vstack([isl, isl[:1]])
        for part, pl, closed in (("out", R["edge"], False), ("isl", isl, True)):
            fl3, n3 = poly_normals(pl, lambda q: not R["paved"].buffer(0.05).contains(Point(q)))
            if closed: n3 = np.vstack([n3[:-1], n3[:1]]); fl3 = np.vstack([fl3[:-1], fl3[:1]])
            e3 = np.stack([pl[:, 0], Yr + ring_crown(R, pl[:, 0], pl[:, 1]), pl[:, 1]], 1)
            sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
            # banchina come quella della strada: 1.6 m, scende di ROAD_DROP
            vv, nn, uv, ii = up_strip(e3, e3 + n3 * 1.6 - up * ROAD_DROP, sl / 4, 0, 0.4)
            k.mesh(f"1SHOULDER_ring_{nm}_{part}", vv, nn, uv, ii, m_g["dirt"])
            # linea bianca continua a 30 cm dal bordo
            vv, nn, uv, ii = up_strip(e3 - n3 * 0.30 + up * 0.012, e3 - n3 * 0.45 + up * 0.012, sl / 4, 0, 1)
            k.mesh(f"ring_paint_{nm}_{part}", vv, nn, uv, ii, m_paint, shadows=False)
            rb = e3 + n3 * RAIL_OFF; rb[:, 1] = Yr - ROAD_DROP * RAIL_OFF / 1.6
            add_rail(f"guardrail_ring_{nm}_{part}", f"1WALL_rail_ring_{nm}_{part}", rb, n3, fl3, sl / 4, ends=(False, False))
    print(f"triangoli guardrail: {rail_tris}")

    # ------------------------------------------------------------- ponti: spalle e pile
    npier = 0
    ed = np.flatnonzero(np.diff(np.concatenate([[0], bridge.astype(int), [0]])))
    for b0, b1 in zip(ed[::2], ed[1::2]):
        if b1 - b0 < 3: continue
        def ground_under(j, half_len):
            """quota minima del terreno sotto l'impalcato attorno al campione j (fino a half_len m avanti/indietro)."""
            js = np.arange(max(j - int(half_len / STEP), b0), min(j + int(half_len / STEP), b1 - 1) + 1)
            q = (P[js][:, None, :] + side[js][:, None, :] * (np.linspace(-1, 1, 5)[None, :, None] * HW[js][:, None, None])).reshape(-1, 3)
            return float(mesh_h(q[:, 0], q[:, 2]).min())
        V, Nn, U, I = [], [], [], []
        def addb(m_):
            o = len(V); V.extend(m_[0]); Nn.extend(m_[1]); U.extend(m_[2]); I.extend([x + o for x in m_[3]])
        # spalle: blocco pieno sotto l'inizio e la fine dell'impalcato, interrato dalla parte del rilevato
        for j, sgn in ((b0, -1), (b1 - 1, 1)):
            f_ = flat[j]; yt = P[j, 1] - 0.45; yb = ground_under(j, 8) - 1.5
            if yt - yb < 0.3: continue
            c = P[j] + f_ * sgn * 2.25; c[1] = (yt + yb) / 2
            addb(box_uv(c, side[j], up, f_, (HW[j] + 1.05, (yt - yb) / 2, 2.75), CONC_TILE))
        # pile ogni ~24 m: fusto a setto + pulvino sotto la soletta
        nsp = max(1, int(round((b1 - b0) * STEP / 24)))
        for kk_ in range(1, nsp):
            j = b0 + int(round(kk_ * (b1 - b0) / nsp)); f_ = flat[j]
            ytop = P[j, 1] - DECK; yb = ground_under(j, 2) - 1.0
            if ytop - 0.6 - yb < 0.5: continue
            addb(box_uv((P[j, 0], ytop - 0.35, P[j, 2]), side[j], up, f_, (HW[j] + 0.7, 0.35, 0.9), CONC_TILE))
            addb(box_uv((P[j, 0], (ytop - 0.7 + yb) / 2, P[j, 2]), side[j], up, f_, (HW[j] * 0.6, (ytop - 0.7 - yb) / 2, 0.6), CONC_TILE))
            npier += 1
        if V: B.add(f"bridgepier_{tile_key(*P[(b0 + b1) // 2, [0, 2]])}", m_conc, V, Nn, U, I, shadows=True)
    print(f"ponti: {len(ed) // 2} con spalle, {npier} pile")

    # curve lente: raggio minimo < SLOW_R; cartelli a 200/100/50 m dall'ingresso, sul lato esterno
    SLOW_R = 45.0
    slow = Rc < SLOW_R
    ed = np.flatnonzero(np.diff(np.concatenate([[0], slow.astype(int), [0]])))
    curves = []
    for b0, b1 in zip(ed[::2], ed[1::2]):
        apex = b0 + int(np.argmin(Rc[b0:b1])); rmin = Rc[apex]
        e0 = apex
        while e0 > 0 and Rc[e0 - 1] < max(1.6 * rmin, rmin + 15) and np.sign(kl[e0 - 1]) == np.sign(kl[apex]): e0 -= 1
        e1 = apex
        while e1 < N - 1 and Rc[e1 + 1] < max(1.6 * rmin, rmin + 15) and np.sign(kl[e1 + 1]) == np.sign(kl[apex]): e1 += 1
        if curves and S[e0] - S[curves[-1][1]] < 30:   # curve ravvicinate: una sola sequenza di cartelli
            curves[-1][1] = max(curves[-1][1], e1); continue
        curves.append([e0, e1, int(np.sign(kl[apex])), rmin])
    CW_UV, CH_UV = 0.25, 0.5
    def place_signs(curves, P, side, flat, HW, S, bridge):
        """cartelli per un senso di marcia (array già orientati in quel senso)."""
        nsign = 0; prev_exit = 0.0
        for e0, e1, turn, rmin in curves:
            for dist in (200, 100, 50):
                sd_ = S[e0] - dist
                if sd_ < START_SIGN_MIN or sd_ < prev_exit + 20: continue
                j = int(np.clip(np.searchsorted(S, sd_), 0, N - 1))
                if bridge[max(0, j - 3):j + 4].any(): continue
                sg = -turn                                       # lato esterno della curva
                out = side[j] * sg; f_ = flat[j]
                c = P[j] + out * (HW[j] + RAIL_OFF + 0.9); gy = float(mesh_h(c[0], c[2])); c[1] = gy
                cell = SIGN_CELLS[(dist, turn)]; u0, v0 = (cell % 4) * CW_UV, (cell // 4) * CH_UV
                bw, b_lo, b_hi = 0.35, 0.6, 2.0
                V, Nn, U, I = [], [], [], []
                # fronte verso chi arriva (-fwd), retro verso +fwd
                for facing, (uu0, vv0) in ((-f_, (u0, v0)), (f_, ((SIGN_CELLS["back"] % 4) * CW_UV, (SIGN_CELLS["back"] // 4) * CH_UV))):
                    lx = np.cross(up, facing); lx /= np.linalg.norm(lx)   # chi guarda il cartello ha la sinistra in -lx
                    off = facing * 0.02
                    q = [c + off - lx * bw + up * b_lo, c + off + lx * bw + up * b_lo, c + off + lx * bw + up * b_hi, c + off - lx * bw + up * b_hi]
                    uvq = [(uu0 + 0.005, vv0 + CH_UV - 0.005), (uu0 + CW_UV - 0.005, vv0 + CH_UV - 0.005), (uu0 + CW_UV - 0.005, vv0 + 0.005), (uu0 + 0.005, vv0 + 0.005)]
                    o = len(V); V += [tuple(x) for x in q]; Nn += [tuple(facing)] * 4; U += uvq
                    tv = np.array(q); t1 = [o, o + 1, o + 2, o, o + 2, o + 3]
                    if np.dot(np.cross(tv[1] - tv[0], tv[2] - tv[0]), facing) < 0: t1 = [o, o + 2, o + 1, o, o + 3, o + 2]
                    I += t1
                # palo
                pu0, pv0 = (SIGN_CELLS["post"] % 4) * CW_UV, (SIGN_CELLS["post"] // 4) * CH_UV
                for a_ in (out, np.cross(up, out)):
                    for sgn_ in (1, -1):
                        nrm_e = a_ * sgn_; tg = np.cross(up, nrm_e) * 0.04; cc_ = c + nrm_e * 0.04 + (-f_ * 0.06)
                        q = [cc_ - tg - up * 0.3, cc_ + tg - up * 0.3, cc_ + tg + up * b_lo, cc_ - tg + up * b_lo]
                        o = len(V); V += [tuple(x) for x in q]; Nn += [tuple(nrm_e)] * 4
                        U += [(pu0 + 0.01, pv0 + 0.4), (pu0 + 0.05, pv0 + 0.4), (pu0 + 0.05, pv0 + 0.1), (pu0 + 0.01, pv0 + 0.1)]
                        tv = np.array(q); t1 = [o, o + 1, o + 2, o, o + 2, o + 3]
                        if np.dot(np.cross(tv[1] - tv[0], tv[2] - tv[0]), nrm_e) < 0: t1 = [o, o + 2, o + 1, o, o + 3, o + 2]
                        I += t1
                B.add(f"signs_{tile_key(c[0], c[2])}", m_sign, V, Nn, U, I, lod=700, shadows=True); nsign += 1
            prev_exit = S[e1]
        return nsign
    # entrambi i sensi (layout andata e ritorno): il lato esterno della curva è lo stesso,
    # cambiano progressiva di avvicinamento e verso della freccia
    nsign = place_signs(curves, P, side, flat, HW, S, bridge)
    rcurves = [[N - 1 - e1, N - 1 - e0, -turn, rmin] for e0, e1, turn, rmin in curves[::-1]]
    nsign += place_signs(rcurves, P[::-1], -side[::-1], -flat[::-1], HW[::-1], L - S[::-1], bridge[::-1])
    print(f"curve lente (R < {SLOW_R:g} m): {len(curves)}, cartelli (due sensi): {nsign}")

    # ------------------------------------------------------------- catarifrangenti
    m_refl_post = k.mat("reflector_post", [("txDiffuse", dds("refl_post.dds", Image.new("RGB", (8, 8), (150, 154, 158))))], amb=0.45, dif=0.55, spec=0.3, sexp=20)
    # catarifrangenti: emissivi fissi (simulano la retroriflessione dei fari, visibili anche senza CSP)
    m_refl = {c: k.mat(f"reflector_{c}", [("txDiffuse", dds(f"refl_{c}.dds", Image.new("RGB", (8, 8), rgb)))], amb=0.6, dif=0.4,
                       extra=(("ksEmissive", 0.0),)) for c, rgb in (("red", (230, 30, 20)), ("white", (245, 245, 240)))}
    for mm in m_refl.values():   # ksEmissive è un colore: riscrive il valore scalare di default
        props = k.materials[mm][3]; props[:] = [pp for pp in props if pp[0] != "ksEmissive"] + [("ksEmissive", 0.35)]
    # catarifrangenti sul guardrail ogni 24 m: rosso per chi ha il guardrail a destra, bianco per chi lo ha a sinistra
    nrefl = 0
    for sg in (1, -1):
        for sd_ in np.arange(START_SIGN_MIN, L - 10, 24.0):
            j = int(np.clip(np.searchsorted(S, sd_), 0, N - 1))
            if not rail_ok[sg][j]: continue
            out = side[j] * sg; f_ = flat[j]
            c = P[j] + out * (HW[j] + RAIL_OFF - 0.1); c[1] = P[j, 1] - ROAD_DROP * RAIL_OFF / 1.6 + 0.80
            # andata (verso +f): side=+1 è a sinistra -> bianco; ritorno: a destra -> rosso (e viceversa per sg=-1)
            for facing, col in ((-f_, "white" if sg > 0 else "red"), (f_, "red" if sg > 0 else "white")):
                q, nq_, uq, tq = facing_quad(c + facing * 0.02, facing, 0.05, 0, 0.1, (0, 0, 1, 1))
                B.add(f"refl_{tile_key(c[0], c[2])}", m_refl[col], q, nq_, uq, tq, lod=600, shadows=False)
            # piccolo supporto
            vv_ = box_mesh(c + up * 0.05, out, up, f_, (0.01, 0.06, 0.02))
            B.add(f"refl_{tile_key(c[0], c[2])}", m_refl_post, *vv_, lod=600, shadows=False); nrefl += 1
    print(f"catarifrangenti: {nrefl}")

    # ------------------------------------------------------------- edifici
    n_shared = n_coll = 0
    # edifici a più unità (DBGT): base comune = terreno più alto sotto tutto l'edificio, tetti coerenti fra le unità
    g_group = collections.defaultdict(lambda: -1e9)
    for _, pts, t in keep_b:
        if "group" in t: p = np.array(pts); g_group[t["group"]] = max(g_group[t["group"]], float(mesh_h(p[:, 0], p[:, 1]).max()))
    for bi, (bid, pts, t) in enumerate(keep_b):
        p = np.array(pts)
        if poly_area(pts) < 0: p = p[::-1]
        g = mesh_h(p[:, 0], p[:, 1]); g_lo, g_hi = g.min() - 0.6, g.max()
        if "group" in t: g_hi = g_group[t["group"]]
        bt = t["building"]
        lv = re.sub(r"[^\d.]", "", t.get("building:levels", ""))
        hgt = re.sub(r"[^\d.]", "", t.get("height", ""))
        if hgt: Hb = float(hgt)
        elif lv: Hb = float(lv) * 3.0 + 0.4
        else: Hb = {"garage": 3, "garages": 3, "shed": 3, "hut": 3, "cabin": 3.2, "industrial": 8, "warehouse": 8,
                    "commercial": 8, "church": 12, "apartments": 12, "farm_auxiliary": 5, "barn": 6}.get(bt, 6.4)
        if "group" in t:   # altezza misurata: resta esatta, i piani si allargano/stringono (2.5-3.6 m)
            Hb = float(np.clip(Hb, 2.5, 60)); nfl = max(1, int(round(Hb / 3)))
        else:
            Hb = float(np.clip(Hb, 2.5, 40))
            nfl = max(1, int(round(Hb / 3))); Hb = nfl * 3.0       # piani interi: niente finestre tagliate dal tetto
        top = g_hi + Hb
        indus = bt in ("industrial", "warehouse", "commercial", "retail", "farm_auxiliary", "barn")
        wm = m_wall[7] if indus else m_wall[bid % 7]
        V, Nn, U, I = [], [], [], []; Vc, Nc, Ic = [], [], []; nvc = 0
        per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))])
        n = len(p); cover = b_cover[bi]
        for j in range(n):
            a2_, b2_ = p[j], p[(j + 1) % n]
            dvec = b2_ - a2_; l = np.linalg.norm(dvec)
            if l < 0.05: continue
            out = np.array([dvec[1], -dvec[0]]) / l   # esterno per poligono orientato positivo
            if area2(a2_, b2_, a2_ + out) > 0: out = -out
            q = [(a2_[0], g_lo, a2_[1]), (b2_[0], g_lo, b2_[1]), (b2_[0], top, b2_[1]), (a2_[0], top, a2_[1])]
            # campate intere da ~4 m per parete (gli spigoli cadono sull'intonaco); pareti corte: solo intonaco
            u0, u1 = (0.0, 0.18) if l < 2.5 else (0.0, float(max(1, int(round(l / 4)))))
            v_lo = min((g_hi - g_lo) / 3, 0.12)                    # parte interrata/zoccolo: solo intonaco
            uv = [(u0, v_lo), (u1, v_lo), (u1, -nfl), (u0, -nfl)]
            o = len(V); V += q; U += uv; Nn += [(out[0], 0, out[1])] * 4
            tri = [o, o + 1, o + 2, o, o + 2, o + 3]
            tv = np.array(q); nrm_t = np.cross(tv[1] - tv[0], tv[2] - tv[0])
            if np.dot(nrm_t[[0, 2]], out) < 0: tri = [o, o + 2, o + 1, o, o + 3, o + 2]
            I += tri
            if cover is not None and LineString([a2_, b2_]).intersection(cover).length > 0.5 * l:
                n_shared += 1; continue
            o3 = np.array([out[0], 0, out[1]])
            cv_, cn_, ci_ = solid_slab([(a2_[0], g_lo, a2_[1]), (b2_[0], g_lo, b2_[1])], np.stack([-o3, -o3]), 0.3, 0, top - g_lo, caps=False)
            Vc.append(cv_); Nc.append(cn_); Ic.append(ci_ + nvc); nvc += len(cv_); n_coll += 1
        tk = tile_key(*p.mean(0))
        if V: B.add(f"wall_b{tk}", wm, V, Nn, U, I, lod=2500)   # solo grafica
        cx_, cz_ = p.mean(0); ck = f"{int((cx_ - X0) // 250)}_{int((cz_ - Z0) // 250)}"   # celle fisiche da 250 m
        if Vc: B.add(f"1WALL_bcol{ck}", m_col, np.concatenate(Vc), np.concatenate(Nc), np.zeros((nvc, 2)), np.concatenate(Ic), shadows=False, visible=False)
        # tetto
        rv, rn, ru, ri = roof(p, top, hip=(len(p) == 4 and not indus))
        if rv is not None: B.add(f"roof{tk}", m_roof if (len(p) == 4 and not indus) or bid % 3 == 0 else m_flat, rv, rn, ru, ri, lod=2500)

    print(f"collisione edifici: {n_coll} pareti, escluse {n_shared} condivise/interne")

    # ------------------------------------------------------------- alberi
    trees = []  # (x, z, height, width, variant)
    DENS = {2: 1 / 28, 5: 1 / 90, 6: 1 / 40, 0: 1 / 900, 3: 1 / 700, 1: 1 / 3000}
    DLUT = np.zeros(256); [DLUT.__setitem__(kk, vv) for kk, vv in DENS.items()]
    for tz in range(ntiles_z):
        for tx in range(ntiles_x):
            x0, z0 = X0 + tx * TILE, Z0 + tz * TILE
            nc = int(TILE * TILE / 28)
            cx = x0 + RNG.random(nc) * TILE; cz = z0 + RNG.random(nc) * TILE
            c = cls_at(cx, cz)
            dens = DLUT[c] * 28
            sel = RNG.random(nc) < dens
            if not sel.any(): continue
            cx, cz, c = cx[sel], cz[sel], c[sel]
            d, i = rtree.query(np.stack([cx, cz], 1))
            far_ok = np.isin(c, (2, 5)) & (RNG.random(len(c)) < 0.25)
            keep = (d > Pf[i, 3] + 4.5) & ((d < 350) | ((d < FAR_DIST - 100) & far_ok))
            for x, z, cc in zip(cx[keep], cz[keep], c[keep]):
                # varianti: 0,1,4 latifoglie, 2 cipresso, 3 ulivo, 5 conifera, 6-7 macchia
                if cc == 6: trees.append((x, z, RNG.uniform(3, 5), 4.5, 3))
                elif cc == 2:
                    hh = RNG.uniform(8, 16); v = int(RNG.choice([0, 1, 4, 5, 2], p=[.3, .2, .3, .15, .05]))
                    trees.append((x, z, hh, hh * (0.3 if v == 2 else 0.75), v))
                elif cc == 5:
                    hh = RNG.uniform(2, 4.5); trees.append((x, z, hh, hh, int(RNG.choice([6, 7, 3]))))
                else:
                    hh = RNG.uniform(6, 12); v = 2 if RNG.random() < 0.2 else int(RNG.choice([0, 1, 4]))
                    trees.append((x, z, hh, hh * (0.3 if v == 2 else 0.75), v))
    for e in osm:  # alberi singoli e filari
        t = e.get("tags", {})
        if e["type"] == "node" and t.get("natural") == "tree":
            x, z = geo.to_xz(e["lat"], e["lon"]); trees.append((float(x), float(z), 9, 7, int(RNG.choice([0, 1, 4]))))
        if e["type"] == "way" and t.get("natural") == "tree_row" and "geometry" in e:
            x, z = way_xz(e["geometry"])
            for q in resample(np.stack([x, z], 1), 7.0): trees.append((q[0], q[1], RNG.uniform(7, 12), 6, int(RNG.choice([0, 1, 2, 4]))))
    trees = np.array(trees)
    d, i = rtree.query(trees[:, :2]); trees = trees[d > Pf[i, 3] + 4.0]
    trees = trees[~np.isin(cls_at(trees[:, 0], trees[:, 1]), (4, 7, 8))]
    trees = trees[ring_dist(trees[:, 0], trees[:, 1]) > 4.0]
    if len(trees) > a.max_trees:
        d, _ = rtree.query(trees[:, :2])
        order = np.argsort(d + RNG.random(len(d)) * 200)   # tieni preferibilmente i vicini
        trees = trees[order[:a.max_trees]]
    isl = []   # isole delle rotonde: un cipresso al centro e una corona di ulivi
    for R in rings:
        isl.append((*R["C"], 13.0, 4, 2))
        for th in np.linspace(0, 2 * np.pi, 7, endpoint=False) + RNG.uniform(0, 1):
            isl.append((*(R["C"] + (RING_RI - 7.5) * np.array([np.cos(th), np.sin(th)])), RNG.uniform(4, 5.5), 4.5, 3))
    trees = np.concatenate([trees, np.array(isl)])
    ty = mesh_h(trees[:, 0], trees[:, 1]) - 0.3
    print(f"alberi: {len(trees)}")
    tk_arr = np.array([tile_key(x, z) for x, z in trees[:, :2]])
    for key in np.unique(tk_arr):
        sel = np.where(tk_arr == key)[0]
        for chunk in np.array_split(sel, max(1, len(sel) // 3800 + 1)):
            V, Nn, U, I = tree_geometry(trees[chunk], ty[chunk])
            B.add(f"trees{key}", m_tree, V, Nn, U, I, lod=1600, shadows=True)

    # ------------------------------------------------------------- layout: andata, ritorno, circuito
    # la geometria è comune (NAME.kn5, rotonde comprese); partenza, traguardi, box e sbarramenti di ogni layout
    # stanno in NAME_<layout>.kn5, caricato insieme alla geometria da models_<layout>.ini
    START_DIST, FINISH_BACK = 60.0, 100.0   # (anche START_SIGN_MIN, definito sopra); 100 m per frenare dopo l'arrivo
    NPIT = 4
    RM = (RING_RO + RING_RI) / 2            # asse della corsia delle rotonde
    def ring_frame(R, th):
        """punto sull'asse della corsia all'angolo th e direzione di marcia (senso antiorario: isola a sinistra)."""
        r = np.array([np.cos(th), np.sin(th)]); p = R["C"] + RM * r
        return np.array([p[0], R["y"], p[1]]), np.array([r[1], 0, -r[0]]), np.array([r[0], 0, r[1]])
    th_far = lambda R: math.atan2(R["fo"][1], R["fo"][0])    # lato opposto all'innesto
    th_near = lambda R: th_far(R) + math.pi
    def lap_path():
        """asse di un giro del circuito: rotonda A dal traguardo all'uscita, strada, giro completo della
        rotonda B, strada al contrario, rotonda A fino al traguardo."""
        A, Bq = rings
        def arc(R, th0, th1, step=2.0):   # marcia a th decrescente
            n = max(2, int(abs(th1 - th0) * RM / step))
            return np.array([ring_frame(R, t)[0] for t in np.linspace(th0, th1, n)])
        return np.concatenate([arc(A, th_far(A), th_far(A) - np.pi), P, arc(Bq, th_near(Bq), th_near(Bq) - 2 * np.pi),
                               P[::-1], arc(A, th_near(A), th_near(A) - np.pi)])
    def layout_kn5(lay):
        kk = KN5()
        def gate_pts(prefix, pl, pr, f):
            kk.dummy(prefix + "_L", dummy_matrix(pl + up * 1.0, f)); kk.dummy(prefix + "_R", dummy_matrix(pr + up * 1.0, f))
        ftex = kk.tex("finish.dds", write_dds(tex_finish()))
        mf = kk.mat("finish", [("txDiffuse", ftex)], amb=0.5, dif=0.55, spec=0.15, sexp=20)
        mglow = kk.mat("finish_lamp_glow", [("txDiffuse", ftex)], amb=0.6, dif=0.5)
        mcol = kk.mat("finish_collider", [("txDiffuse", kk.tex("finish_col.dds", write_dds(Image.new("RGBA", (4, 4), (0, 0, 0, 0)))))],
                      shader="ksPerPixelAT", amb=0, dif=0, spec=0, alphatest=True)
        if lay == "circuito":
            A, Bq = rings
            # traguardo sul lato opposto all'innesto della rotonda A: lo si attraversa una sola volta per giro
            # (la strada è percorsa nei due sensi); intertempo sul lato opposto della rotonda B
            for prefix, R in (("AC_TIME_0", A), ("AC_TIME_1", Bq)):
                p, t3, r3 = ring_frame(R, th_far(R))
                gate_pts(prefix, p - r3 * (RM - RING_RI + 0.5), p + r3 * (RING_RO - RM + 0.5), t3)
            for n in range(NPIT):   # griglia dietro il traguardo, sfalsata tra corsia interna ed esterna
                p, t3, r3 = ring_frame(A, th_far(A) + (14 + n * 9) / RM)
                m = dummy_matrix(p + up * 0.6 + r3 * (2.6 if n % 2 == 0 else -2.6), t3)
                kk.dummy(f"AC_START_{n}", m); kk.dummy(f"AC_PIT_{n}", m)
                if n == 0: kk.dummy("AC_HOTLAP_START_0", m)
            p0, f0, r3 = ring_frame(A, th_far(A))
            add_finish(kk, mf, mglow, mcol, p0, -r3, f0, RM - RING_RI, 0.0)
            return kk
        rev = lay == "ritorno"
        if rev: P_, fwd_, side_, HW_, nrm_, S_ = P[::-1], -fwd[::-1], -side[::-1], HW[::-1], nrm[::-1], L - S[::-1]
        else: P_, fwd_, side_, HW_, nrm_, S_ = P, fwd, side, HW, nrm, S
        def at(dist): return int(np.clip(np.searchsorted(S_, dist), 0, N - 1))
        def gate(prefix, i):
            gate_pts(prefix, P_[i] + side_[i] * (HW_[i] + 0.5), P_[i] - side_[i] * (HW_[i] + 0.5), fwd_[i])
        gate("AC_AB_START", at(START_DIST)); gate("AC_AB_FINISH", at(L - FINISH_BACK)); gate("AC_TIME_0", at(START_DIST))
        for n in range(NPIT):
            i = at(START_DIST - 15 - n * 10)
            p = P_[i] + nrm_[i] * 0.6 + side_[i] * (HW_[i] / 2 * (1 if n % 2 == 0 else -1))
            m = dummy_matrix(p, fwd_[i])
            kk.dummy(f"AC_START_{n}", m); kk.dummy(f"AC_PIT_{n}", m)
            if n == 0: kk.dummy("AC_HOTLAP_START_0", m)
        fi = at(L - FINISH_BACK)
        f0 = np.array([fwd_[fi, 0], 0, fwd_[fi, 2]]); f0 /= np.linalg.norm(f0)
        add_finish(kk, mf, mglow, mcol, P_[fi], side_[fi], f0, HW_[fi], 0.04)
        # sbarramenti: guardrail trasversale 1 m oltre ciascuna estremità della strada, verso la carreggiata;
        # le testate toccano il guardrail della rotonda (che prosegue quello della strada)
        msteel = kk.mat("guardrail_end", [("txDiffuse", kk.tex("steel_end.dds", write_dds(tex_steel())))], amb=0.45, dif=0.55, spec=0.35, sexp=25)
        for R in rings:
            fo3 = np.array([R["fo"][0], 0, R["fo"][1]]); la3 = np.array([R["lat"][0], 0, R["lat"][1]])
            w_ = R["hw"] + RAIL_OFF + 0.2
            ls = np.linspace(-w_, w_, int(2 * w_ / 1.0) + 1)[:, None]
            base2 = R["E"] + R["fo"] * 1.0
            rb = np.array([base2[0], R["y"], base2[1]]) + la3 * ls
            out = np.tile(fo3, (len(rb), 1)); fl = np.tile(la3, (len(rb), 1))
            blades, (cv_, cn_, ci_), posts = rail_geometry(rb, out, fl, ls[:, 0] / 4)
            V, Nn, U, I = [], [], [], []
            for vv, nn, uv, ii in blades + [tuple(np.asarray(x, float) for x in posts)]:
                o = len(V); V.extend(np.asarray(vv)); Nn.extend(np.asarray(nn)); U.extend(np.asarray(uv)); I.extend(np.asarray(ii) + o)
            kk.mesh(f"endbarrier_{R['nm']}", np.array(V, np.float32), np.array(Nn, np.float32), np.array(U, np.float32), np.array(I), msteel)
            kk.mesh(f"1WALL_endbarrier_{R['nm']}", cv_, cn_, np.zeros((len(cv_), 2)), ci_, mcol, shadows=False, visible=False)
        return kk
    def add_finish(kk, mf, mglow, mcol, p0, s0, f0, hw0, crown):
        """arrivo: linea a scacchi sull'asfalto (due falde col colmo 'crown' come la carreggiata, 1.6 m di
        profondità) e portale con striscione; p0 asse, s0 sinistra, f0 avanti, hw0 semilarghezza."""
        cu, cv = FIN_CELL["checker"]; V, Nn, U, I = [], [], [], []
        for a0, a1, h0, h1, u_0, u_1 in ((-1, 0, 0.0, crown, 0, 0.5), (0, 1, crown, 0.0, 0.5, 1)):
            q = [p0 + s0 * hw0 * a0 + up * (h0 + 0.012) - f0 * 0.8, p0 + s0 * hw0 * a1 + up * (h1 + 0.012) - f0 * 0.8,
                 p0 + s0 * hw0 * a1 + up * (h1 + 0.012) + f0 * 0.8, p0 + s0 * hw0 * a0 + up * (h0 + 0.012) + f0 * 0.8]
            o = len(V); V += [tuple(x) for x in q]; Nn += [(0, 1, 0)] * 4
            U += [(cu * 0.5 + u_0 * 0.5, cv * 0.5 + 0.5), (cu * 0.5 + u_1 * 0.5, cv * 0.5 + 0.5), (cu * 0.5 + u_1 * 0.5, cv * 0.5), (cu * 0.5 + u_0 * 0.5, cv * 0.5)]
            I += [o, o + 1, o + 2, o, o + 2, o + 3] if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), up) > 0 else [o, o + 2, o + 1, o, o + 3, o + 2]
        kk.mesh("finish_line", np.array(V, np.float32), np.array(Nn, np.float32), np.array(U, np.float32), np.array(I), mf, shadows=False)
        # portale: piloni oltre il guardrail, trave a 5.2-6.6 m, striscione su entrambe le facce
        span = hw0 + RAIL_OFF + 1.0; ytop = p0[1] + 6.6; V, Nn, U, I = [], [], [], []
        def addm(m_):
            o = len(V); V.extend(m_[0]); Nn.extend(m_[1]); U.extend(m_[2]); I.extend([x + o for x in m_[3]])
        for sgn in (1, -1):
            pc = p0 + s0 * span * sgn; gy = float(mesh_h(pc[0], pc[2])) - 0.5
            addm(box_mesh((pc[0], (gy + ytop) / 2, pc[2]), s0, up, f0, (0.25, (ytop - gy) / 2, 0.25), FIN_CELL["steel"]))
            cv_, cn_, _, ci_ = box_mesh((pc[0], (gy + ytop) / 2, pc[2]), s0, up, f0, (0.3, (ytop - gy) / 2, 0.3))
            kk.mesh(f"1WALL_finish_pillar_{'L' if sgn > 0 else 'R'}", np.array(cv_, np.float32), np.array(cn_, np.float32),
                    np.zeros((len(cv_), 2), np.float32), np.array(ci_), mcol, shadows=False, visible=False)
        bc = p0 + up * 5.9; bc[1] = p0[1] + 5.9
        addm(box_mesh(bc, s0, up, f0, (span + 0.25, 0.7, 0.15), FIN_CELL["steel"]))
        bu, bv = FIN_CELL["banner"]
        for facing in (-f0, f0):
            q, nq_, uq, tq = facing_quad(p0 + facing * 0.30, facing, span - 0.3, 5.25, 6.55,   # quote relative alla strada
                                         (bu * 0.5 + 0.005, bv * 0.5 + 0.005, bu * 0.5 + 0.495, bv * 0.5 + 0.495))
            o = len(V); V += q; Nn += nq_; U += uq; I += [x + o for x in tq]
        kk.mesh("finish_gantry", np.array(V, np.float32), np.array(Nn, np.float32), np.array(U, np.float32), np.array(I), mf)
        # due fari sotto la trave che illuminano la linea (luci CSP agganciate a queste mesh)
        for li, off in enumerate((-hw0 / 2, hw0 / 2)):
            lc = bc + s0 * off - up * 0.8
            gv_, gn_, gu_, gi_ = box_mesh(lc, s0, up, f0, (0.35, 0.08, 0.2), FIN_CELL["lamp"])
            kk.mesh(f"finish_lamp_{li}", np.array(gv_, np.float32), np.array(gn_, np.float32), np.array(gu_, np.float32), np.array(gi_), mglow, shadows=False)
    parts = [t.strip() for t in a.title.split(" - ")]
    rtitle = " - ".join(parts[::-1]) if len(parts) == 2 else a.title + " (ritorno)"
    atitle = a.title if len(parts) == 2 else a.title + " (andata)"
    LAYOUTS = [("andata", atitle, P), ("ritorno", rtitle, P[::-1]), ("circuito", a.title + " (circuito)", lap_path())]

    # ------------------------------------------------------------- linee AI
    def ai_lines():
        """andata/ritorno: asse della strada, bordi = carreggiata intera. Circuito: la strada è a doppio senso,
        quindi ogni senso usa la propria corsia di destra (bordi: linea di mezzeria e bordo asfalto);
        sulle rotonde l'asse della corsia da 12 m. Gli spigoli agli innesti sono raccordati."""
        yc = P[:, 1] + 0.02
        lines = {"andata": (np.c_[P[:, 0], P[:, 1] + 0.04, P[:, 2]], HW, HW, False)}
        lines["ritorno"] = (lines["andata"][0][::-1], HW[::-1], HW[::-1], False)
        LO = HW / 2
        def rpt(R, phi, lo=None):   # punto sull'asse della corsia della rotonda (phi crescente = senso di marcia)
            phi = np.atleast_1d(phi)[:, None]
            q = R["C"] + RM * (np.cos(phi) * R["fo"] + np.sin(phi) * R["lat"])
            return np.c_[q[:, 0], np.full(len(q), R["y"]), q[:, 1]]
        def arc(R, p0, p1):
            ph = np.linspace(p0, p1, max(3, int((p1 - p0) * RM / 1.0)))
            return rpt(R, ph), np.full(len(ph), RM - RING_RI), np.full(len(ph), RING_RO - RM)
        A, Bq = rings
        aA, aB = math.asin(LO[0] / RM), math.asin(LO[-1] / RM)
        road_out = np.c_[P[:, 0] - side[:, 0] * LO, yc, P[:, 2] - side[:, 2] * LO]   # andata, corsia di destra
        road_back = (np.c_[P[:, 0] + side[:, 0] * LO, yc, P[:, 2] + side[:, 2] * LO])[::-1]
        parts = [arc(A, 0.0, math.pi - aA), (road_out, LO, LO), arc(Bq, math.pi + aB, 3 * math.pi - aB),
                 (road_back, LO[::-1], LO[::-1]), arc(A, math.pi + aA, 2 * math.pi)]
        pts = np.concatenate([q[0] for q in parts]); sl = np.concatenate([q[1] for q in parts]); sr = np.concatenate([q[2] for q in parts])
        kinks = np.cumsum([len(q[0]) for q in parts])[:-1]           # innesti rotonda/rettilineo
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1))])
        ks = s[kinks]; Ltot = s[-1]
        dk = np.min(np.abs(s[:, None] - ks[None, :]), 1)
        w = np.clip(1 - dk / 30.0, 0, 1); w = w * w * (3 - 2 * w)        # raccordo solo entro 30 m dagli innesti
        # media gaussiana (sigma 7 m) sul percorso chiuso, ricampionato a 1 m
        t = np.arange(0, Ltot, 1.0); q = np.stack([np.interp(t, s, pts[:, j]) for j in range(3)], 1)
        wq = np.interp(t, s, w); slq, srq = np.interp(t, s, sl), np.interp(t, s, sr)
        kern = np.exp(-0.5 * (np.arange(-21, 22) / 7.0) ** 2); kern /= kern.sum()
        sm = np.stack([np.convolve(np.r_[q[-21:, j], q[:, j], q[:21, j]], kern, "valid") for j in (0, 2)], 1)
        q[:, [0, 2]] = q[:, [0, 2]] * (1 - wq[:, None]) + sm * wq[:, None]
        # sugli innesti la carreggiata è larga: margini presi dalla rotonda
        slq = np.maximum(slq, (RM - RING_RI) * wq); srq = np.maximum(srq, (RING_RO - RM) * wq * 0.5)
        lines["circuito"] = (q, slq, srq, True)
        return lines
    AI = ai_lines()

    nmesh = B.flush()
    out = os.path.join(a.out, a.name)
    os.makedirs(os.path.join(out, "extension"), exist_ok=True)
    k.save(os.path.join(out, a.name + ".kn5"), a.name)
    print(f"mesh: {nmesh + 4 * len(range(0, N - 1, CH))}, kn5: {os.path.getsize(os.path.join(out, a.name + '.kn5')) / 1e6:.0f} MB")
    write_common(out, a)
    for lay, title, path in LAYOUTS:
        layout_kn5(lay).save(os.path.join(out, f"{a.name}_{lay}.kn5"), f"{a.name}_{lay}")
        open(os.path.join(out, f"models_{lay}.ini"), "w").write(
            "".join(f"[MODEL_{j}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n" for j, f in enumerate((a.name + ".kn5", f"{a.name}_{lay}.kn5"))))
        plen = float(np.linalg.norm(np.diff(path[:, [0, 2]], axis=0), axis=1).sum())
        write_layout(out, lay, title, a, path, plen, HW, lat0, lon0, NPIT)
        pts_, sl_, sr_, closed_ = AI[lay]
        nai, lai = write_ai(os.path.join(out, lay, "ai", "fast_lane.ai"), pts_, sl_, sr_, closed_, K=16 if closed_ else 10)
        # linea ideale (aiuto visivo): stessi dati, senza griglia spaziale (flag 0)
        fl_ = open(os.path.join(out, lay, "ai", "fast_lane.ai"), "rb").read()
        open(os.path.join(out, lay, "data", "ideal_line.ai"), "wb").write(fl_[:16 + 20 * nai + 4 + 72 * nai] + struct.pack("<i", 0))
        print(f"  layout {lay}: {title}, {plen / 1000:.2f} km, linea AI {nai} punti / {lai / 1000:.2f} km")
    print("scritto", out)

# ============================================================================ helper geometria
def strip(left, right, v_coord, u0, u1):
    n = len(left)
    verts = np.empty((2 * n, 3)); verts[0::2] = left; verts[1::2] = right
    uv = np.empty((2 * n, 2)); uv[0::2, 0] = u0; uv[1::2, 0] = u1; uv[0::2, 1] = v_coord; uv[1::2, 1] = v_coord
    i = np.arange(n - 1) * 2
    tri = np.stack([i, i + 1, i + 2, i + 1, i + 3, i + 2], 1).reshape(-1)
    return verts, uv, tri

def oriented_strip(A_, B_, v_coord, u0, u1, facing):
    """striscia tra le polilinee A_ e B_ con triangoli e normali rivolti verso 'facing' (vettore o uno per punto)."""
    vv, uv, ii = strip(A_, B_, v_coord, u0, u1)
    fac = np.asarray(facing, float)
    fac = np.tile(fac, (len(A_), 1)) if fac.ndim == 1 else fac
    tri = ii.reshape(-1, 3)
    fn = np.cross(vv[tri[:, 1]] - vv[tri[:, 0]], vv[tri[:, 2]] - vv[tri[:, 0]])
    fl = np.einsum("ij,ij->i", fn, np.repeat(fac[:-1], 2, 0)) < 0; tri[fl] = tri[fl][:, ::-1]
    return vv, np.repeat(fac, 2, 0), uv, tri.reshape(-1)

def box_uv(c, ex, ey, ez, h, tile):
    """parallelepipedo come box_mesh ma con UV in metri (una ripetizione della texture ogni 'tile' m)."""
    c = np.asarray(c, float); ax = [np.asarray(e, float) for e in (ex, ey, ez)]
    V, N_, U, I = [], [], [], []
    for k_ in range(3):
        for sg in (1, -1):
            n = ax[k_] * sg; h1, h2 = h[(k_ + 1) % 3], h[(k_ + 2) % 3]
            a1, a2 = ax[(k_ + 1) % 3] * h1, ax[(k_ + 2) % 3] * h2
            fc = c + n * h[k_]
            q = [fc - a1 - a2, fc + a1 - a2, fc + a1 + a2, fc - a1 + a2]
            o = len(V); V += [tuple(x) for x in q]; N_ += [tuple(n)] * 4
            du, dv = 2 * h1 / tile, 2 * h2 / tile
            U += [(0, 0), (du, 0), (du, dv), (0, dv)]
            t1 = [o, o + 1, o + 2, o, o + 2, o + 3]
            if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n) < 0: t1 = [o, o + 2, o + 1, o, o + 3, o + 2]
            I += t1
    return V, N_, U, I

def solid_slab(base, out, thick, h0, h1, caps=True, ends=(True, True)):
    """lastra chiusa per le collisioni lungo una polilinea: facce su entrambi i lati, distanti 'thick'
    (mai complanari), normali verso l'esterno del solido. Blocca da entrambi i lati qualunque sia la
    convenzione di orientamento usata dalla fisica di AC."""
    base = np.asarray(base, float); out = np.asarray(out, float); up = np.array([0, 1.0, 0])
    i0, i1 = base + up * h0, base + up * h1; o0, o1 = i0 + out * thick, i1 + out * thick
    V, N_, I = [], [], []; cnt = 0
    def quads(A_, B_, facing):
        nonlocal cnt
        vv, _, ii = strip(A_, B_, np.zeros(len(A_)), 0, 1)
        tri = ii.reshape(-1, 3)
        fac = np.asarray(facing, float)
        fac = np.repeat(fac[:-1], 2, 0) if fac.ndim == 2 else np.tile(fac, (len(tri), 1))
        fn = np.cross(vv[tri[:, 1]] - vv[tri[:, 0]], vv[tri[:, 2]] - vv[tri[:, 0]])
        fl = np.einsum("ij,ij->i", fn, fac) < 0; tri[fl] = tri[fl][:, ::-1]
        nf = np.asarray(facing, float)
        V.append(vv); N_.append(np.repeat(nf, 2, 0) if nf.ndim == 2 else np.tile(nf, (len(vv), 1)))
        I.append(tri.reshape(-1) + cnt); cnt += len(vv)
    quads(i0, i1, -out); quads(o0, o1, out)
    if caps:
        quads(i1, o1, np.tile(up, (len(base), 1)))
        for e, e2, want in ((0, 1, ends[0]), (-1, -2, ends[1])):   # testate solo alle estremità reali
            if not want: continue
            f = base[e] - base[e2]; f[1] = 0; f /= np.linalg.norm(f) + 1e-9
            quads(np.stack([i0[e], i1[e]]), np.stack([o0[e], o1[e]]), f)
    return np.concatenate(V), np.concatenate(N_), np.concatenate(I)

def roof(p, top, hip):
    if hip:
        e = [p[(j + 1) % 4] - p[j] for j in range(4)]
        l02 = (np.linalg.norm(e[0]) + np.linalg.norm(e[2])) / 2; l13 = (np.linalg.norm(e[1]) + np.linalg.norm(e[3])) / 2
        if l02 >= l13: d = (e[0] - e[2]) / 2; half_w = l13 / 2
        else: d = (e[1] - e[3]) / 2; half_w = l02 / 2
        La = np.linalg.norm(d); d = d / La; half_l = La / 2
        c = p.mean(0); rise = half_w * math.tan(math.radians(22))
        r_len = max(0.0, half_l - half_w)
        R1 = np.array([*(c - d * r_len)]); R2 = np.array([*(c + d * r_len)])
        V, N_, U, I = [], [], [], []
        for j in range(4):
            a, b = p[j], p[(j + 1) % 4]
            ra = R1 if np.dot(a - c, d) < 0 else R2; rb = R1 if np.dot(b - c, d) < 0 else R2
            pts = [(a[0], top, a[1]), (b[0], top, b[1])]
            ridge = [(rb[0], top + rise, rb[1])] if (ra is rb) else [(rb[0], top + rise, rb[1]), (ra[0], top + rise, ra[1])]
            poly = np.array(pts + ridge)
            o = len(V)
            fn = np.cross(poly[1] - poly[0], poly[2] - poly[0])
            if np.linalg.norm(fn) < 1e-6: continue
            fn /= np.linalg.norm(fn)
            tri = [[o, o + 1, o + 2]] + ([[o, o + 2, o + 3]] if len(poly) == 4 else [])
            if fn[1] < 0: tri = [t_[::-1] for t_ in tri]; fn = -fn
            V += [tuple(q) for q in poly]; N_ += [tuple(fn)] * len(poly)
            ax = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            U += [(np.dot([q[0] - a[0], q[2] - a[1]], ax) / 3, -np.linalg.norm(np.cross(np.append(q[[0, 2]] - a, 0), np.append(ax, 0))) / 3) for q in poly]
            I += sum(tri, [])
        return V, N_, U, I
    pts = [tuple(q) for q in p]
    tris = triangulate(pts)
    if not tris: return None, None, None, None
    c0 = np.floor(np.mean(pts, 0) / 4) * 4   # UV relative all'edificio (valori piccoli)
    V = [(q[0], top, q[1]) for q in pts]; N_ = [(0, 1, 0)] * len(V); U = [((q[0] - c0[0]) / 4, (q[1] - c0[1]) / 4) for q in pts]
    return V, N_, U, [i for t in tris for i in t]

def tree_geometry(T, ty):
    V, N_, U, I = [], [], [], []
    A = TREE_ATLAS; cols, rows = (A["cols"], A["rows"]) if A else (2, 2); cu, cv, e = 1 / cols, 1 / rows, 0.002
    for (x, z, h, w, var), y in zip(T, ty):
        var = int(var)
        if A: wq = hq = h * A["ratio"][var]          # cella quadrata: lato = altezza albero x rapporto
        else: var = TREE_FALLBACK[var]; wq, hq = w, h
        u0, v0 = (var % cols) * cu, (var // cols) * cv
        ang = RNG.uniform(0, math.pi)
        for a in (ang, ang + math.pi / 2):
            dx, dz = math.cos(a) * wq / 2, math.sin(a) * wq / 2
            q = [(x - dx, y, z - dz), (x + dx, y, z + dz), (x + dx, y + hq, z + dz), (x - dx, y + hq, z - dz)]
            uv = [(u0 + e, v0 + cv - e), (u0 + cu - e, v0 + cv - e), (u0 + cu - e, v0 + e), (u0 + e, v0 + e)]
            # normali "a sfera": verso l'esterno sui bordi della chioma, più verso l'alto in cima
            # (lato al sole più chiaro di quello in ombra invece di un'illuminazione piatta)
            nq = []
            for px_, py_, pz_ in q:
                ox, oz = (px_ - x) / (wq / 2 + 1e-6), (pz_ - z) / (wq / 2 + 1e-6); hf = (py_ - y) / (hq + 1e-6)
                nv_ = np.array([ox * 0.8, 0.35 + 0.65 * hf, oz * 0.8]); nq.append(tuple(nv_ / np.linalg.norm(nv_)))
            for flip in (False, True):
                o = len(V); V += q; U += uv; N_ += nq
                I += [o, o + 2, o + 1, o, o + 3, o + 2] if not flip else [o, o + 1, o + 2, o, o + 2, o + 3]
    return V, N_, U, I

def write_ai(path, pts, side_l, side_r, closed, K=10, step=1.5):
    """linea AI di Assetto Corsa (fast_lane.ai, versione 7, come i file Kunos):
    header (7, n, 0, 0); n punti (x, y, z, progressiva, indice); n blocchi da 18 float
    (velocità, gas, freno, acc. laterale, raggio, bordo sinistro, bordo destro, camber, verso della curva ±1,
    normale xyz, distanza dal punto successivo, direzione xyz, tag, pendenza); griglia spaziale con celle
    da 10 m sul riquadro dei punti ±350 m, ognuna con i K punti più vicini al centro (ordinati per distanza).
    pts: asse (n, 3) nel senso di marcia; side_l/side_r: distanza dai bordi utilizzabili."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    ok = np.concatenate([[True], seg > 1e-6]); pts, s = pts[ok], s[ok]
    side_l, side_r = np.asarray(side_l, float)[ok], np.asarray(side_r, float)[ok]
    n = max(3, int(s[-1] / step)); t = np.linspace(0, s[-1], n + 1 if not closed else n, endpoint=not closed)
    p = np.stack([np.interp(t, s, pts[:, j]) for j in range(3)], 1)
    sl, sr = np.interp(t, s, side_l), np.interp(t, s, side_r)
    n = len(p)
    nxt = np.roll(p, -1, 0) if closed else np.vstack([p[1:], p[-1:] + (p[-1] - p[-2])])
    d = nxt - p; seglen = np.linalg.norm(d, axis=1); fw = d / seglen[:, None]
    # curvatura su ±6 campioni (~9 m): raggio e verso della curva
    i6 = (np.arange(n) + 6) % n if closed else np.minimum(np.arange(n) + 6, n - 1)
    j6 = (np.arange(n) - 6) % n if closed else np.maximum(np.arange(n) - 6, 0)
    a2 = np.arctan2(fw[i6, 0], fw[i6, 2]) - np.arctan2(fw[j6, 0], fw[j6, 2]); a2 = (a2 + np.pi) % (2 * np.pi) - np.pi
    arc = np.maximum(np.abs(i6 - j6) * step, step)
    kap = a2 / arc; radius = np.clip(1 / np.maximum(np.abs(kap), 1e-4), 0, 5000)
    turn = np.sign(np.cross(fw[j6], fw[i6])[:, 1]); turn[turn == 0] = 1
    # velocità indicativa (l'AI di AC calcola comunque la propria): aderenza laterale ~1 g, frenata 8, accelerazione 4 m/s²
    v = np.minimum(np.sqrt(9.81 * 1.0 * radius), 60.0)
    for _ in range(2 if closed else 1):
        for i in range(n - 2, -1, -1) if not closed else [*range(n - 1, -1, -1)]:
            j = (i + 1) % n; v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * 8.0 * seglen[i]))
        for i in range(1, n) if not closed else range(n):
            j = (i - 1) % n; v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * 4.0 * seglen[j]))
    vn = np.roll(v, -1) if closed else np.append(v[1:], v[-1])
    gas = np.where(vn >= v - 1e-3, 1.0, 0.0); brake = np.clip((v - vn) / np.maximum(seglen, 1e-3) / 8.0, 0, 1)
    lat_g = v * v * kap / 9.81
    prog = np.concatenate([[0], np.cumsum(seglen[:-1])])
    o = bytearray(struct.pack("<4i", 7, n, 0, 0))
    o += np.rec.fromarrays([p[:, 0], p[:, 1], p[:, 2], prog, np.arange(n)], formats="<f4,<f4,<f4,<f4,<i4").tobytes()
    ex = np.stack([v, gas, brake, lat_g, radius, sl, sr, np.zeros(n), turn,
                   np.zeros(n), np.ones(n), np.zeros(n), seglen, fw[:, 0], fw[:, 1], fw[:, 2], np.zeros(n), fw[:, 1]], 1)
    o += struct.pack("<i", n) + ex.astype("<f4").tobytes()
    CS, MG = 10.0, 350.0
    mn = p.min(0) - MG; mx = p.max(0) + MG
    nx, nz = int((mx[0] - mn[0]) / CS), int((mx[2] - mn[2]) / CS)
    o += struct.pack("<i3f3fifi", 1, mx[0], 0, mx[2], mn[0], 0, mn[2], K, CS, nx)
    tree = cKDTree(p[:, [0, 2]])
    cz = mn[2] + (np.arange(nz) + .5) * CS
    for ix in range(nx):
        _, idx = tree.query(np.stack([np.full(nz, mn[0] + (ix + .5) * CS), cz], 1), k=K)
        col = np.concatenate([np.full((nz, 1), K), idx], 1).astype("<i4")
        o += struct.pack("<i", nz) + col.tobytes()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f: f.write(bytes(o))
    return n, prog[-1] + (seglen[-1] if closed else 0)

def write_common(out, a):
    """file comuni a tutti i layout: configurazione CSP e crediti."""
    cfg = (f"[GRASS_FX]\nGRASS_MATERIALS={', '.join(a.grassfx_mats)}\nOCCLUDING_MATERIALS=road, road_side, terrain_dirt\n"
           "SHAPE_SIZE=1.2\nSHAPE_WIDTH=1\n\n"
           # condizioni: buio (sole sotto l'orizzonte) e nebbia
           "[CONDITION_0]\nNAME=ITIN_NIGHT\nINPUT=SUN\nLUT=(|0=0|84=0|90=1|180=1)\nLAG=0.9\n\n"
           "[CONDITION_1]\nNAME=ITIN_FOG\nINPUT=FOG\nLUT=(|0=0|0.25=0|0.55=1|1=1)\nLAG=0.9\n\n"
           # fari dell'arrivo emissivi di notte
           "[MATERIAL_ADJUSTMENT_0]\nACTIVE=1\nDESCRIPTION=fari arrivo accesi\nMATERIALS=finish_lamp_glow\n"
           "KEY_0=ksEmissive\nVALUE_0=255, 214, 160, 0.012\nVALUE_0_OFF=0, 0, 0\nCONDITION=ITIN_NIGHT\n\n"
           # fari sul portale d'arrivo (le mesh esistono solo nel kn5 del layout caricato)
           "[LIGHT_SERIES_0]\nACTIVE=1\nDESCRIPTION=fari arrivo\nMESHES=finish_lamp_0, finish_lamp_1\nOFFSET=0,-0.2,0\n"
           "DIRECTION=0,-1,0\nSPOT=150\nSPOT_SHARPNESS=0.3\nRANGE=25\nRANGE_GRADIENT_OFFSET=0.3\nDIFFUSE_CONCENTRATION=0.8\n"
           "COLOR=255, 245, 230, 0.06\nFADE_AT=800\nFADE_SMOOTH=100\nCONDITION=ITIN_NIGHT\n\n")
    open(os.path.join(out, "extension", "ext_config.ini"), "w").write(cfg)
    credits = ["# Crediti", "",
               "- Strade, uso del suolo: © OpenStreetMap contributors, ODbL — https://www.openstreetmap.org/copyright",
               "- Rilievo: Terrain Tiles (Mapzen/AWS Open Data; fonti tra cui SRTM, EU-DEM, © Copernicus)",
               "- Texture fotografiche e modelli 3D degli alberi: Poly Haven, CC0 — https://polyhaven.com/license"]
    if a.buildings: credits.append("- Edifici: Overture Maps Foundation, Microsoft ML Buildings, ODbL")
    if getattr(a, "dbgt", False): credits.append(f"- Edifici di {a.dbgt_comuni}: Regione Lazio, "
                                                 "Database Geotopografico v. 2020, CC BY 4.0 — https://geoportale.regione.lazio.it")
    if a.sat: credits.append(f"- Immagini satellitari: {SAT_CREDIT} — https://creativecommons.org/licenses/by/4.0/")
    open(os.path.join(out, "CREDITS.md"), "w").write("\n".join(credits) + "\n")

def write_layout(out, lay, title, a, P, L, HW, lat0, lon0, NPIT):
    """cartelle del layout: LAYOUT/data, LAYOUT/map.png, ui/LAYOUT (P: asse nel senso di marcia, un giro per il circuito)."""
    circuit = lay == "circuito"
    ldir, udir = os.path.join(out, lay), os.path.join(out, "ui", lay)
    for d in (os.path.join(ldir, "data"), os.path.join(ldir, "ai"), udir): os.makedirs(d, exist_ok=True)
    surf = ""
    for i, (key, fr, wav, add, sinh, valid, vib) in enumerate([
            ("ROAD", 1.0, "", 0, 0, 1, 0), ("SHOULDER", 0.92, "", 0, 0, 1, 0.05),
            ("GRASS", 0.6, "grass.wav", 1, 0.03, 1, 0.2)]):
        # NIENTE "WALL" qui: è la chiave interna dei muri di AC (nessuna pista Kunos la ridefinisce);
        # ridefinita come superficie normale le mesh 1WALL non fermano più l'auto
        surf += (f"[SURFACE_{i}]\nKEY={key}\nFRICTION={fr}\nDAMPING=0\nWAV={wav}\nWAV_PITCH=0\nFF_EFFECT=NULL\n"
                 f"DIRT_ADDITIVE={add}\nIS_VALID_TRACK={valid}\nBLACK_FLAG_TIME=0\nSIN_HEIGHT={sinh}\nSIN_LENGTH=0.5\n"
                 f"IS_PITLANE=0\nVIBRATION_GAIN={vib}\nVIBRATION_LENGTH=0.6\n\n")
    open(os.path.join(ldir, "data", "surfaces.ini"), "w").write(surf)
    open(os.path.join(ldir, "data", "lighting.ini"), "w").write("[LIGHTING]\nSUN_PITCH_ANGLE=45\nSUN_HEADING_ANGLE=0\n")
    MARGIN, MAXS = 20, 1600
    x0, x1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 2].min(), P[:, 2].max()
    scale = max(x1 - x0, z1 - z0) / (MAXS - 2 * MARGIN)
    Wm, Hm = int((x1 - x0) / scale) + 2 * MARGIN, int((z1 - z0) / scale) + 2 * MARGIN
    xoff, zoff = -x0 + MARGIN * scale, -z0 + MARGIN * scale
    im = Image.new("RGBA", (Wm, Hm), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    dr.line([((p[0] + xoff) / scale, (p[2] + zoff) / scale) for p in P[::3]], fill=(255, 255, 255, 255), width=10, joint="curve")
    im.save(os.path.join(ldir, "map.png"))
    open(os.path.join(ldir, "data", "map.ini"), "w").write(
        f"[PARAMETERS]\nWIDTH={Wm}\nHEIGHT={Hm}\nMARGIN={MARGIN}\nSCALE_FACTOR={scale:.5f}\nMAX_SIZE={MAXS}\n"
        f"X_OFFSET={xoff:.3f}\nZ_OFFSET={zoff:.3f}\nDRAWING_SIZE=10\n")
    def outline(size, w, bg):
        sc = (size - 40) / max(x1 - x0, z1 - z0)
        ox = (size - (x1 - x0) * sc) / 2; oz = (size - (z1 - z0) * sc) / 2
        pts = [((p[0] - x0) * sc + ox, (p[2] - z0) * sc + oz) for p in P[::3]]
        im = Image.new("RGBA", (size, size), bg); dr = ImageDraw.Draw(im)
        dr.line(pts, fill=(255, 255, 255, 255), width=w, joint="curve")
        for pt, col in (((pts[0], (60, 200, 90, 255)),) if circuit else ((pts[0], (60, 200, 90, 255)), (pts[-1], (220, 60, 60, 255)))):
            dr.ellipse([pt[0] - w * 1.6, pt[1] - w * 1.6, pt[0] + w * 1.6, pt[1] + w * 1.6], fill=col)
        return im
    outline(512, 6, (0, 0, 0, 0)).save(os.path.join(udir, "outline.png"))
    outline(512, 6, (40, 46, 52, 255)).convert("RGB").save(os.path.join(udir, "preview.png"))
    ui = {"name": title,
          "description": f"Ciociare Tracks - {title}",
          "tags": ["circuit", "Italy", "real road"] if circuit else ["A2B", "Italy", "real road", "point to point"],
          "geotags": [f"{lat0:.5f}", f"{lon0:.5f}"], "country": "Italy", "city": "",
          "length": f"{L:.0f}", "width": f"{2 * HW.mean():.1f} m", "pitboxes": str(NPIT), "run": "counter-clockwise" if circuit else "A2B",
          "author": "build_track_osm.py", "version": "2.1"}
    json.dump(ui, open(os.path.join(udir, "ui_track.json"), "w"), indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
