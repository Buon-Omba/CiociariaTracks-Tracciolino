#!/usr/bin/env python3
"""Genera una pista Assetto Corsa (A2B, solo pratica, senza AI) da un GeoJSON LineString.

Uso: python3 build_track.py itinerario.geojson OUT_DIR [--name itinerario] [--width 7] [--elev elev.json]

elev.json (opzionale): lista di quote in metri, una per ogni punto del GeoJSON.
"""
import argparse, json, math, os, struct
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ----------------------------------------------------------------------------- geometria
def load_line(path):
    d = json.load(open(path))
    if d.get("type") == "FeatureCollection":
        d = d["features"][0]
    g = d["geometry"] if "geometry" in d else d
    c = g["coordinates"]
    if g["type"] == "MultiLineString":
        c = [p for l in c for p in l]
    out = []
    for p in c:
        if not out or (p[0], p[1]) != (out[-1][0], out[-1][1]):
            out.append(p)
    return out

def project(coords):
    lon = np.array([p[0] for p in coords]); lat = np.array([p[1] for p in coords])
    lat0, lon0 = lat.mean(), lon.mean()
    R = 6378137.0
    east = np.radians(lon - lon0) * R * math.cos(math.radians(lat0))
    north = np.radians(lat - lat0) * R
    return east, north, lat0, lon0

def resample(pts, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], 1)

def smooth(pts, sigma_m, step):
    """Gaussiana lungo l'ascissa curvilinea; estremi bloccati."""
    r = int(3 * sigma_m / step)
    if r < 1:
        return pts
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / sigma_m) ** 2); k /= k.sum()
    padded = np.concatenate([np.repeat(pts[:1], r, 0), pts, np.repeat(pts[-1:], r, 0)])
    out = np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(pts.shape[1])], 1)
    return out

# ----------------------------------------------------------------------------- texture (DDS RGBA8 con mipmap)
def write_dds(img):
    img = img.convert("RGBA")
    w, h = img.size
    mips = []; cur = img
    while True:
        mips.append(cur)
        if cur.size == (1, 1): break
        cur = cur.resize((max(1, cur.size[0] // 2), max(1, cur.size[1] // 2)), Image.LANCZOS)
    hdr = struct.pack("<4s7I44x", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x8, h, w, w * 4, 0, len(mips))
    pf = struct.pack("<2I4s5I", 32, 0x41, b"\0\0\0\0", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<4I4x", 0x1000 | 0x8 | 0x400000, 0, 0, 0)
    data = b"".join(m.tobytes("raw", "BGRA") for m in mips)
    return hdr + pf + caps + data

def noise(size, scale, seed):
    rng = np.random.default_rng(seed)
    acc = np.zeros(size[::-1])
    for octave in range(5):
        f = 2 ** octave
        small = rng.random((max(1, size[1] * f // scale), max(1, size[0] * f // scale)))
        im = Image.fromarray((small * 255).astype(np.uint8)).resize(size, Image.BICUBIC)
        acc += np.asarray(im, float) / 255 / f
    acc -= acc.min(); acc /= acc.max()
    return acc

def tex_asphalt(road_w, period):
    W, H = 512, 1024                       # u = larghezza strada, v = 'period' metri
    n = noise((W, H), 64, 1) * 0.6 + np.random.default_rng(2).random((H, W)) * 0.4
    base = 52 + n * 30
    rgb = np.stack([base, base, base * 1.03], -1)
    px_per_m = W / road_w
    def stripe(c0, c1, v0=0, v1=H, col=225):
        rgb[v0:v1, int(c0):int(c1)] = rgb[v0:v1, int(c0):int(c1)] * 0.15 + col * 0.85
    lw = 0.12 * px_per_m
    edge = 0.25 * px_per_m
    stripe(edge, edge + lw); stripe(W - edge - lw, W - edge)                # bordi continui
    dash = int(H * 4.5 / period)                                            # mezzeria tratteggiata 4.5 m / 'period'
    stripe(W / 2 - lw / 2, W / 2 + lw / 2, 0, dash)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

def tex_grass(seed=3):
    S = 512
    n = noise((S, S), 32, seed); f = np.random.default_rng(seed + 1).random((S, S))
    v = n * 0.7 + f * 0.3
    rgb = np.stack([60 + v * 45, 85 + v * 55, 35 + v * 25], -1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

def tex_dirt():
    S = 512
    v = noise((S, S), 32, 7) * 0.6 + np.random.default_rng(8).random((S, S)) * 0.4
    rgb = np.stack([95 + v * 50, 85 + v * 45, 60 + v * 35], -1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

# ----------------------------------------------------------------------------- KN5 writer
class KN5:
    def __init__(self):
        self.textures = []   # (name, bytes)
        self.materials = []  # dict
        self.children = []   # nodes under root
    def b_str(self, s):
        b = s.encode("latin1"); return struct.pack("<i", len(b)) + b
    def add_texture(self, name, data):
        self.textures.append((name, data))
    def add_material(self, name, tex, ambient=0.4, diffuse=0.6, specular=0.05, spec_exp=10):
        self.materials.append(dict(name=name, tex=tex, props=[("ksAmbient", ambient), ("ksDiffuse", diffuse),
            ("ksSpecular", specular), ("ksSpecularEXP", spec_exp), ("ksEmissive", 0.0), ("ksAlphaRef", 0.0)]))
        return len(self.materials) - 1
    def add_dummy(self, name, matrix):
        self.children.append(("dummy", name, matrix))
    def add_mesh(self, name, verts, normals, uvs, idx, mat):
        assert len(verts) < 65536
        self.children.append(("mesh", name, (verts.astype(np.float32), normals.astype(np.float32),
                                              uvs.astype(np.float32), idx.astype(np.uint16), mat)))
    def save(self, path, rootname):
        o = bytearray(b"sc6969" + struct.pack("<ii", 6, 0))
        o += struct.pack("<i", len(self.textures))
        for n, d in self.textures:
            o += struct.pack("<i", 1) + self.b_str(n) + struct.pack("<i", len(d)) + d
        o += struct.pack("<i", len(self.materials))
        for m in self.materials:
            o += self.b_str(m["name"]) + self.b_str("ksPerPixel") + bytes([0, 0]) + struct.pack("<i", 0)
            o += struct.pack("<i", len(m["props"]))
            for pn, pv in m["props"]:
                o += self.b_str(pn) + struct.pack("<f", pv) + b"\0" * 36
            o += struct.pack("<i", 1) + self.b_str("txDiffuse") + struct.pack("<i", 0) + self.b_str(m["tex"])
        ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        o += struct.pack("<i", 1) + self.b_str(rootname) + struct.pack("<i", len(self.children)) + b"\1"
        o += struct.pack("<16f", *ident)
        for kind, name, data in self.children:
            if kind == "dummy":
                o += struct.pack("<i", 1) + self.b_str(name) + struct.pack("<i", 0) + b"\1" + struct.pack("<16f", *data)
            else:
                v, n, uv, idx, mat = data
                # tangente: asse u approssimato
                tan = np.zeros_like(v); tan[:, 0] = 1
                o += struct.pack("<i", 2) + self.b_str(name) + struct.pack("<i", 0) + b"\1"
                o += bytes([1, 1, 0])                          # castShadows, visible, transparent
                o += struct.pack("<i", len(v))
                o += np.concatenate([v, n, uv, tan], 1).astype("<f4").tobytes()
                o += struct.pack("<i", len(idx)) + idx.astype("<u2").tobytes()
                c = (v.min(0) + v.max(0)) / 2; r = float(np.linalg.norm(v - c, axis=1).max())
                o += struct.pack("<ii", mat, 0) + struct.pack("<ff", 0, 0) + struct.pack("<4f", *c, r) + b"\1"
        open(path, "wb").write(bytes(o))

def dummy_matrix(pos, fwd, up=(0, 1, 0)):
    f = np.array(fwd, float); f /= np.linalg.norm(f)
    u = np.array(up, float)
    x = np.cross(u, f); x /= np.linalg.norm(x)
    u = np.cross(f, x)
    return [*x, 0, *u, 0, *f, 0, *pos, 1]

# ----------------------------------------------------------------------------- costruzione
def strip_mesh(left, right, v_coord, u0, u1, up_y):
    """Striscia tra due polilinee (Nx3). Restituisce verts, normals, uvs, idx."""
    n = len(left)
    verts = np.empty((2 * n, 3)); verts[0::2] = left; verts[1::2] = right
    uv = np.empty((2 * n, 2)); uv[0::2, 0] = u0; uv[1::2, 0] = u1; uv[0::2, 1] = v_coord; uv[1::2, 1] = v_coord
    normals = np.zeros_like(verts); normals[:, 1] = 1
    i = np.arange(n - 1) * 2
    # winding: cross(b-a, c-a) verso l'alto (verificato su drift.kn5); 'left' = lato +X
    tri = np.stack([i, i + 1, i + 2, i + 1, i + 3, i + 2], 1).reshape(-1)
    return verts, normals, uv, tri

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("geojson"); ap.add_argument("out")
    ap.add_argument("--name", default="itinerario")
    ap.add_argument("--title", default="Itinerario")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--elev", default=None)
    ap.add_argument("--smooth", type=float, default=6.0, help="sigma levigatura in metri")
    a = ap.parse_args()

    coords = load_line(a.geojson)
    east, north, lat0, lon0 = project(coords)
    elev = np.zeros(len(coords))
    if a.elev:
        elev = np.array(json.load(open(a.elev)), float)
        assert len(elev) == len(coords), "elev.json deve avere una quota per punto"
    # AC: X = est, Y = su, Z = -nord
    P = np.stack([east, elev, -north], 1)
    STEP = 2.0
    P = resample(P, STEP)
    P = smooth(P, a.smooth, STEP)
    if a.elev:  # quote più levigate (i DEM sono rumorosi)
        P[:, 1] = smooth(P[:, 1:2], 40.0, STEP)[:, 0]
    P = resample(P, STEP)
    P[:, 1] -= P[:, 1].min()

    d = np.gradient(P, axis=0)
    fwd = d / np.linalg.norm(d, axis=1, keepdims=True)
    flat = np.stack([fwd[:, 0], np.zeros(len(P)), fwd[:, 2]], 1)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    side = np.cross([0, 1, 0], flat)                      # = asse X dei dummy (lato "L" di AC)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]

    # curvatura per statistiche
    h = np.arctan2(flat[:, 0], flat[:, 2]); dh = np.abs(np.angle(np.exp(1j * np.diff(h))))
    rad = STEP / np.maximum(dh, 1e-9)
    print(f"lunghezza {L:.0f} m, punti {len(P)}, raggio min {rad.min():.1f} m, curve <15m: {(rad < 15).sum()}")

    hw = a.width / 2
    ROAD_Y = 0.03
    k = KN5()
    period = 12.0
    k.add_texture("asphalt.dds", write_dds(tex_asphalt(a.width, period)))
    k.add_texture("grass.dds", write_dds(tex_grass()))
    k.add_texture("dirt.dds", write_dds(tex_dirt()))
    m_road = k.add_material("road", "asphalt.dds", 0.35, 0.55, 0.08, 20)
    m_grass = k.add_material("grass", "grass.dds", 0.4, 0.6, 0.0, 1)
    m_dirt = k.add_material("verge", "dirt.dds", 0.4, 0.6, 0.0, 1)

    up = np.array([0, 1, 0])
    CH = 300  # punti per blocco (~600 m)
    VERGE = 1.2
    SHOULDER = 12.0
    for ci, i0 in enumerate(range(0, len(P) - 1, CH)):
        sl = slice(i0, min(i0 + CH + 1, len(P)))
        c, sd, v = P[sl], side[sl], s[sl] / period
        y = up * ROAD_Y
        # strada: 3 file di vertici (bordo, centro rialzato, bordo) per il colmo
        crown = up * 0.04
        Lr, Cr, Rr = c + sd * hw + y, c + y + crown, c - sd * hw + y
        for part, (A, B, u0, u1) in enumerate([(Lr, Cr, 0, .5), (Cr, Rr, .5, 1)]):
            vv, nn, uu, ii = strip_mesh(A, B, v, u0, u1, ROAD_Y)
            k.add_mesh(f"1ROAD_{ci}_{part}", vv, nn, uu, ii, m_road)
        # banchina sterrata + erba, su entrambi i lati, che scende al terreno
        for sgn, nm in ((1, "L"), (-1, "R")):
            e0 = c + sgn * sd * hw + y
            e1 = c + sgn * sd * (hw + VERGE) + up * 0.0
            e2 = c + sgn * sd * (hw + VERGE + SHOULDER) - up * 0.05
            for A, B, mat, key, tag, tile in ((e0, e1, m_dirt, "1GRASS", "v", 4.0), (e1, e2, m_grass, "1GRASS", "g", 6.0)):
                if sgn > 0: A, B = B, A
                vv, nn, uu, ii = strip_mesh(A, B, s[sl] / tile, 0, np.linalg.norm(B[0] - A[0]) / tile, 0)
                k.add_mesh(f"{key}_{tag}{nm}_{ci}", vv, nn, uu, ii, mat)

    # terreno: griglia piatta sotto tutto (solo in pianura; con quote resta come 'rete di sicurezza')
    if not a.elev:
        pad = 300; T = 250.0
        x0, x1 = P[:, 0].min() - pad, P[:, 0].max() + pad
        z0, z1 = P[:, 2].min() - pad, P[:, 2].max() + pad
        xs = np.arange(x0, x1 + T, T); zs = np.arange(z0, z1 + T, T)
        GY = -0.08
        for bi, zb in enumerate(range(0, len(zs) - 1, 20)):
            zz = zs[zb:zb + 21]
            X, Z = np.meshgrid(xs, zz)
            verts = np.stack([X.ravel(), np.full(X.size, GY), Z.ravel()], 1)
            nrm = np.zeros_like(verts); nrm[:, 1] = 1
            uv = np.stack([X.ravel() / 8, Z.ravel() / 8], 1)
            nx = len(xs); tris = []
            for r in range(len(zz) - 1):
                for q in range(nx - 1):
                    p0 = r * nx + q
                    tris += [p0, p0 + nx, p0 + 1, p0 + nx, p0 + nx + 1, p0 + 1]
            k.add_mesh(f"1GRASS_ground_{bi}", verts, nrm, uv, np.array(tris), m_grass)

    # ---------------------------------------------------------------- dummy AC_
    def at(dist):
        i = int(np.clip(np.searchsorted(s, dist), 0, len(P) - 1)); return i
    START_DIST, FINISH_BACK = 60.0, 30.0
    i_start, i_fin = at(START_DIST), at(L - FINISH_BACK)
    def gate(prefix, i):
        p = P[i] + up * 1.0
        k.add_dummy(prefix + "_L", dummy_matrix(p + side[i] * (hw + 0.5), flat[i]))
        k.add_dummy(prefix + "_R", dummy_matrix(p - side[i] * (hw + 0.5), flat[i]))
    gate("AC_AB_START", i_start)
    gate("AC_AB_FINISH", i_fin)
    gate("AC_TIME_0", i_start)
    NPIT = 4
    for n in range(NPIT):
        i = at(START_DIST - 15 - n * 10)
        p = P[i] + up * (ROAD_Y + 0.6) + side[i] * (hw / 2 if n % 2 == 0 else -hw / 2)
        m = dummy_matrix(p, flat[i])
        for pre in ("AC_START_", "AC_PIT_", "AC_HOTLAP_START_"):
            if pre == "AC_HOTLAP_START_" and n > 0: continue
            k.add_dummy(f"{pre}{n}", m)

    # ---------------------------------------------------------------- output
    out = os.path.join(a.out, a.name)
    for sub in ("data", "ui"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    k.save(os.path.join(out, a.name + ".kn5"), a.name)

    sysurf = """[SURFACE_0]
KEY=ROAD
FRICTION=0.99
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_1]
KEY=GRASS
FRICTION=0.6
DAMPING=0
WAV=grass.wav
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=1
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.03
SIN_LENGTH=0.5
IS_PITLANE=0
VIBRATION_GAIN=0.2
VIBRATION_LENGTH=0.6
"""
    open(os.path.join(out, "data", "surfaces.ini"), "w").write(sysurf)
    open(os.path.join(out, "data", "lighting.ini"), "w").write("[LIGHTING]\nSUN_PITCH_ANGLE=45\nSUN_HEADING_ANGLE=0\n")

    # mappa
    MARGIN, MAXS = 20, 1600
    x0, x1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 2].min(), P[:, 2].max()
    scale = max(x1 - x0, z1 - z0) / (MAXS - 2 * MARGIN)
    Wm, Hm = int((x1 - x0) / scale) + 2 * MARGIN, int((z1 - z0) / scale) + 2 * MARGIN
    xoff, zoff = -x0 + MARGIN * scale, -z0 + MARGIN * scale
    pix = [((p[0] + xoff) / scale, (p[2] + zoff) / scale) for p in P[::3]]
    im = Image.new("RGBA", (Wm, Hm), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    dr.line(pix, fill=(255, 255, 255, 255), width=10, joint="curve")
    im.save(os.path.join(out, "map.png"))
    open(os.path.join(out, "data", "map.ini"), "w").write(
        f"[PARAMETERS]\nWIDTH={Wm}\nHEIGHT={Hm}\nMARGIN={MARGIN}\nSCALE_FACTOR={scale:.5f}\nMAX_SIZE={MAXS}\n"
        f"X_OFFSET={xoff:.3f}\nZ_OFFSET={zoff:.3f}\nDRAWING_SIZE=10\n")

    # ui
    def outline(size, w, bg):
        sc = (size - 40) / max(x1 - x0, z1 - z0)
        ox = (size - (x1 - x0) * sc) / 2; oz = (size - (z1 - z0) * sc) / 2
        pts = [((p[0] - x0) * sc + ox, (p[2] - z0) * sc + oz) for p in P[::3]]
        im = Image.new("RGBA", (size, size), bg); dr = ImageDraw.Draw(im)
        dr.line(pts, fill=(255, 255, 255, 255), width=w, joint="curve")
        for pt, col in ((pts[0], (60, 200, 90, 255)), (pts[-1], (220, 60, 60, 255))):
            dr.ellipse([pt[0] - w * 1.6, pt[1] - w * 1.6, pt[0] + w * 1.6, pt[1] + w * 1.6], fill=col)
        return im
    outline(512, 6, (0, 0, 0, 0)).save(os.path.join(out, "ui", "outline.png"))
    outline(512, 6, (40, 46, 52, 255)).convert("RGB").save(os.path.join(out, "ui", "preview.png"))
    ui = {
        "name": a.title, "description": f"Strada generata da GeoJSON ({L/1000:.2f} km). Solo pratica, nessuna linea AI.",
        "tags": ["A2B", "Italy", "real road", "point to point"],
        "geotags": [f"{lat0:.5f}", f"{lon0:.5f}"], "country": "Italy", "city": "",
        "length": f"{L:.0f}", "width": f"{a.width:.1f} m", "pitboxes": str(NPIT), "run": "A2B",
        "author": "build_track.py", "version": "1.0",
    }
    json.dump(ui, open(os.path.join(out, "ui", "ui_track.json"), "w"), indent=2, ensure_ascii=False)
    print("scritto", out)

if __name__ == "__main__":
    main()
