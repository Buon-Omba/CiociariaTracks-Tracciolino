#!/usr/bin/env python3
"""Atlante di billboard per gli alberi, renderizzato da modelli 3D CC0 di Poly Haven (https://polyhaven.com).

uv run --no-project --with numpy --with pillow --with moderngl python genera_alberi.py

Scarica i modelli glTF (solo geometria + texture diffuse) in dati/modelli/ (non versionata) e scrive
dati/texture/trees_atlas.png (4x2 celle quadrate) + trees_atlas.json (rapporto lato cella / altezza albero).
"""
import json, math, os, struct, urllib.request
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.join(ROOT, "dati", "modelli"); OUT = os.path.join(ROOT, "dati", "texture")
CELL = 1024; SS = 2                        # risoluzione cella e supersampling
# varianti nell'ordine usato da build_track_osm.py:
# (asset, schiacciamento orizzontale, rotazione vista in gradi, albero scelto per altezza se il file ne contiene più d'uno)
VARIANTS = [("island_tree_01", 1.0, 0, None), ("jacaranda_tree", 1.0, 30, None), ("fir_tree_01", 0.55, 0, 0),  # 2 cipresso
            ("island_tree_02", 1.0, 0, None), ("island_tree_03", 1.0, 0, None), ("fir_tree_01", 1.0, 60, 1),  # 3 ulivo, 4 latifoglia, 5 conifera
            ("island_tree_02", 1.0, 100, None), ("island_tree_01", 1.0, 120, None)]                          # 6-7 macchia

def fetch(asset):
    d = os.path.join(MOD, asset); os.makedirs(d, exist_ok=True)
    req = lambda u: urllib.request.Request(u, headers={"User-Agent": "build_track_osm"})
    g = json.load(urllib.request.urlopen(req(f"https://api.polyhaven.com/files/{asset}")))["gltf"]["1k"]["gltf"]
    files = {os.path.basename(g["url"]): g["url"]}
    files.update({k: v["url"] for k, v in g.get("include", {}).items() if k.endswith(".bin") or "_diff_" in k})
    for rel, url in files.items():
        dst = os.path.join(d, rel)
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True); print("  scarico", rel)
        with urllib.request.urlopen(req(url)) as r, open(dst + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b: break
                f.write(b)
        os.replace(dst + ".part", dst)
    return os.path.join(d, os.path.basename(g["url"]))

def load_gltf(path):
    """mesh triangolate con trasformazioni applicate: lista di (pos, normali, uv, indici, immagine diffusa)."""
    G = json.load(open(path)); base = os.path.dirname(path)
    bufs = [np.fromfile(os.path.join(base, b["uri"]), np.uint8) for b in G["buffers"]]
    CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    def acc(i):
        a = G["accessors"][i]; bv = G["bufferViews"][a["bufferView"]]
        dt = np.dtype(CT[a["componentType"]]); nc = NC[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0); stride = bv.get("byteStride", 0) or dt.itemsize * nc
        raw = bufs[bv["buffer"]][off:off + stride * (a["count"] - 1) + dt.itemsize * nc]
        arr = np.lib.stride_tricks.as_strided(raw.view(np.uint8), (a["count"], dt.itemsize * nc), (stride, 1))
        return np.ascontiguousarray(arr).view(dt).reshape(a["count"], nc)
    def mat_of(node):
        if "matrix" in node: return np.array(node["matrix"], float).reshape(4, 4).T
        T = np.eye(4); T[:3, 3] = node.get("translation", [0, 0, 0])
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        R = np.eye(4); R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        S = np.diag([*node.get("scale", [1, 1, 1]), 1]); return T @ R @ S
    imgs = {}
    def image(mi):
        if mi is None: return None
        t = G["materials"][mi].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if t is None: return None
        uri = G["images"][G["textures"][t["index"]]["source"]]["uri"]
        if uri not in imgs: imgs[uri] = Image.open(os.path.join(base, uri)).convert("RGB")
        return imgs[uri]
    out = []
    def walk(ni, M):
        node = G["nodes"][ni]; M = M @ mat_of(node)
        if "mesh" in node:
            for pr in G["meshes"][node["mesh"]]["primitives"]:
                at = pr["attributes"]
                P = acc(at["POSITION"]).astype(float); P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                Nn = acc(at["NORMAL"]).astype(float) @ np.linalg.inv(M[:3, :3])
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
                UV = acc(at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else np.zeros((len(P), 2))
                I = acc(pr["indices"]).ravel().astype(np.uint32) if "indices" in pr else np.arange(len(P), dtype=np.uint32)
                out.append((P, Nn, UV, I, image(pr.get("material")), root))
        for c in node.get("children", []): walk(c, M)
    for root in G["scenes"][G.get("scene", 0)]["nodes"]: walk(root, np.eye(4))
    return out

def pick(parts, rank):
    """file con più alberi (un nodo radice ciascuno): tieni il rank-esimo per altezza."""
    if rank is None: return parts
    roots = sorted({p[5] for p in parts}, key=lambda r: -max(np.ptp(p[0][:, 1]) for p in parts if p[5] == r))
    return [p for p in parts if p[5] == roots[min(rank, len(roots) - 1)]]

def render(ctx, parts, squeeze, rot):
    a = math.radians(rot); Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    sq = np.diag([squeeze, 1, squeeze])
    parts = [(P @ Ry.T @ sq, (Nn @ Ry.T) @ np.diag([1 / squeeze, 1, 1 / squeeze]), UV, I, im) for P, Nn, UV, I, im, _ in parts]
    allp = np.concatenate([p[0] for p in parts]); lo, hi = allp.min(0), allp.max(0)
    hgt = hi[1] - lo[1]; F = max(hi[0] - lo[0], hgt) * 1.02; cx = (lo[0] + hi[0]) / 2
    R = CELL * SS
    fbo = ctx.simple_framebuffer((R, R), components=4); fbo.use(); ctx.clear(0, 0, 0, 0); ctx.enable(ctx.DEPTH_TEST)
    prog = ctx.program(vertex_shader="""#version 330
        uniform vec4 fr; uniform vec2 zr; in vec3 p; in vec3 n; in vec2 t; out vec3 vn; out vec2 vt; out float hy;
        void main(){ gl_Position = vec4((p.x-fr.x)/fr.z*2.0-1.0, (p.y-fr.y)/fr.z*2.0-1.0, (zr.y-p.z)/(zr.y-zr.x)*2.0-1.0, 1.0);
                     vn = n; vt = t; hy = (p.y-fr.y)/fr.w; }""",
        fragment_shader="""#version 330
        uniform sampler2D tx; uniform int has; in vec3 vn; in vec2 vt; in float hy; out vec4 o;
        void main(){ vec3 c = has==1 ? texture(tx, vec2(vt.x, vt.y)).rgb : vec3(0.35,0.3,0.25);
          vec3 N = normalize(vn); vec3 L = normalize(vec3(-0.45, 0.8, 0.4));
          float d = abs(dot(N, L));                          // foglie a doppia faccia
          float ao = 0.62 + 0.38 * clamp(hy, 0.0, 1.0);      // chioma più scura in basso/interno
          o = vec4(c * (0.5 + 0.6 * d) * ao, 1.0); }""")
    prog["fr"].value = (cx - F / 2, lo[1], F, hgt); prog["zr"].value = (lo[2] - 1, hi[2] + 1)
    for P, Nn, UV, I, im in parts:
        vbo = ctx.buffer(np.c_[P, Nn, UV].astype("f4").tobytes()); ibo = ctx.buffer(I.astype("u4").tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f 3f 2f", "p", "n", "t")], ibo, index_element_size=4)
        if im is not None:
            tex = ctx.texture(im.size, 3, im.tobytes()); tex.build_mipmaps(); tex.use(0); prog["has"].value = 1
        else: prog["has"].value = 0
        vao.render(); vbo.release(); ibo.release()
    img = Image.frombytes("RGBA", (R, R), fbo.read(components=4)).transpose(Image.FLIP_TOP_BOTTOM)
    return img.resize((CELL, CELL), Image.LANCZOS), F / hgt

def main():
    import moderngl
    ctx = moderngl.create_standalone_context(backend="egl")
    atlas = Image.new("RGBA", (CELL * 4, CELL * 2), (0, 0, 0, 0)); ratios = []
    cache = {}
    for k, (asset, squeeze, rot, rank) in enumerate(VARIANTS):
        print(f"[{k}] {asset}")
        if asset not in cache: cache[asset] = load_gltf(fetch(asset))
        cell, ratio = render(ctx, pick(cache[asset], rank), squeeze, rot)
        atlas.paste(cell, ((k % 4) * CELL, (k // 4) * CELL)); ratios.append(round(ratio, 4))
    a = np.asarray(atlas).copy(); a[..., 3] = np.where(a[..., 3] > 110, 255, 0)
    rgb = Image.fromarray(a[..., :3]).filter(ImageFilter.MaxFilter(9))   # colore sotto i trasparenti: niente aloni
    o = np.asarray(rgb).copy(); m = a[..., 3] > 0; o[m] = a[..., :3][m]
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.dstack([o, a[..., 3]]).astype(np.uint8), "RGBA").save(os.path.join(OUT, "trees_atlas.png"))
    json.dump({"cols": 4, "rows": 2, "ratio": ratios, "variants": [v[0] for v in VARIANTS]},
              open(os.path.join(OUT, "trees_atlas.json"), "w"), indent=1)
    print("scritto dati/texture/trees_atlas.png", ratios)

if __name__ == "__main__":
    main()
