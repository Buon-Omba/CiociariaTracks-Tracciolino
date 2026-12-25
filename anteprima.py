"""Rendering offline di un kn5 (texture DDS RGBA non compresse) - viste pilota lungo la strada."""
import struct, sys, math, numpy as np, moderngl
from PIL import Image
# più kn5 sovrapposti: 'pista.kn5+pista_layout.kn5' (geometria comune + layout)
tex = {}; mats = []; meshes = []; dummies = {}
for path in sys.argv[1].split('+'):
    f = open(path, 'rb'); r = f.read; moff = len(mats)
    def i(): return struct.unpack('<i', r(4))[0]
    def s(): return r(i()).decode('latin1')
    r(6); v = i(); i()
    for _ in range(i()):
        i(); n = s(); d = r(i())
        if d[:4] == b'DDS ':
            h, w = struct.unpack('<II', d[12:20])
            if struct.unpack('<I', d[80:84])[0] & 0x4:   # FourCC (DXT1/DXT5): decodifica il livello 0 con Pillow
                import io; tex[n] = np.asarray(Image.open(io.BytesIO(d)).convert('RGBA'))
            else:
                tex[n] = np.frombuffer(d[128:128 + w * h * 4], np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]]
    for _ in range(i()):
        n = s(); sh = s(); bm = r(1)[0]; at = r(1)[0]; i()
        pr = {}
        for _ in range(i()): pn = s(); pr[pn] = struct.unpack('<f', r(40)[:4])[0]
        tx = {}
        for _ in range(i()): sn = s(); i(); tx[sn] = s()
        ml = sh.startswith('ksMultilayer_objsp')   # colore = txDiffuse(uv) * txDetailR(uv * multR) * magicMult
        mats.append((n, tx.get('txDiffuse'), at, tx.get('txDetailR') if ml else None, pr.get('multR', 1.0), pr.get('magicMult', 1.0)))
    def node():
        c = i(); n = s(); ch = i(); r(1)
        if c == 1:
            m = struct.unpack('<16f', r(64)); dummies[n] = m
        else:
            fl = r(3); vc = i(); V = np.frombuffer(r(vc * 44), '<f4').reshape(vc, 11).copy(); ic = i(); I = np.frombuffer(r(ic * 2), '<u2').copy()
            mid = i(); i(); lod = struct.unpack('<ff', r(8)); bs = struct.unpack('<4f', r(16)); rend = r(1)[0]
            if fl[1] and rend: meshes.append((n, V, I, mid + moff, lod[1], np.array(bs[:3])))   # salta le mesh invisibili (solo fisica)
        for _ in range(ch): node()
    node()
print(len(meshes), 'mesh', sum(len(m[2]) for m in meshes) // 3, 'tri')
ctx = moderngl.create_standalone_context(backend='egl')
W, H = 960, 540
fbo = ctx.framebuffer(ctx.renderbuffer((W, H), samples=4), ctx.depth_renderbuffer((W, H), samples=4))
out = ctx.framebuffer(ctx.renderbuffer((W, H)))
prog = ctx.program(vertex_shader='''#version 330
uniform mat4 mvp; in vec3 p; in vec3 n; in vec2 t; out vec3 vn; out vec2 vt; out vec3 wp;
void main(){ gl_Position = mvp*vec4(p,1); vn=n; vt=t; wp=p; }''', fragment_shader='''#version 330
uniform sampler2D tx; uniform sampler2D dt; uniform int ml; uniform float mult; uniform float magic;
uniform vec3 eye; uniform int at; in vec3 vn; in vec2 vt; in vec3 wp; out vec4 o;
void main(){ vec4 c = texture(tx, vt); if(at==1 && c.a<0.5) discard;
 if(ml==1) c.rgb = c.rgb * texture(dt, vt * mult).rgb * magic;
 vec3 L = normalize(vec3(0.4,0.8,-0.3)); float l = 0.45 + 0.6*max(dot(normalize(vn),L),0.0);
 float fog = 1.0-exp(-length(wp-eye)/2500.0);
 o = vec4(mix(c.rgb*l, vec3(0.70,0.78,0.88), fog), 1.0); }''')
gtx = {}
for n, a in tex.items():
    t = ctx.texture((a.shape[1], a.shape[0]), 4, a.tobytes()); t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8; gtx[n] = t
vaos = []
for n, V, I, mid, lod, c in meshes:
    vbo = ctx.buffer(V[:, :8].astype('f4').tobytes()); ibo = ctx.buffer(I.astype('i4').tobytes())
    vaos.append((ctx.vertex_array(prog, [(vbo, '3f 3f 2f', 'p', 'n', 't')], ibo), mid, lod, c, n))
def look(eye, tgt, fov=55):
    f_ = tgt - eye; f_ /= np.linalg.norm(f_); sx = np.cross(f_, [0, 1, 0]); sx /= np.linalg.norm(sx); u = np.cross(sx, f_)
    Vm = np.eye(4); Vm[0, :3] = sx; Vm[1, :3] = u; Vm[2, :3] = -f_; Vm[:3, 3] = -Vm[:3, :3] @ eye
    nr, fr = 0.3, 6000; t = 1 / math.tan(math.radians(fov) / 2)
    Pm = np.array([[t * H / W, 0, 0, 0], [0, t, 0, 0], [0, 0, -(fr + nr) / (fr - nr), -2 * fr * nr / (fr - nr)], [0, 0, -1, 0]])
    return Pm @ Vm
def render(eye, tgt, fov=55):
    fbo.use(); ctx.clear(0.62, 0.74, 0.9); ctx.enable(moderngl.DEPTH_TEST)
    prog['mvp'].write((look(np.array(eye, float), np.array(tgt, float), fov)).T.astype('f4').tobytes()); prog['eye'].value = tuple(eye)
    for vao, mid, lod, c, n in vaos:
        if lod > 0 and np.linalg.norm(c - eye) > lod: continue
        name, txn, at, det, mult, magic = mats[mid]
        gtx[txn].use(0); prog['at'].value = int(at); prog['ml'].value = int(det is not None)
        if det is not None: gtx[det].use(1); prog['dt'].value = 1; prog['mult'].value = mult; prog['magic'].value = magic
        vao.render()
    ctx.copy_framebuffer(out, fbo)
    return Image.frombytes('RGB', (W, H), out.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
# percorso: ricostruito dai centri delle mesh 1ROAD_* (strisce) -> uso i vertici di 1ROAD in ordine di nome
road = sorted([m for m in meshes if m[0].startswith('1ROAD_') and m[0].count('_') == 2 and m[0].endswith('_0')], key=lambda m: int(m[0].split('_')[1]))
C = np.concatenate([m[1][1::2, :3] for m in road])  # vertici centrali (colmo)
seg = np.linalg.norm(np.diff(C, axis=0), axis=1); S_ = np.concatenate([[0], np.cumsum(seg)])
# inquadrature: progressiva in m (vista pilota), -progressiva (aerea) oppure 'ex:ey:ez:tx:ty:tz' (camera libera)
# 'sNNNN': vista laterale della strada alla progressiva NNNN (ponti)
shots = [tuple(map(float, x.split(':'))) if ':' in x else (x if x.startswith('s') else float(x)) for x in sys.argv[3].split(',')]
imgs = []
for sd in shots:
    if isinstance(sd, str):
        j = int(np.searchsorted(S_, float(sd[1:]))); p = C[j]; d = C[min(j + 5, len(C) - 1)] - C[max(j - 5, 0)]; d[1] = 0; d /= np.linalg.norm(d)
        sx = np.cross(d, [0, 1, 0]); im = render(p + sx * 55 + d * 25 + [0, 2, 0], p - [0, 3, 0], 60)
        from PIL import ImageDraw; ImageDraw.Draw(im).text((8, 8), f"{sd[1:]} m (laterale)", fill=(255, 255, 0)); imgs.append(im); continue
    if isinstance(sd, tuple):
        im = render(np.array(sd[:3]), np.array(sd[3:]))
        from PIL import ImageDraw; ImageDraw.Draw(im).text((8, 8), 'camera %.0f,%.0f,%.0f' % sd[:3], fill=(255, 255, 0)); imgs.append(im); continue
    if sd < 0:  # vista aerea
        j = int(np.searchsorted(S_, -sd)); p = C[j]; d = C[min(j + 40, len(C) - 1)] - p; d[1] = 0; d /= np.linalg.norm(d)
        im = render(p - d * 260 + [0, 140, 0], p + d * 150)
    else:
        j = int(np.searchsorted(S_, sd)); p = C[j]; q = C[min(j + 15, len(C) - 1)]
        d = q - p; d /= np.linalg.norm(d); sx = np.cross(d, [0, 1, 0]); sx /= np.linalg.norm(sx)
        eye = p + [0, 1.15, 0] + sx * 1.6; im = render(eye, eye + d * 50)
    from PIL import ImageDraw; ImageDraw.Draw(im).text((8, 8), f"{abs(sd):.0f} m{' (aerea)' if sd < 0 else ''}", fill=(255, 255, 0))
    imgs.append(im)
cols = 2; rows = (len(imgs) + 1) // 2
grid = Image.new('RGB', (W * cols, H * rows))
for k, im in enumerate(imgs): grid.paste(im, ((k % cols) * W, (k // cols) * H))
grid.save(sys.argv[2]); print('ok')
