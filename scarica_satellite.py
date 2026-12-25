#!/usr/bin/env python3
"""Scarica le tessere satellitari Sentinel-2 cloudless 2016 (EOX) che coprono percorso + orizzonte in dati/sat/.

python3 scarica_satellite.py itinerario.geojson [margine_km=10] [zoom=14]

Licenza: CC BY 4.0 (solo il layer 2016; gli anni successivi sono CC BY-NC-SA e NON vanno usati).
Attribuzione obbligatoria: "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH
(Contains modified Copernicus Sentinel data 2016)".
"""
import json, math, os, sys, time, urllib.request

URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"   # layer 2016
geo = json.load(open(sys.argv[1]))
if geo.get("type") == "FeatureCollection": geo = geo["features"][0]
g = geo.get("geometry", geo); c = g["coordinates"]
if g["type"] == "MultiLineString": c = [p for l in c for p in l]
margin = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
z = int(sys.argv[3]) if len(sys.argv) > 3 else 14
lat0 = sum(p[1] for p in c) / len(c)
dlat = margin / 111.32; dlon = margin / (111.32 * math.cos(math.radians(lat0)))
la0, la1 = min(p[1] for p in c) - dlat, max(p[1] for p in c) + dlat
lo0, lo1 = min(p[0] for p in c) - dlon, max(p[0] for p in c) + dlon
n = 2 ** z
tx = lambda lon: int((lon + 180) / 360 * n)
ty = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
xs = range(tx(lo0), tx(lo1) + 1); ys = range(ty(la1), ty(la0) + 1)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dati", "sat"); os.makedirs(out, exist_ok=True)
todo = [(x, y) for x in xs for y in ys if not os.path.exists(os.path.join(out, f"{z}_{x}_{y}.jpg"))]
print(f"tessere z{z}: {len(xs) * len(ys)}, da scaricare: {len(todo)}")
for i, (x, y) in enumerate(todo):
    req = urllib.request.Request(URL.format(z=z, x=x, y=y), headers={"User-Agent": "build_track_osm"})
    for tent in range(4):
        try:
            data = urllib.request.urlopen(req, timeout=30).read(); break
        except Exception as e:
            print("  errore", x, y, e); time.sleep(2 + 3 * tent)
    else: sys.exit("download fallito")
    dst = os.path.join(out, f"{z}_{x}_{y}.jpg")
    open(dst + ".part", "wb").write(data); os.replace(dst + ".part", dst)
    if i % 50 == 0: print(f"  {i + 1}/{len(todo)}")
    time.sleep(0.05)
print("fatto")
