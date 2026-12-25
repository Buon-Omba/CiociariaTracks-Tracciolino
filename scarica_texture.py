#!/usr/bin/env python3
"""Scarica le texture diffuse CC0 da Poly Haven (https://polyhaven.com, licenza CC0) in dati/texture/.

python3 scarica_texture.py [risoluzione=2k]
"""
import json, os, sys, urllib.request
TEXTURES = {   # nome usato da build_track_osm.py -> asset Poly Haven
    "asphalt": "asphalt_04", "asphalt_side": "asphalt_02", "grass": "sparse_grass", "field": "withered_grass", "forest": "forest_leaves_02",
    "urban": "grass_ground", "dirt": "gravel_ground_01", "far": "aerial_grass_rock",
    "wall_0": "plastered_wall", "wall_1": "yellow_plaster", "wall_2": "red_plaster_weathered",
    "wall_3": "white_plaster_rough_01", "wall_4": "grey_plaster",
    "roof_tiles": "clay_roof_tiles_02", "roof_flat": "bitumen", "concrete": "concrete_wall_008",
}
res = sys.argv[1] if len(sys.argv) > 1 else "2k"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dati", "texture"); os.makedirs(out, exist_ok=True)
for name, asset in TEXTURES.items():
    dst = os.path.join(out, f"{name}.jpg")
    if os.path.exists(dst): continue
    req = lambda u: urllib.request.Request(u, headers={"User-Agent": "build_track_osm"})
    info = json.load(urllib.request.urlopen(req(f"https://api.polyhaven.com/files/{asset}")))
    url = info["Diffuse"][res]["jpg"]["url"]
    print(f"{name:11s} <- {asset}  {url}")
    with urllib.request.urlopen(req(url)) as r, open(dst, "wb") as f: f.write(r.read())
