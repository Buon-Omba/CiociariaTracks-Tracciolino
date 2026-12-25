#!/usr/bin/env python3
"""Edifici reali dal Database Geotopografico della Regione Lazio (DBGT 2020, CC BY 4.0).

Legge le unità volumetriche (UN_VOL) dei comuni in dati/lazio/dbgt2020/<Comune>/ e le unisce agli
edifici Overture: dentro i confini di quei comuni (dati/lazio/comuni.geojson) restano solo quelli
della Regione, fuori restano quelli Overture. Scrive un GeoJSON da passare a build_track_osm.py --buildings.

Per ogni unità: altezza = quota del tetto (UN_VOL_QE) - quota del suolo più alta dell'edificio
(max di QE - AV sulle sue unità), così le unità dello stesso edificio hanno tetti coerenti fra loro.
Le unità sovrapposte dello stesso edificio diventano prismi disgiunti (la più alta vince), i poligoni
con buchi vengono tagliati in pezzi senza buchi (il generatore usa solo l'anello esterno).

uv run --no-project --with pyshp --with shapely --with pyproj python prepara_edifici_lazio.py \\
    dati/lazio/dbgt2020 dati/lazio/comuni.geojson dati/overture/buildings.geojson dati/edifici.geojson
"""
import glob, json, os, sys
from collections import defaultdict
import shapefile
from pyproj import Transformer
from shapely.geometry import shape, mapping, box, Polygon, LineString
from shapely.ops import unary_union, split
import numpy as np
import shapely
from shapely.prepared import prep

BBOX = tuple(map(float, os.environ.get("BBOX", "13.575,41.355,13.725,41.575").split(",")))   # come il download Overture (RIPRODUZIONE.md §4.2); W,S,E,N
MIN_AREA = 6.0                             # m², come il generatore
MIN_H, DEF_H = 2.5, 3.5                    # altezza minima; unità senza altezza (AV ~ 0)


def polys(g):
    if g.is_empty: return []
    if isinstance(g, Polygon): return [g]
    if hasattr(g, "geoms"): return [p for x in g.geoms for p in polys(x)]
    return []


def no_holes(p):
    """taglia un poligono con buchi in pezzi senza buchi (linea verticale per il centro di ogni buco)."""
    todo, out = [p], []
    while todo:
        q = todo.pop()
        if not q.interiors: out.append(q); continue
        cx = q.interiors[0].centroid.x
        x0, y0, x1, y1 = q.bounds
        parts = polys(split(q, LineString([(cx, y0 - 1), (cx, y1 + 1)])))
        if len(parts) < 2: out.append(Polygon(q.exterior)); continue
        todo += parts
    return out


def main(src, comuni_path, overture_path, out_path):
    t_wgs = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True)
    t_utm = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)
    def transform(t, g): return shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))
    to_wgs, to_utm = t_wgs, t_utm
    bbox_utm = transform(to_utm, box(*BBOX))
    comuni = unary_union([shape(f["geometry"]) for f in json.load(open(comuni_path))["features"]])
    comuni_p = prep(comuni)

    # --- unità volumetriche, raggruppate per edificio
    groups = defaultdict(list)
    nskip = 0
    for shp in sorted(glob.glob(os.path.join(src, "*", "UN_VOL.shp"))):
        r = shapefile.Reader(shp)
        for sr in r.iterShapeRecords():
            rec = sr.record.as_dict()
            if rec["UN_VOL_POR"] != "01": nskip += 1; continue          # solo porzioni fuori terra
            g = shape(sr.shape.__geo_interface__).buffer(0)
            if g.is_empty or not g.intersects(bbox_utm): continue
            groups[rec["CEDIUV"] or rec["CLASSID"]].append((g, float(rec["UN_VOL_AV"] or 0), float(rec["UN_VOL_QE"] or 0)))
    feats, nunits = [], 0
    for gid, units in groups.items():
        known = [(qe - av) for _, av, qe in units if av >= 1.5]
        gr = max(known) if known else None
        hs = [(max(MIN_H, qe - gr) if (gr is not None and av >= 1.5) else (av if av >= 1.5 else DEF_H)) for _, av, qe in units]
        order = sorted(range(len(units)), key=lambda i: -hs[i])
        taken = None
        for i in order:
            g = units[i][0]
            if taken is not None: g = g.difference(taken)
            taken = units[i][0] if taken is None else taken.union(units[i][0])
            for p in polys(g):
                for q in no_holes(p.buffer(0)):
                    q = q.simplify(0.05)
                    if q.is_empty or q.area < MIN_AREA: continue
                    feats.append({"type": "Feature", "geometry": mapping(transform(to_wgs, q)),
                                  "properties": {"class": "yes", "height": round(hs[i], 2), "group": gid, "source": "dbgt_lazio"}})
                    nunits += 1
    print(f"DBGT Lazio: {len(groups)} edifici, {nunits} prismi (scartate {nskip} unità non fuori terra)")

    # --- Overture fuori dai comuni coperti dalla Regione
    ov = json.load(open(overture_path))["features"]
    keep = [f for f in ov if not comuni_p.contains(shape(f["geometry"]).representative_point())]
    print(f"Overture: tenuti {len(keep)} di {len(ov)} (gli altri sono nei comuni coperti dal DBGT)")
    json.dump({"type": "FeatureCollection", "features": keep + feats}, open(out_path, "w"))
    print(f"scritto {out_path}: {len(keep) + len(feats)} poligoni")


if __name__ == "__main__":
    if len(sys.argv) != 5: sys.exit(__doc__)
    main(*sys.argv[1:])
