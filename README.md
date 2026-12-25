# Ciociaria Tracks: Tracciolino

Pista per Assetto Corsa: la strada del Tracciolino, da Roccasecca a Casalvieri (14,7 km), con i layout
andata, ritorno e circuito. La pista pronta è nelle Release: copia la cartella `tracciolino` in
`assettocorsa/content/tracks/`.

## Rigenerarla

Serve [`uv`](https://docs.astral.sh/uv/). I dati sono già in `dati/`.

```bash
PYTHONHASHSEED=0 uv run --no-project --with numpy --with scipy --with pillow --with shapely \
  python build_track_osm.py Tracciolino.geojson OUT --dem dati/dem --dem-far dati/demfar --osm dati/osm.json \
  --buildings dati/edifici.geojson --sat dati/sat --dbgt-comuni Roccasecca
```

Le fonti dei dati e le loro licenze sono in [CREDITS.md](CREDITS.md).
