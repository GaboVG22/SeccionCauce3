"""
Aplicación Streamlit: Generador de secciones transversales desde KMZ/KML
Autor: ChatGPT para flujo de trabajo hidrológico/hidráulico DOH

Objetivo
--------
A partir de un KMZ/KML que contenga:
  1) Curvas de nivel como LineString / MultiGeometry
  2) Eje de cauce como LineString

La aplicación permite definir:
  - ancho de sección transversal;
  - número de secciones/perfiles;
  - distancia estándar entre secciones;
  - tramo de densificación entre km A y km B con N perfiles a menor separación;
  - exportación de perfiles, puntos de intersección y líneas de sección.

Uso local
---------
1. Instalar dependencias:
   pip install -r requirements.txt
2. Ejecutar:
   streamlit run app_secciones_kmz.py

Notas técnicas
--------------
- El cálculo geométrico se ejecuta en un CRS métrico definido por EPSG. Para Coquimbo, Chile, usar normalmente EPSG:32719, WGS84 / UTM zona 19S.
- El KMZ/KML suele venir en lon/lat WGS84. La aplicación transforma a CRS métrico para medir distancias y vuelve a WGS84 para exportar KML/GeoJSON.
- La cota de curvas de nivel se intenta leer desde ExtendedData, altitud Z o nombre/descripcion. Si alguna cota no se detecta, se puede editar en pantalla.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from pyproj import CRS, Transformer
from shapely.geometry import LineString, MultiLineString, Point, mapping
from shapely.ops import linemerge, transform


# --------------------------------------------------------------------------------------
# Configuración general
# --------------------------------------------------------------------------------------

st.set_page_config(
    page_title="Generador de secciones transversales KMZ/KML",
    page_icon="📐",
    layout="wide",
)

KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}
DEFAULT_WGS84 = "EPSG:4326"
APP_VERSION = "v7_excel_dibujo_cada_seccion"


@dataclass
class FeatureLine:
    fid: str
    name: str
    description: str
    extended: Dict[str, str]
    geometry_wgs84: LineString
    z_candidate: Optional[float]


@dataclass
class SectionDef:
    section_id: str
    km: float
    chainage_m: float
    x_axis: float
    y_axis: float
    line_metric: LineString
    origen: str = "base"
    motivo_relleno: str = ""


# --------------------------------------------------------------------------------------
# Utilidades de parsing KML/KMZ
# --------------------------------------------------------------------------------------


def _strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip().replace(",", ".")
    # evita capturar cadenas vacías o muy descriptivas
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _extract_elevation_candidate(name: str, description: str, extended: Dict[str, str], coords: List[Tuple[float, float, Optional[float]]]) -> Optional[float]:
    """Intenta detectar la cota de una curva de nivel.

    Prioridad:
    1. ExtendedData con claves tipo cota/elev/alt/z/height/contour.
    2. Altitud Z de coordenadas KML, si es constante o casi constante.
    3. Número en el nombre de la entidad.
    4. Número en la descripción.
    """
    preferred_keys = ("cota", "elev", "elevation", "alt", "altura", "z", "height", "contour", "nivel")
    for k, v in extended.items():
        lk = str(k).lower()
        if any(token in lk for token in preferred_keys):
            num = _as_float(v)
            if num is not None:
                return num

    z_values = [z for _, _, z in coords if z is not None and abs(z) > 1e-9]
    if z_values:
        if max(z_values) - min(z_values) < 0.25:
            return round(float(np.mean(z_values)), 3)

    # evita capturar km del eje como elevación por nombre; se usará principalmente para curvas
    num_name = _as_float(name)
    if num_name is not None:
        return num_name

    num_desc = _as_float(_strip_html(description))
    if num_desc is not None:
        return num_desc

    return None


def _parse_coordinates(coord_text: str) -> List[Tuple[float, float, Optional[float]]]:
    coords: List[Tuple[float, float, Optional[float]]] = []
    if not coord_text:
        return coords
    for part in coord_text.replace("\n", " ").replace("\t", " ").split():
        bits = part.split(",")
        if len(bits) < 2:
            continue
        try:
            lon = float(bits[0])
            lat = float(bits[1])
            z = float(bits[2]) if len(bits) >= 3 and bits[2] != "" else None
            coords.append((lon, lat, z))
        except ValueError:
            continue
    return coords


def _find_text(parent: ET.Element, tag: str) -> str:
    node = parent.find(f"kml:{tag}", KML_NS)
    return node.text.strip() if node is not None and node.text else ""


def _extract_extended_data(placemark: ET.Element) -> Dict[str, str]:
    data: Dict[str, str] = {}
    for node in placemark.findall(".//kml:ExtendedData/kml:Data", KML_NS):
        key = node.attrib.get("name", "")
        val_node = node.find("kml:value", KML_NS)
        val = val_node.text.strip() if val_node is not None and val_node.text else ""
        if key:
            data[key] = val
    for node in placemark.findall(".//kml:ExtendedData/kml:SchemaData/kml:SimpleData", KML_NS):
        key = node.attrib.get("name", "")
        val = node.text.strip() if node.text else ""
        if key:
            data[key] = val
    return data


def read_kml_or_kmz(uploaded_file: io.BytesIO, filename: str) -> str:
    raw = uploaded_file.read()
    if filename.lower().endswith(".kmz"):
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            kml_candidates = [n for n in zf.namelist() if n.lower().endswith(".kml")]
            if not kml_candidates:
                raise ValueError("El KMZ no contiene archivo .kml interno.")
            # normalmente doc.kml, si no existe toma el primero
            kml_name = "doc.kml" if "doc.kml" in kml_candidates else kml_candidates[0]
            return zf.read(kml_name).decode("utf-8", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def extract_lines_from_kml(kml_text: str) -> List[FeatureLine]:
    root = ET.fromstring(kml_text.encode("utf-8"))
    features: List[FeatureLine] = []
    idx = 1
    for placemark in root.findall(".//kml:Placemark", KML_NS):
        name = _find_text(placemark, "name") or f"Elemento {idx}"
        description = _find_text(placemark, "description")
        extended = _extract_extended_data(placemark)

        line_nodes = placemark.findall(".//kml:LineString", KML_NS)
        for line_node in line_nodes:
            coord_node = line_node.find("kml:coordinates", KML_NS)
            coords_raw = _parse_coordinates(coord_node.text if coord_node is not None and coord_node.text else "")
            if len(coords_raw) < 2:
                continue
            coords_2d = [(lon, lat) for lon, lat, _ in coords_raw]
            geom = LineString(coords_2d)
            zcand = _extract_elevation_candidate(name, description, extended, coords_raw)
            features.append(
                FeatureLine(
                    fid=f"F{idx:04d}",
                    name=name,
                    description=description,
                    extended=extended,
                    geometry_wgs84=geom,
                    z_candidate=zcand,
                )
            )
            idx += 1
    return features


# --------------------------------------------------------------------------------------
# Geometría y perfiles
# --------------------------------------------------------------------------------------


def make_transformers(metric_epsg: str) -> Tuple[Transformer, Transformer]:
    crs_src = CRS.from_user_input(DEFAULT_WGS84)
    crs_dst = CRS.from_user_input(metric_epsg)
    fwd = Transformer.from_crs(crs_src, crs_dst, always_xy=True)
    inv = Transformer.from_crs(crs_dst, crs_src, always_xy=True)
    return fwd, inv


def project_geom(geom: Any, transformer: Transformer) -> Any:
    return transform(lambda x, y, z=None: transformer.transform(x, y), geom)


def get_lines_dataframe(features: List[FeatureLine], fwd: Transformer) -> pd.DataFrame:
    rows = []
    for f in features:
        g_m = project_geom(f.geometry_wgs84, fwd)
        rows.append(
            {
                "fid": f.fid,
                "nombre": f.name,
                "largo_m": round(g_m.length, 2),
                "cota_detectada_m": f.z_candidate,
                "descripcion": _strip_html(f.description)[:120],
            }
        )
    return pd.DataFrame(rows)


def _line_tangent(line: LineString, d: float) -> Tuple[float, float]:
    length = line.length
    eps = max(min(length * 0.001, 5.0), 0.25)
    d1 = max(0.0, d - eps)
    d2 = min(length, d + eps)
    if abs(d2 - d1) < 1e-9:
        d1 = max(0.0, d - 1.0)
        d2 = min(length, d + 1.0)
    p1 = line.interpolate(d1)
    p2 = line.interpolate(d2)
    vx = p2.x - p1.x
    vy = p2.y - p1.y
    norm = math.hypot(vx, vy)
    if norm < 1e-9:
        return (1.0, 0.0)
    return (vx / norm, vy / norm)


def build_section_line(axis_line: LineString, chainage_m: float, width_m: float) -> Tuple[Point, LineString]:
    p = axis_line.interpolate(chainage_m)
    tx, ty = _line_tangent(axis_line, chainage_m)
    # normal izquierda-derecha del eje
    nx, ny = -ty, tx
    half = width_m / 2.0
    p_start = (p.x - nx * half, p.y - ny * half)
    p_end = (p.x + nx * half, p.y + ny * half)
    return p, LineString([p_start, p_end])


def _unique_chainages(chainages: Iterable[float], tolerance_m: float = 0.05) -> List[float]:
    values = sorted(float(c) for c in chainages if np.isfinite(c))
    unique: List[float] = []
    for c in values:
        if not unique or abs(c - unique[-1]) > tolerance_m:
            unique.append(c)
    return unique


def generate_chainages(
    axis_length_m: float,
    km_start: float,
    km_end: float,
    standard_spacing_m: float,
    dense_km_start: Optional[float],
    dense_km_end: Optional[float],
    dense_count: int,
    include_ends: bool = True,
) -> List[float]:
    start_m = max(0.0, km_start * 1000.0)
    end_m = min(axis_length_m, km_end * 1000.0)
    if end_m < start_m:
        start_m, end_m = end_m, start_m

    chainages: List[float] = []
    if include_ends:
        chainages.extend([start_m, end_m])

    if standard_spacing_m > 0:
        current = start_m
        while current <= end_m + 1e-6:
            chainages.append(current)
            current += standard_spacing_m

    if dense_km_start is not None and dense_km_end is not None and dense_count > 0:
        ds = max(start_m, dense_km_start * 1000.0)
        de = min(end_m, dense_km_end * 1000.0)
        if de < ds:
            ds, de = de, ds
        if dense_count == 1:
            chainages.append((ds + de) / 2.0)
        else:
            chainages.extend(np.linspace(ds, de, dense_count).tolist())

    return _unique_chainages(c for c in chainages if start_m - 1e-6 <= c <= end_m + 1e-6)


def build_sections(
    axis_line: LineString,
    chainages: List[float],
    width_m: float,
    origen_por_chainage: Optional[Dict[float, Tuple[str, str]]] = None,
    chainage_tolerance_m: float = 0.10,
) -> List[SectionDef]:
    sections: List[SectionDef] = []
    origen_por_chainage = origen_por_chainage or {}

    def _origin_for(ch: float) -> Tuple[str, str]:
        for key, value in origen_por_chainage.items():
            if abs(float(key) - float(ch)) <= chainage_tolerance_m:
                return value
        return ("base", "")

    for i, ch in enumerate(chainages, start=1):
        p, sec_line = build_section_line(axis_line, ch, width_m)
        origen, motivo = _origin_for(ch)
        sections.append(
            SectionDef(
                section_id=f"S-{i:03d}",
                km=round(ch / 1000.0, 4),
                chainage_m=ch,
                x_axis=p.x,
                y_axis=p.y,
                line_metric=sec_line,
                origen=origen,
                motivo_relleno=motivo,
            )
        )
    return sections


def _intersection_points(geom: Any) -> List[Point]:
    if geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Point":
        return [geom]
    if gt == "MultiPoint":
        return list(geom.geoms)
    if gt == "LineString":
        # Si una curva coincide con parte de la sección, se toma punto medio del tramo de superposición
        return [geom.interpolate(geom.length / 2.0)] if geom.length > 0 else []
    if gt == "MultiLineString":
        return [part.interpolate(part.length / 2.0) for part in geom.geoms if part.length > 0]
    if gt == "GeometryCollection":
        pts: List[Point] = []
        for part in geom.geoms:
            pts.extend(_intersection_points(part))
        return pts
    return []



def sections_to_dataframe(sections: List[SectionDef], inv_transformer: Transformer) -> pd.DataFrame:
    """Tabla explícita de secciones generadas, con extremos y eje en UTM y WGS84."""
    rows: List[Dict[str, Any]] = []
    for sec in sections:
        coords = list(sec.line_metric.coords)
        (x_ini, y_ini), (x_fin, y_fin) = coords[0], coords[-1]
        lon_axis, lat_axis = inv_transformer.transform(sec.x_axis, sec.y_axis)
        lon_ini, lat_ini = inv_transformer.transform(x_ini, y_ini)
        lon_fin, lat_fin = inv_transformer.transform(x_fin, y_fin)
        rows.append(
            {
                "section_id": sec.section_id,
                "km_eje": round(sec.km, 5),
                "chainage_m": round(sec.chainage_m, 3),
                "origen": sec.origen,
                "motivo_relleno": sec.motivo_relleno,
                "ancho_m": round(sec.line_metric.length, 3),
                "eje_x_utm": round(sec.x_axis, 3),
                "eje_y_utm": round(sec.y_axis, 3),
                "inicio_x_utm": round(float(x_ini), 3),
                "inicio_y_utm": round(float(y_ini), 3),
                "fin_x_utm": round(float(x_fin), 3),
                "fin_y_utm": round(float(y_fin), 3),
                "eje_lon": round(lon_axis, 8),
                "eje_lat": round(lat_axis, 8),
                "inicio_lon": round(lon_ini, 8),
                "inicio_lat": round(lat_ini, 8),
                "fin_lon": round(lon_fin, 8),
                "fin_lat": round(lat_fin, 8),
            }
        )
    return pd.DataFrame(rows)

def sample_profiles(
    sections: List[SectionDef],
    contours_metric: List[Tuple[str, float, LineString]],
    inv_transformer: Transformer,
    min_duplicate_distance_m: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    point_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for sec in sections:
        # estación 0 en extremo izquierdo, estación ancho en extremo derecho
        sec_length = sec.line_metric.length
        local_points: List[Tuple[float, float, Point, str]] = []
        for contour_id, elev, contour_geom in contours_metric:
            inter = sec.line_metric.intersection(contour_geom)
            for pt in _intersection_points(inter):
                sta = sec.line_metric.project(pt)
                if -1e-6 <= sta <= sec_length + 1e-6:
                    local_points.append((sta, elev, pt, contour_id))

        # elimina duplicados por estación/cota aproximada
        local_points.sort(key=lambda x: (x[0], x[1]))
        clean: List[Tuple[float, float, Point, str]] = []
        for sta, elev, pt, cid in local_points:
            if clean and abs(sta - clean[-1][0]) <= min_duplicate_distance_m and abs(elev - clean[-1][1]) <= 0.01:
                continue
            clean.append((sta, elev, pt, cid))

        elev_axis = np.nan
        if len(clean) >= 2:
            xs = np.array([p[0] for p in clean], dtype=float)
            zs = np.array([p[1] for p in clean], dtype=float)
            # cota estimada en eje por interpolación lineal entre puntos de curva si queda dentro del rango muestreado
            axis_sta = sec_length / 2.0
            if xs.min() <= axis_sta <= xs.max():
                elev_axis = float(np.interp(axis_sta, xs, zs))

        for sta, elev, pt, cid in clean:
            lon, lat = inv_transformer.transform(pt.x, pt.y)
            point_rows.append(
                {
                    "section_id": sec.section_id,
                    "km_eje": sec.km,
                    "chainage_m": round(sec.chainage_m, 3),
                    "offset_m": round(sta - sec_length / 2.0, 3),
                    "station_from_left_m": round(sta, 3),
                    "elevacion_m": round(elev, 3),
                    "x_utm": round(pt.x, 3),
                    "y_utm": round(pt.y, 3),
                    "lon": round(lon, 8),
                    "lat": round(lat, 8),
                    "contour_id": cid,
                }
            )

        summary_rows.append(
            {
                "section_id": sec.section_id,
                "km_eje": sec.km,
                "chainage_m": round(sec.chainage_m, 3),
                "ancho_m": round(sec_length, 3),
                "n_puntos_perfil": len(clean),
                "cota_eje_estimada_m": None if np.isnan(elev_axis) else round(elev_axis, 3),
                "cota_min_m": None if not clean else round(min(p[1] for p in clean), 3),
                "cota_max_m": None if not clean else round(max(p[1] for p in clean), 3),
            }
        )

    return pd.DataFrame(point_rows), pd.DataFrame(summary_rows)


def sample_longitudinal_axis_profile(
    axis_line: LineString,
    contours_metric: List[Tuple[str, float, LineString]],
    inv_transformer: Transformer,
    min_duplicate_distance_m: float = 0.05,
) -> pd.DataFrame:
    """Obtiene un perfil longitudinal preliminar por intersección eje-curvas de nivel.

    Cada punto representa el cruce del eje del cauce con una curva de nivel. El resultado
    no sustituye un MDE/levantamiento topográfico; es una lectura geométrica de las curvas.
    """
    rows: List[Dict[str, Any]] = []
    for contour_id, elev, contour_geom in contours_metric:
        inter = axis_line.intersection(contour_geom)
        for pt in _intersection_points(inter):
            ch = axis_line.project(pt)
            if -1e-6 <= ch <= axis_line.length + 1e-6:
                lon, lat = inv_transformer.transform(pt.x, pt.y)
                rows.append(
                    {
                        "fuente": "interseccion_eje_curva",
                        "km_eje": round(ch / 1000.0, 5),
                        "chainage_m": round(ch, 3),
                        "elevacion_m": round(float(elev), 3),
                        "x_utm": round(pt.x, 3),
                        "y_utm": round(pt.y, 3),
                        "lon": round(lon, 8),
                        "lat": round(lat, 8),
                        "contour_id": contour_id,
                    }
                )

    if not rows:
        return pd.DataFrame(columns=["fuente", "km_eje", "chainage_m", "elevacion_m", "x_utm", "y_utm", "lon", "lat", "contour_id"])

    df = pd.DataFrame(rows).sort_values(["chainage_m", "elevacion_m"]).reset_index(drop=True)
    clean_rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        if clean_rows and abs(float(r["chainage_m"]) - float(clean_rows[-1]["chainage_m"])) <= min_duplicate_distance_m and abs(float(r["elevacion_m"]) - float(clean_rows[-1]["elevacion_m"])) <= 0.01:
            continue
        clean_rows.append(r.to_dict())
    return pd.DataFrame(clean_rows)


def estimated_longitudinal_from_sections(profile_summary: pd.DataFrame) -> pd.DataFrame:
    """Perfil longitudinal estimado a partir de la cota interpolada en el eje de cada sección."""
    if profile_summary.empty or "cota_eje_estimada_m" not in profile_summary.columns:
        return pd.DataFrame(columns=["fuente", "section_id", "km_eje", "chainage_m", "elevacion_m"])
    df = profile_summary.dropna(subset=["cota_eje_estimada_m"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["fuente", "section_id", "km_eje", "chainage_m", "elevacion_m"])
    out = df[["section_id", "km_eje", "chainage_m", "cota_eje_estimada_m"]].rename(columns={"cota_eje_estimada_m": "elevacion_m"})
    out.insert(0, "fuente", "interpolacion_en_seccion")
    return out.sort_values("chainage_m").reset_index(drop=True)



def evaluate_section_quality(
    sections: List[SectionDef],
    profile_points: pd.DataFrame,
    profile_summary: pd.DataFrame,
    min_points: int = 3,
    max_gap_m: Optional[float] = None,
    require_axis_elevation: bool = True,
) -> pd.DataFrame:
    """Evalúa si una sección transversal está suficientemente definida por las curvas.

    Criterios usados:
    - pocos puntos de intersección sección-curva;
    - cota del eje no interpolable;
    - tramo máximo sin información mayor al umbral definido.

    Una sección débil no se elimina: se marca para revisión y puede gatillar secciones
    intermedias de relleno aguas arriba/abajo.
    """
    summary_by_id: Dict[str, Dict[str, Any]] = {}
    if not profile_summary.empty:
        for _, r in profile_summary.iterrows():
            summary_by_id[str(r["section_id"])] = r.to_dict()

    rows: List[Dict[str, Any]] = []
    for sec in sections:
        sec_points = pd.DataFrame()
        if not profile_points.empty and "section_id" in profile_points.columns:
            sec_points = profile_points[profile_points["section_id"] == sec.section_id].copy()

        n_points = int(len(sec_points))
        width = float(sec.line_metric.length)
        max_gap = width
        if not sec_points.empty and "station_from_left_m" in sec_points.columns:
            stations = sorted(float(v) for v in sec_points["station_from_left_m"].dropna().tolist())
            stations = [0.0] + stations + [width]
            max_gap = max((b - a) for a, b in zip(stations[:-1], stations[1:])) if len(stations) >= 2 else width

        summary = summary_by_id.get(sec.section_id, {})
        axis_elev = summary.get("cota_eje_estimada_m", None)
        axis_is_nan = axis_elev is None or (isinstance(axis_elev, float) and np.isnan(axis_elev)) or pd.isna(axis_elev)

        reasons: List[str] = []
        if n_points < min_points:
            reasons.append(f"pocos puntos ({n_points}<{min_points})")
        if require_axis_elevation and axis_is_nan:
            reasons.append("sin cota interpolada en eje")
        if max_gap_m is not None and max_gap > max_gap_m:
            reasons.append(f"tramo sin dato {max_gap:.1f} m>{max_gap_m:.1f} m")

        rows.append(
            {
                "section_id": sec.section_id,
                "km_eje": sec.km,
                "chainage_m": round(sec.chainage_m, 3),
                "origen": sec.origen,
                "n_puntos_perfil": n_points,
                "max_tramo_sin_dato_m": round(max_gap, 3),
                "cota_eje_estimada_m": None if axis_is_nan else axis_elev,
                "calidad": "DEBIL" if reasons else "OK",
                "motivo": "; ".join(reasons) if reasons else "",
            }
        )
    return pd.DataFrame(rows)


def build_infill_chainages_from_weak_sections(
    base_chainages: List[float],
    quality_df: pd.DataFrame,
    axis_length_m: float,
    n_between: int = 1,
    min_spacing_m: float = 5.0,
) -> Tuple[List[float], Dict[float, Tuple[str, str]]]:
    """Agrega secciones intermedias alrededor de secciones débiles.

    Para cada sección débil, se densifican los tramos entre la sección débil y sus
    vecinas inmediata aguas arriba y aguas abajo. Si n_between=1, agrega el punto medio.
    Si n_between=2, agrega tercios, etc.
    """
    base = _unique_chainages(base_chainages, tolerance_m=0.05)
    origin_map: Dict[float, Tuple[str, str]] = {float(ch): ("base", "") for ch in base}
    if quality_df.empty or n_between <= 0:
        return base, origin_map

    weak = quality_df[quality_df["calidad"] == "DEBIL"].copy()
    if weak.empty:
        return base, origin_map

    additions: List[float] = []
    base_sorted = sorted(base)
    for _, r in weak.iterrows():
        ch = float(r["chainage_m"])
        motivo = str(r.get("motivo", "sección débil"))
        idx = min(range(len(base_sorted)), key=lambda i: abs(base_sorted[i] - ch)) if base_sorted else 0
        neighbor_pairs: List[Tuple[float, float]] = []
        if idx > 0:
            neighbor_pairs.append((base_sorted[idx - 1], base_sorted[idx]))
        if idx < len(base_sorted) - 1:
            neighbor_pairs.append((base_sorted[idx], base_sorted[idx + 1]))
        # Si es el único perfil, agrega puntos a ambos lados dentro del eje.
        if not neighbor_pairs:
            local = max(min_spacing_m, 10.0)
            neighbor_pairs = [(max(0.0, ch - local), ch), (ch, min(axis_length_m, ch + local))]

        for a, b in neighbor_pairs:
            if b < a:
                a, b = b, a
            span = b - a
            if span <= 2.0 * min_spacing_m:
                continue
            for j in range(1, n_between + 1):
                new_ch = a + span * j / (n_between + 1)
                if new_ch <= 0 or new_ch >= axis_length_m:
                    new_ch = min(max(new_ch, 0.0), axis_length_m)
                if min(abs(new_ch - existing) for existing in base + additions) >= min_spacing_m:
                    additions.append(new_ch)
                    origin_map[float(new_ch)] = ("relleno_debil", f"Relleno por {r['section_id']}: {motivo}")

    all_chainages = _unique_chainages(base + additions, tolerance_m=0.05)
    # Reconstruye mapa sobre las progresivas únicas resultantes.
    final_map: Dict[float, Tuple[str, str]] = {}
    for ch in all_chainages:
        found = None
        for key, value in origin_map.items():
            if abs(float(key) - float(ch)) <= 0.10:
                found = value
                break
        final_map[float(ch)] = found or ("base", "")
    return all_chainages, final_map

def _sample_line_for_plot(line: LineString, max_points: int = 250) -> List[Tuple[float, float]]:
    if line.is_empty or line.length <= 0:
        return []
    coords = list(line.coords)
    if len(coords) <= max_points:
        return [(float(x), float(y)) for x, y in coords]
    distances = np.linspace(0.0, line.length, max_points)
    return [(float(line.interpolate(d).x), float(line.interpolate(d).y)) for d in distances]


def make_plan_view_df(
    axis_line: LineString,
    sections: List[SectionDef],
    contours_metric: List[Tuple[str, float, LineString]],
    include_contours: bool = True,
    max_contours: int = 200,
) -> pd.DataFrame:
    """Construye una tabla liviana para graficar planta en coordenadas UTM."""
    rows: List[Dict[str, Any]] = []

    for order, (x, y) in enumerate(_sample_line_for_plot(axis_line, max_points=600)):
        rows.append({"grupo": "Eje del cauce", "tipo": "Eje", "orden": order, "x_utm": x, "y_utm": y})

    for sec in sections:
        for order, (x, y) in enumerate(list(sec.line_metric.coords)):
            rows.append({"grupo": sec.section_id, "tipo": "Sección", "orden": order, "x_utm": float(x), "y_utm": float(y)})

    if include_contours:
        for contour_id, elev, geom in contours_metric[:max_contours]:
            for order, (x, y) in enumerate(_sample_line_for_plot(geom, max_points=80)):
                rows.append({"grupo": f"Curva {contour_id} z={elev:g}", "tipo": "Curva de nivel", "orden": order, "x_utm": x, "y_utm": y})

    return pd.DataFrame(rows)


def longitudinal_to_geojson(long_df: pd.DataFrame) -> str:
    features = []
    if long_df.empty or not {"lon", "lat"}.issubset(long_df.columns):
        return json.dumps({"type": "FeatureCollection", "features": []}, ensure_ascii=False, indent=2)
    for _, r in long_df.iterrows():
        props = {k: (None if pd.isna(v) else v) for k, v in r.to_dict().items() if k not in ("lon", "lat")}
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Point", "coordinates": [float(r["lon"]), float(r["lat"]), float(r["elevacion_m"])]},
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)


def hec_ras_like_dataframe(profile_points: pd.DataFrame) -> pd.DataFrame:
    """Tabla preliminar station-elevation, útil para preparar geometría en HEC-RAS u otro modelo.

    La estación se entrega de izquierda a derecha desde el extremo izquierdo de la sección.
    """
    if profile_points.empty:
        return pd.DataFrame(columns=["river_station_m", "section_id", "km_eje", "station_m", "offset_m", "elevation_m"])
    df = profile_points.copy()
    out = pd.DataFrame(
        {
            "river_station_m": df["chainage_m"],
            "section_id": df["section_id"],
            "km_eje": df["km_eje"],
            "station_m": df["station_from_left_m"],
            "offset_m": df["offset_m"],
            "elevation_m": df["elevacion_m"],
        }
    )
    return out.sort_values(["river_station_m", "station_m"]).reset_index(drop=True)


def _dxf_header() -> List[str]:
    return ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]


def _dxf_footer() -> List[str]:
    return ["0", "ENDSEC", "0", "EOF"]


def _dxf_line(layer: str, x1: float, y1: float, x2: float, y2: float, z1: float = 0.0, z2: float = 0.0) -> List[str]:
    return [
        "0", "LINE", "8", layer,
        "10", f"{x1:.3f}", "20", f"{y1:.3f}", "30", f"{z1:.3f}",
        "11", f"{x2:.3f}", "21", f"{y2:.3f}", "31", f"{z2:.3f}",
    ]


def _dxf_text(layer: str, x: float, y: float, text: str, height: float = 2.5) -> List[str]:
    safe = str(text).replace("\n", " ")[:200]
    return ["0", "TEXT", "8", layer, "10", f"{x:.3f}", "20", f"{y:.3f}", "30", "0.000", "40", f"{height:.3f}", "1", safe]


def make_plan_dxf(axis_line: LineString, sections: List[SectionDef], contours_metric: List[Tuple[str, float, LineString]]) -> str:
    """DXF simple en planta UTM: eje, secciones y curvas de nivel."""
    out = _dxf_header()
    coords = list(axis_line.coords)
    for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
        out.extend(_dxf_line("EJE_CAUCE", x1, y1, x2, y2))

    for sec in sections:
        (x1, y1), (x2, y2) = list(sec.line_metric.coords)
        out.extend(_dxf_line("SECCIONES", x1, y1, x2, y2))
        out.extend(_dxf_text("TEXTOS_SECCIONES", sec.x_axis, sec.y_axis, f"{sec.section_id} km {sec.km:.3f}", height=3.0))

    for contour_id, elev, geom in contours_metric:
        ccoords = list(geom.coords)
        for (x1, y1), (x2, y2) in zip(ccoords[:-1], ccoords[1:]):
            out.extend(_dxf_line("CURVAS_NIVEL", x1, y1, x2, y2, z1=elev, z2=elev))
    out.extend(_dxf_footer())
    return "\n".join(out)


def make_profiles_dxf(profile_points: pd.DataFrame, width_m: float) -> str:
    """DXF 2D cartesiano de perfiles transversales: X=offset, Y=cota.

    Para evitar superposición en CAD, cada sección se desplaza horizontalmente.
    """
    out = _dxf_header()
    if profile_points.empty:
        out.extend(_dxf_footer())
        return "\n".join(out)

    gap = max(width_m * 1.35, width_m + 20.0)
    for i, section_id in enumerate(sorted(profile_points["section_id"].unique())):
        dfp = profile_points[profile_points["section_id"] == section_id].sort_values("offset_m")
        if dfp.empty:
            continue
        base_x = i * gap
        pts = [(base_x + float(r["offset_m"]), float(r["elevacion_m"])) for _, r in dfp.iterrows()]
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            out.extend(_dxf_line("PERFILES_TRANSVERSALES_2D", x1, y1, x2, y2))
        ymin = float(dfp["elevacion_m"].min())
        km = float(dfp["km_eje"].iloc[0])
        out.extend(_dxf_text("TEXTOS_PERFILES", base_x - width_m / 2.0, ymin - 4.0, f"{section_id} km {km:.3f}", height=2.5))
        out.extend(_dxf_line("EJE_LOCAL", base_x, ymin - 2.0, base_x, ymin + 2.0))
    out.extend(_dxf_footer())
    return "\n".join(out)


def make_longitudinal_dxf(long_df: pd.DataFrame) -> str:
    """DXF 2D del perfil longitudinal: X=km o progresiva m, Y=cota."""
    out = _dxf_header()
    if long_df.empty:
        out.extend(_dxf_footer())
        return "\n".join(out)
    df = long_df.sort_values("chainage_m")
    pts = [(float(r["chainage_m"]), float(r["elevacion_m"])) for _, r in df.iterrows()]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        out.extend(_dxf_line("PERFIL_LONGITUDINAL_2D", x1, y1, x2, y2))
    if pts:
        out.extend(_dxf_text("TEXTOS_PERFIL_LONG", pts[0][0], pts[0][1] - 4.0, "Perfil longitudinal: X=progresiva m, Y=cota m", height=2.5))
    out.extend(_dxf_footer())
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Exportadores
# --------------------------------------------------------------------------------------


def sections_to_geojson(sections: List[SectionDef], inv: Transformer) -> str:
    features = []
    for sec in sections:
        geom_wgs = project_geom(sec.line_metric, inv)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "section_id": sec.section_id,
                    "km_eje": sec.km,
                    "chainage_m": sec.chainage_m,
                    "ancho_m": sec.line_metric.length,
                },
                "geometry": mapping(geom_wgs),
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)


def points_to_geojson(profile_points: pd.DataFrame) -> str:
    features = []
    if profile_points.empty:
        return json.dumps({"type": "FeatureCollection", "features": []}, ensure_ascii=False, indent=2)
    for _, r in profile_points.iterrows():
        props = {k: (None if pd.isna(v) else v) for k, v in r.to_dict().items() if k not in ("lon", "lat")}
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Point", "coordinates": [float(r["lon"]), float(r["lat"])]},
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)


def make_kmz(sections: List[SectionDef], profile_points: pd.DataFrame, inv: Transformer) -> bytes:
    def esc(x: Any) -> str:
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        "<name>Secciones transversales generadas</name>",
        "<Style id=\"secLine\"><LineStyle><color>ff0000ff</color><width>3</width></LineStyle></Style>",
        "<Style id=\"profPoint\"><IconStyle><scale>0.7</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle></Style>",
    ]
    lines.append("<Folder><name>Secciones</name>")
    for sec in sections:
        geom_wgs = project_geom(sec.line_metric, inv)
        coords = " ".join([f"{x:.8f},{y:.8f},0" for x, y in list(geom_wgs.coords)])
        lines.extend(
            [
                "<Placemark>",
                f"<name>{esc(sec.section_id)} km {sec.km:.3f}</name>",
                "<styleUrl>#secLine</styleUrl>",
                "<ExtendedData>",
                f"<Data name=\"km_eje\"><value>{sec.km}</value></Data>",
                f"<Data name=\"chainage_m\"><value>{sec.chainage_m:.3f}</value></Data>",
                "</ExtendedData>",
                "<LineString><tessellate>1</tessellate>",
                f"<coordinates>{coords}</coordinates>",
                "</LineString>",
                "</Placemark>",
            ]
        )
    lines.append("</Folder>")

    lines.append("<Folder><name>Puntos perfiles</name>")
    if not profile_points.empty:
        for _, r in profile_points.iterrows():
            lines.extend(
                [
                    "<Placemark>",
                    f"<name>{esc(r['section_id'])} z={r['elevacion_m']}</name>",
                    "<styleUrl>#profPoint</styleUrl>",
                    "<ExtendedData>",
                    f"<Data name=\"section_id\"><value>{esc(r['section_id'])}</value></Data>",
                    f"<Data name=\"km_eje\"><value>{r['km_eje']}</value></Data>",
                    f"<Data name=\"offset_m\"><value>{r['offset_m']}</value></Data>",
                    f"<Data name=\"elevacion_m\"><value>{r['elevacion_m']}</value></Data>",
                    "</ExtendedData>",
                    f"<Point><coordinates>{float(r['lon']):.8f},{float(r['lat']):.8f},{float(r['elevacion_m']):.3f}</coordinates></Point>",
                    "</Placemark>",
                ]
            )
    lines.append("</Folder>")
    lines.append("</Document></kml>")

    kml_text = "\n".join(lines)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.kml", kml_text)
    return mem.getvalue()




def make_excel_download(
    sections: List[SectionDef],
    profile_points: pd.DataFrame,
    profile_summary: pd.DataFrame,
    longitudinal_axis: pd.DataFrame,
    longitudinal_estimated: pd.DataFrame,
    inv: Transformer,
    metric_epsg: str = "EPSG:32719",
    section_quality: Optional[pd.DataFrame] = None,
) -> bytes:
    """Crea un Excel consolidado con secciones, dibujos transversales y perfil longitudinal.

    Versión v7:
    - mantiene hojas resumen/tablas generales;
    - agrega una hoja índice de dibujos;
    - crea una hoja por cada sección transversal con tabla offset-cota y gráfico XY;
    - dibuja el eje del cauce en X=0 cuando existe rango de cotas suficiente.
    """
    mem = io.BytesIO()
    sections_df = sections_to_dataframe(sections, inv)
    hec_df = hec_ras_like_dataframe(profile_points)
    section_quality = section_quality if section_quality is not None else pd.DataFrame()

    metodologia = pd.DataFrame(
        [
            ["Objeto", "Generar secciones transversales desde KMZ/KML con eje de cauce y curvas de nivel."],
            ["Plano transversal", "X = offset desde el eje del cauce en metros; Y = cota del terreno en metros."],
            ["Dibujo de secciones", "El Excel incluye una hoja por cada sección con tabla offset-cota y gráfico cartesiano editable."],
            ["Perfil longitudinal", "X = km/progresiva del eje; Y = cota estimada o cota de cruce con curva de nivel."],
            ["CRS cálculo", metric_epsg],
            ["Advertencia", "La geometría desde curvas de nivel es preliminar; para diseño se recomienda topografía/MDE/LiDAR y validación de terreno."],
            ["Uso hidráulico", "Base geométrica para pendiente, secciones, modelación hidráulica, socavación y transporte de sedimentos."],
            ["Relleno de secciones débiles", "Opcional: identifica secciones con pocos puntos, sin cota de eje o con grandes tramos sin dato; agrega secciones intermedias alrededor de ellas."],
        ],
        columns=["Campo", "Descripción"],
    )

    def _format_km(km_value: float) -> str:
        try:
            meters = int(round(float(km_value) * 1000.0))
            return f"{meters // 1000}+{meters % 1000:03d}"
        except Exception:
            return "s/km"

    def _quality_for_section(section_id: str) -> Dict[str, Any]:
        if section_quality is None or section_quality.empty or "section_id" not in section_quality.columns:
            return {}
        q = section_quality[section_quality["section_id"].astype(str) == str(section_id)]
        if q.empty:
            return {}
        return q.iloc[0].to_dict()

    def _summary_for_section(section_id: str) -> Dict[str, Any]:
        if profile_summary is None or profile_summary.empty or "section_id" not in profile_summary.columns:
            return {}
        s = profile_summary[profile_summary["section_id"].astype(str) == str(section_id)]
        if s.empty:
            return {}
        return s.iloc[0].to_dict()

    with pd.ExcelWriter(mem, engine="xlsxwriter") as writer:
        metodologia.to_excel(writer, sheet_name="00_Metodologia", index=False)
        sections_df.to_excel(writer, sheet_name="01_Secciones", index=False)
        profile_summary.to_excel(writer, sheet_name="02_Resumen_XS", index=False)
        profile_points.to_excel(writer, sheet_name="03_Perfiles_XS", index=False)
        longitudinal_estimated.to_excel(writer, sheet_name="04_Long_Secciones", index=False)
        longitudinal_axis.to_excel(writer, sheet_name="05_Long_Eje_Curvas", index=False)
        hec_df.to_excel(writer, sheet_name="06_HEC_RAS", index=False)
        section_quality.to_excel(writer, sheet_name="07_Calidad_Relleno", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1})
        header_light_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#5B9BD5", "border": 1})
        title_fmt = workbook.add_format({"bold": True, "font_size": 14, "font_color": "#1F4E78"})
        section_title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1F4E78"})
        note_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        warning_fmt = workbook.add_format({"text_wrap": True, "valign": "top", "font_color": "#9C0006", "bg_color": "#FFC7CE"})
        ok_fmt = workbook.add_format({"font_color": "#006100", "bg_color": "#C6EFCE"})
        weak_fmt = workbook.add_format({"font_color": "#9C0006", "bg_color": "#FFC7CE"})
        num_fmt = workbook.add_format({"num_format": "0.000"})
        km_fmt = workbook.add_format({"num_format": "0.0000"})
        int_fmt = workbook.add_format({"num_format": "0"})
        small_note_fmt = workbook.add_format({"font_size": 9, "font_color": "#666666", "text_wrap": True})

        sheet_dfs = {
            "00_Metodologia": metodologia,
            "01_Secciones": sections_df,
            "02_Resumen_XS": profile_summary,
            "03_Perfiles_XS": profile_points,
            "04_Long_Secciones": longitudinal_estimated,
            "05_Long_Eje_Curvas": longitudinal_axis,
            "06_HEC_RAS": hec_df,
            "07_Calidad_Relleno": section_quality,
        }

        for sheet_name, df in sheet_dfs.items():
            ws = writer.sheets[sheet_name]
            ws.freeze_panes(1, 0)
            if not df.empty:
                ws.autofilter(0, 0, max(len(df), 1), max(len(df.columns) - 1, 0))
            for col_idx, col_name in enumerate(df.columns):
                ws.write(0, col_idx, col_name, header_fmt)

                # Ancho de columna robusto para Streamlit Cloud:
                # usa iloc para tolerar nombres de columna duplicados y convierte
                # siempre a texto antes de aplicar len().
                if not df.empty:
                    col_series = df.iloc[:, col_idx]
                    sample_values = [
                        "" if pd.isna(v) else str(v)
                        for v in col_series.head(50).tolist()
                    ]
                else:
                    col_series = pd.Series(dtype=object)
                    sample_values = []

                safe_lengths = [len(str(col_name)), 10]
                safe_lengths.extend(len("" if v is None else str(v)) for v in sample_values)
                width = max(safe_lengths) + 2
                width = min(max(width, 12), 34)
                ws.set_column(
                    col_idx,
                    col_idx,
                    width,
                    num_fmt if pd.api.types.is_numeric_dtype(col_series) else None,
                )
            if sheet_name == "00_Metodologia":
                ws.set_column(0, 0, 22)
                ws.set_column(1, 1, 90, note_fmt)
                ws.set_default_row(34)
            for col_idx, col_name in enumerate(df.columns):
                if "km" in str(col_name).lower():
                    ws.set_column(col_idx, col_idx, 14, km_fmt)

        # Gráfico de perfil longitudinal preferente: estimado desde secciones; si no existe, cruce eje-curvas.
        long_df = longitudinal_estimated if not longitudinal_estimated.empty else longitudinal_axis
        long_sheet = "04_Long_Secciones" if not longitudinal_estimated.empty else "05_Long_Eje_Curvas"
        if not long_df.empty and {"km_eje", "elevacion_m"}.issubset(long_df.columns):
            ws = writer.sheets[long_sheet]
            col_km = long_df.columns.get_loc("km_eje")
            col_elev = long_df.columns.get_loc("elevacion_m")
            n = len(long_df)
            chart = workbook.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
            chart.add_series(
                {
                    "name": "Perfil longitudinal",
                    "categories": [long_sheet, 1, col_km, n, col_km],
                    "values": [long_sheet, 1, col_elev, n, col_elev],
                    "marker": {"type": "circle", "size": 5},
                    "line": {"color": "#1F4E78", "width": 1.5},
                }
            )
            chart.set_title({"name": "Perfil longitudinal: km vs cota"})
            chart.set_x_axis({"name": "Km eje"})
            chart.set_y_axis({"name": "Cota (m)"})
            chart.set_legend({"none": True})
            ws.insert_chart("H3", chart, {"x_scale": 1.35, "y_scale": 1.2})

        # Índice y dibujo individual de cada sección transversal.
        # Se usa una hoja por sección para que el dibujo quede visible y editable dentro de Excel.
        index_sheet = workbook.add_worksheet("08_Indice_XS")
        writer.sheets["08_Indice_XS"] = index_sheet
        index_headers = [
            "N°",
            "section_id",
            "Hoja dibujo",
            "km_eje",
            "Progresiva",
            "origen",
            "calidad",
            "n_puntos",
            "cota_eje_estimada_m",
            "observacion",
        ]
        index_sheet.write(0, 0, "Índice de dibujos de secciones transversales", title_fmt)
        index_sheet.write(1, 0, "Cada hoja XS_* contiene tabla offset-cota y gráfico cartesiano X=offset; Y=cota.", small_note_fmt)
        for c, h in enumerate(index_headers):
            index_sheet.write(3, c, h, header_fmt)
        index_sheet.freeze_panes(4, 0)
        index_sheet.set_column(0, 0, 6, int_fmt)
        index_sheet.set_column(1, 2, 18)
        index_sheet.set_column(3, 4, 13, km_fmt)
        index_sheet.set_column(5, 9, 24)

        # Orden estable por progresiva.
        sections_ordered = sorted(sections, key=lambda s: (float(s.chainage_m), str(s.section_id)))
        for idx, sec in enumerate(sections_ordered, start=1):
            sheet_name = f"XS_{idx:03d}"
            km_label = _format_km(sec.km)
            q_info = _quality_for_section(sec.section_id)
            s_info = _summary_for_section(sec.section_id)
            calidad = str(q_info.get("calidad", "")) if q_info else ""
            motivo = str(q_info.get("motivo", "")) if q_info else ""
            n_puntos = int(s_info.get("n_puntos_perfil", 0) or 0)
            cota_eje = s_info.get("cota_eje_estimada_m", "")

            # Registro en índice con vínculo interno.
            index_row = idx + 3
            index_sheet.write_number(index_row, 0, idx, int_fmt)
            index_sheet.write(index_row, 1, sec.section_id)
            index_sheet.write_url(index_row, 2, f"internal:'{sheet_name}'!A1", string=sheet_name)
            index_sheet.write_number(index_row, 3, float(sec.km), km_fmt)
            index_sheet.write(index_row, 4, km_label)
            index_sheet.write(index_row, 5, sec.origen)
            index_sheet.write(index_row, 6, calidad, weak_fmt if calidad == "DEBIL" else ok_fmt if calidad == "OK" else None)
            index_sheet.write_number(index_row, 7, n_puntos, int_fmt)
            if cota_eje is not None and not pd.isna(cota_eje):
                index_sheet.write_number(index_row, 8, float(cota_eje), num_fmt)
            else:
                index_sheet.write(index_row, 8, "")
            index_sheet.write(index_row, 9, motivo)

            ws = workbook.add_worksheet(sheet_name)
            writer.sheets[sheet_name] = ws
            ws.set_zoom(90)
            ws.freeze_panes(8, 0)
            ws.write(0, 0, f"Dibujo sección transversal {sec.section_id}", section_title_fmt)
            ws.write(1, 0, "Progresiva")
            ws.write(1, 1, km_label)
            ws.write(1, 2, "km_eje")
            ws.write_number(1, 3, float(sec.km), km_fmt)
            ws.write(2, 0, "Ancho sección (m)")
            ws.write_number(2, 1, float(sec.line_metric.length), num_fmt)
            ws.write(2, 2, "Origen")
            ws.write(2, 3, sec.origen)
            ws.write(3, 0, "Calidad")
            ws.write(3, 1, calidad, weak_fmt if calidad == "DEBIL" else ok_fmt if calidad == "OK" else None)
            ws.write(3, 2, "Motivo")
            ws.write(3, 3, motivo, warning_fmt if calidad == "DEBIL" else note_fmt)
            ws.write_url(5, 0, "internal:'08_Indice_XS'!A1", string="Volver al índice")
            ws.write(6, 0, "Datos del perfil transversal", header_light_fmt)

            # Dataset de perfil de la sección.
            if profile_points is not None and not profile_points.empty and "section_id" in profile_points.columns:
                sec_df = profile_points[profile_points["section_id"].astype(str) == str(sec.section_id)].sort_values("offset_m").copy()
            else:
                sec_df = pd.DataFrame()

            if sec_df.empty:
                ws.write(8, 0, "Sin puntos de intersección con curvas de nivel. Revisar ancho de sección, distancia entre curvas o complementar con MDE/topografía.", warning_fmt)
                ws.set_column(0, 0, 32)
                ws.set_column(1, 6, 16)
                continue

            # Columnas priorizadas para revisión técnica.
            preferred_cols = [
                "offset_m",
                "elevacion_m",
                "station_from_left_m",
                "x_utm",
                "y_utm",
                "lon",
                "lat",
                "contour_id",
            ]
            cols = [c for c in preferred_cols if c in sec_df.columns]
            if not cols:
                cols = list(sec_df.columns)
            plot_df = sec_df[cols].copy()
            # Escritura manual para evitar depender de to_excel con muchas hojas.
            start_row = 8
            for c, col_name in enumerate(plot_df.columns):
                ws.write(start_row, c, col_name, header_fmt)
            for r_idx, (_, row) in enumerate(plot_df.iterrows(), start=start_row + 1):
                for c_idx, col_name in enumerate(plot_df.columns):
                    v = row[col_name]
                    if v is None or pd.isna(v):
                        ws.write(r_idx, c_idx, "")
                    elif isinstance(v, (int, float, np.integer, np.floating)):
                        ws.write_number(r_idx, c_idx, float(v), num_fmt)
                    else:
                        ws.write(r_idx, c_idx, str(v))
            ws.autofilter(start_row, 0, start_row + len(plot_df), max(len(plot_df.columns) - 1, 0))
            for c, col_name in enumerate(plot_df.columns):
                width = 14
                if str(col_name).lower() in {"contour_id", "section_id"}:
                    width = 22
                ws.set_column(c, c, width, num_fmt if pd.api.types.is_numeric_dtype(plot_df[col_name]) else None)

            # Columnas auxiliares para línea vertical del eje X=0.
            offset_col = plot_df.columns.get_loc("offset_m") if "offset_m" in plot_df.columns else None
            elev_col = plot_df.columns.get_loc("elevacion_m") if "elevacion_m" in plot_df.columns else None
            n = len(plot_df)
            if offset_col is not None and elev_col is not None and n >= 1:
                y_values = pd.to_numeric(plot_df["elevacion_m"], errors="coerce").dropna()
                x_values = pd.to_numeric(plot_df["offset_m"], errors="coerce").dropna()
                if not y_values.empty and not x_values.empty:
                    y_min = float(y_values.min())
                    y_max = float(y_values.max())
                    y_pad = max((y_max - y_min) * 0.08, 0.5)
                    y_min_axis = y_min - y_pad
                    y_max_axis = y_max + y_pad
                    x_min_axis = min(float(x_values.min()), -float(sec.line_metric.length) / 2.0)
                    x_max_axis = max(float(x_values.max()), float(sec.line_metric.length) / 2.0)

                    aux_col = max(len(plot_df.columns) + 2, 10)
                    ws.write(start_row, aux_col, "eje_x", header_fmt)
                    ws.write(start_row, aux_col + 1, "eje_y", header_fmt)
                    ws.write_number(start_row + 1, aux_col, 0.0, num_fmt)
                    ws.write_number(start_row + 2, aux_col, 0.0, num_fmt)
                    ws.write_number(start_row + 1, aux_col + 1, y_min_axis, num_fmt)
                    ws.write_number(start_row + 2, aux_col + 1, y_max_axis, num_fmt)
                    ws.set_column(aux_col, aux_col + 1, 10, num_fmt)

                    chart = workbook.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
                    chart.add_series(
                        {
                            "name": f"Terreno {sec.section_id}",
                            "categories": [sheet_name, start_row + 1, offset_col, start_row + n, offset_col],
                            "values": [sheet_name, start_row + 1, elev_col, start_row + n, elev_col],
                            "marker": {"type": "circle", "size": 5, "border": {"color": "#1F4E78"}, "fill": {"color": "#1F4E78"}},
                            "line": {"color": "#1F4E78", "width": 1.5},
                        }
                    )
                    chart.add_series(
                        {
                            "name": "Eje cauce X=0",
                            "categories": [sheet_name, start_row + 1, aux_col, start_row + 2, aux_col],
                            "values": [sheet_name, start_row + 1, aux_col + 1, start_row + 2, aux_col + 1],
                            "marker": {"type": "none"},
                            "line": {"color": "#C00000", "width": 1.25, "dash_type": "dash"},
                        }
                    )
                    chart.set_title({"name": f"{sec.section_id} - Perfil transversal {km_label}"})
                    chart.set_x_axis({"name": "Offset desde eje del cauce (m)", "min": x_min_axis, "max": x_max_axis})
                    chart.set_y_axis({"name": "Cota terreno (m)", "min": y_min_axis, "max": y_max_axis})
                    chart.set_legend({"position": "bottom"})
                    chart.set_size({"width": 720, "height": 380})
                    ws.insert_chart("J3", chart)
                else:
                    ws.write(8, 9, "No fue posible construir gráfico: faltan offset o cota numérica.", warning_fmt)

        # Si existe al menos una sección con puntos, mantiene una hoja de referencia con el primer perfil.
        # Esto conserva compatibilidad con versiones previas del Excel.
        if not profile_points.empty and {"section_id", "offset_m", "elevacion_m"}.issubset(profile_points.columns):
            sec0 = str(profile_points["section_id"].dropna().iloc[0])
            df_first = profile_points[profile_points["section_id"].astype(str) == sec0].sort_values("offset_m").copy()
            df_first.to_excel(writer, sheet_name="09_Grafico_XS_Ref", index=False, startrow=1)
            ws = writer.sheets["09_Grafico_XS_Ref"]
            ws.write(0, 0, f"Perfil transversal de referencia: {sec0}", header_fmt)
            for col_idx, col_name in enumerate(df_first.columns):
                ws.write(1, col_idx, col_name, header_fmt)
                ws.set_column(col_idx, col_idx, 16)
            col_offset = df_first.columns.get_loc("offset_m")
            col_elev = df_first.columns.get_loc("elevacion_m")
            n = len(df_first)
            chart = workbook.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
            chart.add_series(
                {
                    "name": sec0,
                    "categories": ["09_Grafico_XS_Ref", 2, col_offset, n + 1, col_offset],
                    "values": ["09_Grafico_XS_Ref", 2, col_elev, n + 1, col_elev],
                    "marker": {"type": "circle", "size": 5},
                }
            )
            chart.set_title({"name": "Perfil transversal: offset vs cota"})
            chart.set_x_axis({"name": "Offset desde eje (m)"})
            chart.set_y_axis({"name": "Cota terreno (m)"})
            chart.set_legend({"none": True})
            ws.insert_chart("M3", chart, {"x_scale": 1.35, "y_scale": 1.2})

    mem.seek(0)
    return mem.getvalue()

def make_zip_download(
    sections: List[SectionDef],
    profile_points: pd.DataFrame,
    profile_summary: pd.DataFrame,
    longitudinal_axis: pd.DataFrame,
    longitudinal_estimated: pd.DataFrame,
    axis_metric: LineString,
    contours_metric: List[Tuple[str, float, LineString]],
    inv: Transformer,
    metric_epsg: str = "EPSG:32719",
    section_quality: Optional[pd.DataFrame] = None,
) -> bytes:
    mem = io.BytesIO()
    hec_df = hec_ras_like_dataframe(profile_points)
    section_quality = section_quality if section_quality is not None else pd.DataFrame()
    long_for_dxf = longitudinal_estimated if not longitudinal_estimated.empty else longitudinal_axis
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("00_salida_excel_secciones_y_perfil_longitudinal.xlsx", make_excel_download(sections, profile_points, profile_summary, longitudinal_axis, longitudinal_estimated, inv, metric_epsg=metric_epsg, section_quality=section_quality))
        zf.writestr("01_puntos_perfiles_transversales.csv", profile_points.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("02_resumen_secciones.csv", profile_summary.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("03_perfil_longitudinal_eje_curvas.csv", longitudinal_axis.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("04_perfil_longitudinal_estimado_secciones.csv", longitudinal_estimated.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("05_tabla_tipo_hec_ras_station_elevation.csv", hec_df.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("06_calidad_y_relleno_secciones.csv", section_quality.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("07_lineas_secciones.geojson", sections_to_geojson(sections, inv))
        zf.writestr("08_puntos_perfiles.geojson", points_to_geojson(profile_points))
        zf.writestr("09_puntos_perfil_longitudinal.geojson", longitudinal_to_geojson(longitudinal_axis))
        zf.writestr("10_secciones_y_puntos.kmz", make_kmz(sections, profile_points, inv))
        zf.writestr("11_planta_utm_secciones_eje_curvas.dxf", make_plan_dxf(axis_metric, sections, contours_metric).encode("utf-8"))
        zf.writestr("12_perfiles_transversales_2d_offset_cota.dxf", make_profiles_dxf(profile_points, sections[0].line_metric.length if sections else 80.0).encode("utf-8"))
        zf.writestr("13_perfil_longitudinal_2d_progresiva_cota.dxf", make_longitudinal_dxf(long_for_dxf).encode("utf-8"))
        zf.writestr(
            "LEEME.txt",
            (
                "Salida de la aplicación Generador de secciones transversales KMZ/KML\n\n"
                "01_puntos_perfiles_transversales.csv: puntos de intersección sección-curva de nivel, con offset y cota.\n"
                "02_resumen_secciones.csv: resumen de cada sección, km, ancho, número de puntos y cota estimada del eje.\n"
                "03_perfil_longitudinal_eje_curvas.csv: cruces directos del eje con curvas de nivel.\n"
                "04_perfil_longitudinal_estimado_secciones.csv: cota estimada del eje por interpolación en cada sección transversal.\n"
                "05_tabla_tipo_hec_ras_station_elevation.csv: tabla preliminar station-elevation por sección.\n"
                "06_calidad_y_relleno_secciones.csv: control de calidad, marca secciones débiles y rellenos generados.\n"
                "07_lineas_secciones.geojson: líneas de secciones en WGS84.\n"
                "08_puntos_perfiles.geojson: puntos perfil en WGS84.\n"
                "09_puntos_perfil_longitudinal.geojson: puntos del perfil longitudinal en WGS84.\n"
                "10_secciones_y_puntos.kmz: visualización rápida en Google Earth.\n"
                "11_planta_utm_secciones_eje_curvas.dxf: geometría en planta en coordenadas UTM.\n"
                "12_perfiles_transversales_2d_offset_cota.dxf: perfiles cartesianos X=offset, Y=cota.\n"
                "13_perfil_longitudinal_2d_progresiva_cota.dxf: perfil longitudinal X=progresiva, Y=cota.\n\n"
                "Limitación: con solo curvas de nivel se obtiene una geometría preliminar. Para diseño hidráulico, socavación o transporte de sedimentos se recomienda complementar con topografía de detalle, MDE/LiDAR, rugosidad, granulometría y caudales de diseño.\n"
            ).encode("utf-8"),
        )
    return mem.getvalue()


# --------------------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------------------

st.title("📐 Generador de secciones transversales desde KMZ/KML")
st.caption(f"Curvas de nivel + eje de cauce → secciones transversales por kilometraje, perfil longitudinal y exportación Excel/SIG. Versión: {APP_VERSION}")

with st.expander("Metodología resumida", expanded=False):
    st.markdown(
        """
        1. Se carga un archivo **KMZ/KML** con curvas de nivel y eje de cauce.
        2. El usuario selecciona cuál línea corresponde al **eje del cauce**.
        3. Las demás líneas se usan como **curvas de nivel**, con cota detectada o editada manualmente.
        4. La aplicación genera secciones normales al eje según:
           - ancho definido;
           - km inicial y final;
           - separación estándar;
           - tramo especial de densificación con N perfiles entre dos km.
        5. Cada sección se intersecta con las curvas de nivel para obtener pares **offset–cota**.
        6. Opcionalmente, se detectan **secciones débiles** y se agregan secciones intermedias de relleno.
        7. Se exportan Excel consolidado, perfiles CSV, resumen de secciones, GeoJSON, KMZ y DXF.
        """
    )

col_a, col_b = st.columns([2, 1])
with col_a:
    uploaded = st.file_uploader("Cargar KMZ o KML con curvas de nivel y eje del cauce", type=["kmz", "kml"])
with col_b:
    metric_epsg = st.text_input(
        "CRS métrico de cálculo",
        value="EPSG:32719",
        help="Para Región de Coquimbo normalmente usar EPSG:32719: WGS84 / UTM zona 19S.",
    )

if uploaded is None:
    st.info("Carga un KMZ/KML para iniciar. El archivo debe contener LineString para eje y curvas de nivel.")
    st.stop()

try:
    fwd, inv = make_transformers(metric_epsg)
    kml_text = read_kml_or_kmz(uploaded, uploaded.name)
    lines = extract_lines_from_kml(kml_text)
except Exception as exc:
    st.error(f"No se pudo leer el archivo: {exc}")
    st.stop()

if not lines:
    st.warning("No se encontraron líneas tipo LineString en el KMZ/KML.")
    st.stop()

lines_df = get_lines_dataframe(lines, fwd)
st.subheader("1) Elementos lineales detectados")
st.dataframe(lines_df, use_container_width=True, hide_index=True)

line_options = [f"{r.fid} | {r.name} | L={r.largo_m:,.1f} m" for _, r in lines_df.iterrows()]
def _fid_from_option(opt: str) -> str:
    return opt.split("|")[0].strip()

st.subheader("2) Selección de eje y curvas de nivel")
col1, col2 = st.columns([1, 1])
with col1:
    axis_opt = st.selectbox("Seleccionar eje del cauce", line_options)
with col2:
    filter_regex = st.text_input(
        "Filtro opcional para curvas por nombre",
        value="",
        help="Ejemplo: curva|contour|cota. Si se deja vacío, se consideran todas las líneas excepto el eje.",
    )

axis_fid = _fid_from_option(axis_opt)
axis_feature = next(f for f in lines if f.fid == axis_fid)
axis_metric = project_geom(axis_feature.geometry_wgs84, fwd)

candidate_contours = [f for f in lines if f.fid != axis_fid]
if filter_regex.strip():
    try:
        rx = re.compile(filter_regex, re.IGNORECASE)
        candidate_contours = [f for f in candidate_contours if rx.search(f.name)]
    except re.error:
        st.warning("El filtro regex no es válido; se usarán todas las líneas excepto el eje.")

if not candidate_contours:
    st.warning("No quedaron curvas de nivel candidatas. Revisa el eje seleccionado o el filtro.")
    st.stop()

contour_edit_df = pd.DataFrame(
    [
        {
            "usar": True,
            "fid": f.fid,
            "nombre": f.name,
            "cota_m": f.z_candidate,
            "largo_m": round(project_geom(f.geometry_wgs84, fwd).length, 2),
        }
        for f in candidate_contours
    ]
)

st.markdown("**Revisar/editar cotas de curvas de nivel**")
st.caption("Si la cota no fue detectada correctamente, edítala antes de generar perfiles.")
contour_edit_df = st.data_editor(
    contour_edit_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "usar": st.column_config.CheckboxColumn("Usar", default=True),
        "cota_m": st.column_config.NumberColumn("Cota m", step=0.5, format="%.3f"),
    },
)

valid_contours = contour_edit_df[(contour_edit_df["usar"] == True) & contour_edit_df["cota_m"].notna()].copy()
if valid_contours.empty:
    st.error("No hay curvas con cota válida. Debes ingresar al menos una cota.")
    st.stop()

contours_metric: List[Tuple[str, float, LineString]] = []
by_fid = {f.fid: f for f in candidate_contours}
for _, row in valid_contours.iterrows():
    f = by_fid[row["fid"]]
    g = project_geom(f.geometry_wgs84, fwd)
    contours_metric.append((str(row["fid"]), float(row["cota_m"]), g))

axis_length_km = axis_metric.length / 1000.0
st.success(f"Eje seleccionado: {axis_feature.name}. Largo calculado: {axis_length_km:.3f} km. Curvas válidas: {len(contours_metric)}.")

st.subheader("3) Parámetros de secciones transversales")
col1, col2, col3 = st.columns(3)
with col1:
    width_m = st.number_input("Ancho total de cada sección (m)", min_value=1.0, value=80.0, step=5.0)
with col2:
    km_start = st.number_input("Km inicial de generación", min_value=0.0, max_value=max(axis_length_km, 0.001), value=0.0, step=0.1, format="%.3f")
with col3:
    km_end = st.number_input("Km final de generación", min_value=0.0, max_value=max(axis_length_km, 0.001), value=float(round(axis_length_km, 3)), step=0.1, format="%.3f")

col4, col5, col6 = st.columns(3)
with col4:
    standard_spacing_m = st.number_input("Separación estándar entre secciones (m)", min_value=1.0, value=100.0, step=10.0)
with col5:
    include_ends = st.checkbox("Incluir perfiles en km inicial y final", value=True)
with col6:
    max_sections_warn = st.number_input("Límite recomendado de secciones", min_value=50, value=500, step=50)

st.markdown("**Tramo de densificación a menor distancia**")
col7, col8, col9 = st.columns(3)
with col7:
    dense_km_start = st.number_input("Km inicial densificación", min_value=0.0, max_value=max(axis_length_km, 0.001), value=0.0, step=0.1, format="%.3f")
with col8:
    dense_km_end = st.number_input("Km final densificación", min_value=0.0, max_value=max(axis_length_km, 0.001), value=0.0, step=0.1, format="%.3f")
with col9:
    dense_count = st.number_input("N° perfiles en tramo densificado", min_value=0, value=0, step=1)

if dense_count > 1 and abs(dense_km_end - dense_km_start) > 1e-9:
    dense_sep = abs(dense_km_end - dense_km_start) * 1000.0 / (dense_count - 1)
    st.caption(f"Separación aproximada en tramo densificado: {dense_sep:.2f} m.")
elif dense_count == 1:
    st.caption("Se generará un perfil en el punto medio del tramo densificado.")


st.markdown("**Control de calidad y relleno de secciones débiles**")
colq1, colq2, colq3, colq4 = st.columns(4)
with colq1:
    activar_relleno_debil = st.checkbox(
        "Rellenar secciones débiles",
        value=True,
        help="Agrega secciones intermedias alrededor de perfiles con poca información de cota.",
    )
with colq2:
    min_puntos_seccion = st.number_input(
        "Mín. puntos por sección",
        min_value=2,
        max_value=20,
        value=4,
        step=1,
        help="Si una sección tiene menos puntos offset-cota que este valor, se marca como débil.",
    )
with colq3:
    max_tramo_sin_dato_m = st.number_input(
        "Máx. tramo sin dato (m)",
        min_value=1.0,
        value=max(20.0, float(width_m) / 3.0),
        step=5.0,
        help="Si la distancia entre puntos de cota consecutivos supera este valor, la sección se considera débil.",
    )
with colq4:
    n_rellenos_por_lado = st.number_input(
        "Rellenos por tramo débil",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        help="Cantidad de secciones intermedias entre una sección débil y sus vecinas.",
    )

colq5, colq6 = st.columns(2)
with colq5:
    exigir_cota_eje = st.checkbox(
        "Exigir cota estimada en eje",
        value=True,
        help="Marca como débil la sección cuando no se puede interpolar cota en el eje del cauce.",
    )
with colq6:
    min_separacion_relleno_m = st.number_input(
        "Separación mínima para relleno (m)",
        min_value=0.5,
        value=5.0,
        step=0.5,
        help="Evita crear secciones de relleno demasiado juntas o duplicadas.",
    )

if st.button("Generar secciones y perfiles", type="primary"):
    chainages = generate_chainages(
        axis_length_m=axis_metric.length,
        km_start=km_start,
        km_end=km_end,
        standard_spacing_m=standard_spacing_m,
        dense_km_start=dense_km_start if dense_count > 0 else None,
        dense_km_end=dense_km_end if dense_count > 0 else None,
        dense_count=int(dense_count),
        include_ends=include_ends,
    )

    if len(chainages) > max_sections_warn:
        st.warning(f"Se generaron {len(chainages)} secciones, sobre el límite recomendado definido ({max_sections_warn}).")

    # Primera pasada: secciones base solicitadas por el usuario.
    sections_base = build_sections(axis_metric, chainages, width_m)
    profile_points_base, profile_summary_base = sample_profiles(sections_base, contours_metric, inv)
    quality_base = evaluate_section_quality(
        sections_base,
        profile_points_base,
        profile_summary_base,
        min_points=int(min_puntos_seccion),
        max_gap_m=float(max_tramo_sin_dato_m),
        require_axis_elevation=bool(exigir_cota_eje),
    )

    if activar_relleno_debil:
        chainages_final, origin_map = build_infill_chainages_from_weak_sections(
            chainages,
            quality_base,
            axis_length_m=axis_metric.length,
            n_between=int(n_rellenos_por_lado),
            min_spacing_m=float(min_separacion_relleno_m),
        )
    else:
        chainages_final = chainages
        origin_map = {float(ch): ("base", "") for ch in chainages}

    sections = build_sections(axis_metric, chainages_final, width_m, origen_por_chainage=origin_map)
    profile_points, profile_summary = sample_profiles(sections, contours_metric, inv)
    section_quality = evaluate_section_quality(
        sections,
        profile_points,
        profile_summary,
        min_points=int(min_puntos_seccion),
        max_gap_m=float(max_tramo_sin_dato_m),
        require_axis_elevation=bool(exigir_cota_eje),
    )
    longitudinal_axis = sample_longitudinal_axis_profile(axis_metric, contours_metric, inv)
    longitudinal_estimated = estimated_longitudinal_from_sections(profile_summary)

    st.session_state["sections"] = sections
    st.session_state["profile_points"] = profile_points
    st.session_state["profile_summary"] = profile_summary
    st.session_state["section_quality"] = section_quality
    st.session_state["quality_base"] = quality_base
    st.session_state["longitudinal_axis"] = longitudinal_axis
    st.session_state["longitudinal_estimated"] = longitudinal_estimated
    st.session_state["axis_metric"] = axis_metric
    st.session_state["contours_metric"] = contours_metric
    st.session_state["inv_transformer"] = inv

if "sections" not in st.session_state:
    st.stop()

sections = st.session_state["sections"]
profile_points = st.session_state["profile_points"]
profile_summary = st.session_state["profile_summary"]
section_quality = st.session_state.get("section_quality", pd.DataFrame())
quality_base = st.session_state.get("quality_base", pd.DataFrame())
longitudinal_axis = st.session_state.get("longitudinal_axis", pd.DataFrame())
longitudinal_estimated = st.session_state.get("longitudinal_estimated", pd.DataFrame())
axis_metric_saved = st.session_state.get("axis_metric", axis_metric)
contours_metric_saved = st.session_state.get("contours_metric", contours_metric)
inv = st.session_state["inv_transformer"]

st.subheader("4) Resultados")
sections_df = sections_to_dataframe(sections, inv)
met1, met2, met3, met4, met5, met6 = st.columns(6)
met1.metric("Secciones generadas", len(sections))
met2.metric("Puntos perfil", len(profile_points))
met3.metric("Secciones con puntos", int((profile_summary["n_puntos_perfil"] > 0).sum()) if not profile_summary.empty else 0)
met4.metric("Rellenos agregados", int((sections_df["origen"] == "relleno_debil").sum()) if "origen" in sections_df.columns else 0)
met5.metric("Secciones débiles", int((section_quality["calidad"] == "DEBIL").sum()) if not section_quality.empty and "calidad" in section_quality.columns else 0)
met6.metric("Perfil longitudinal", len(longitudinal_axis) + len(longitudinal_estimated))

if profile_points.empty:
    st.warning("No se detectaron intersecciones entre secciones y curvas de nivel. Revisa ancho de sección, CRS, eje o curvas.")

with st.expander("Ver secciones generadas: km, eje y extremos", expanded=True):
    st.dataframe(sections_df, use_container_width=True, hide_index=True)

with st.expander("Ver control de calidad y relleno de secciones débiles", expanded=True):
    if not quality_base.empty:
        debiles_base = int((quality_base["calidad"] == "DEBIL").sum()) if "calidad" in quality_base.columns else 0
        st.caption(f"Primera pasada: {debiles_base} secciones débiles antes del relleno automático.")
    if not section_quality.empty:
        st.dataframe(section_quality, use_container_width=True, hide_index=True)
        if "calidad" in section_quality.columns and (section_quality["calidad"] == "DEBIL").any():
            st.warning("Persisten secciones débiles. Revisa ancho, curvas disponibles, separación o complementa con topografía/MDE.")
    else:
        st.info("No hay tabla de calidad disponible.")

tab_planta, tab_transversal, tab_longitudinal, tab_tablas, tab_export = st.tabs(
    ["Vista en planta", "Perfil transversal", "Perfil longitudinal", "Tablas", "Exportación"]
)

with tab_planta:
    st.markdown("**Vista en planta en coordenadas UTM**")
    st.caption("La gráfica permite revisar la coherencia espacial entre eje, curvas y secciones. Para precisión geométrica, usar el KMZ/GeoJSON/DXF exportado.")
    show_contours_plot = st.checkbox("Mostrar curvas de nivel en vista rápida", value=True)
    max_contours_plot = st.slider("Máximo de curvas a dibujar en vista rápida", min_value=20, max_value=500, value=200, step=20)
    plan_df = make_plan_view_df(axis_metric_saved, sections, contours_metric_saved, include_contours=show_contours_plot, max_contours=max_contours_plot)
    if not plan_df.empty:
        base_enc = {
            "x": alt.X("x_utm:Q", title="Este UTM (m)", scale=alt.Scale(zero=False)),
            "y": alt.Y("y_utm:Q", title="Norte UTM (m)", scale=alt.Scale(zero=False)),
        }
        layers = []
        curves_df = plan_df[plan_df["tipo"] == "Curva de nivel"]
        axis_df = plan_df[plan_df["tipo"] == "Eje"]
        sections_plot_df = plan_df[plan_df["tipo"] == "Sección"]
        if not curves_df.empty:
            layers.append(
                alt.Chart(curves_df).mark_line(opacity=0.35).encode(
                    **base_enc,
                    detail="grupo:N",
                    color=alt.value("#9CA3AF"),
                    tooltip=["tipo", "grupo", alt.Tooltip("x_utm:Q", format=".2f"), alt.Tooltip("y_utm:Q", format=".2f")],
                )
            )
        if not axis_df.empty:
            layers.append(
                alt.Chart(axis_df).mark_line(size=3).encode(
                    **base_enc,
                    detail="grupo:N",
                    color=alt.value("#1D4ED8"),
                    tooltip=["tipo", "grupo", alt.Tooltip("x_utm:Q", format=".2f"), alt.Tooltip("y_utm:Q", format=".2f")],
                )
            )
        if not sections_plot_df.empty:
            layers.append(
                alt.Chart(sections_plot_df).mark_line(size=2.5, opacity=0.95).encode(
                    **base_enc,
                    detail="grupo:N",
                    color=alt.value("#DC2626"),
                    tooltip=["tipo", "grupo", alt.Tooltip("x_utm:Q", format=".2f"), alt.Tooltip("y_utm:Q", format=".2f")],
                )
            )
            centers_df = sections_df[["section_id", "eje_x_utm", "eje_y_utm", "km_eje"]].rename(
                columns={"eje_x_utm": "x_utm", "eje_y_utm": "y_utm"}
            )
            layers.append(
                alt.Chart(centers_df).mark_point(size=45, filled=True).encode(
                    **base_enc,
                    color=alt.value("#111827"),
                    tooltip=["section_id", alt.Tooltip("km_eje:Q", format=".4f"), alt.Tooltip("x_utm:Q", format=".2f"), alt.Tooltip("y_utm:Q", format=".2f")],
                )
            )
        if layers:
            chart_plan = alt.layer(*layers).properties(height=560).interactive()
            st.altair_chart(chart_plan, use_container_width=True)
            st.caption("Azul: eje del cauce. Rojo: secciones generadas. Gris: curvas de nivel. Punto negro: eje de cada sección.")
        else:
            st.info("No hay geometría suficiente para graficar la planta.")
    else:
        st.info("No hay geometría suficiente para graficar la planta.")

with tab_transversal:
    st.markdown("**Perfil transversal cartesiano**")
    st.caption("Eje X = distancia transversal desde el eje del cauce u offset (m). Eje Y = cota del terreno (m). El offset 0 corresponde al eje del cauce.")
    sec_ids = profile_summary.loc[profile_summary["n_puntos_perfil"] > 0, "section_id"].tolist() if not profile_summary.empty else []
    if sec_ids:
        sec_sel = st.selectbox("Seleccionar sección", sec_ids)
        dfp = profile_points[profile_points["section_id"] == sec_sel].sort_values("offset_m")
        cota_eje = profile_summary.loc[profile_summary["section_id"] == sec_sel, "cota_eje_estimada_m"].iloc[0]
        base = (
            alt.Chart(dfp)
            .mark_line(point=True)
            .encode(
                x=alt.X("offset_m:Q", title="Distancia transversal desde eje / offset (m)"),
                y=alt.Y("elevacion_m:Q", title="Cota terreno (m)", scale=alt.Scale(zero=False)),
                tooltip=["section_id", alt.Tooltip("km_eje:Q", format=".3f"), alt.Tooltip("offset_m:Q", format=".2f"), alt.Tooltip("elevacion_m:Q", format=".2f")],
            )
            .properties(height=420)
        )
        eje = alt.Chart(pd.DataFrame({"offset_m": [0]})).mark_rule(strokeDash=[6, 4]).encode(x="offset_m:Q")
        st.altair_chart((base + eje).interactive(), use_container_width=True)
        if pd.notna(cota_eje):
            st.success(f"Cota estimada en eje para {sec_sel}: {float(cota_eje):.3f} m")
        else:
            st.info("La cota del eje no pudo interpolarse porque el eje no queda entre puntos suficientes de curvas de nivel para esta sección.")
        st.dataframe(dfp, use_container_width=True, hide_index=True)
    else:
        st.info("No hay secciones con intersecciones suficientes para graficar perfil transversal.")

with tab_longitudinal:
    st.markdown("**Perfil longitudinal del eje del cauce**")
    st.caption("Se muestran dos lecturas: cruces directos eje-curva y cota estimada del eje desde cada sección transversal cuando es posible.")

    if not longitudinal_estimated.empty:
        chart_long_est = (
            alt.Chart(longitudinal_estimated)
            .mark_line(point=True)
            .encode(
                x=alt.X("km_eje:Q", title="Km sobre eje del cauce"),
                y=alt.Y("elevacion_m:Q", title="Cota eje estimada (m)", scale=alt.Scale(zero=False)),
                tooltip=["section_id", alt.Tooltip("km_eje:Q", format=".4f"), alt.Tooltip("elevacion_m:Q", format=".2f")],
            )
            .properties(height=380, title="Perfil longitudinal estimado desde secciones")
            .interactive()
        )
        st.altair_chart(chart_long_est, use_container_width=True)
    else:
        st.info("No se pudo estimar perfil longitudinal desde secciones. Puede faltar intersección suficiente en las secciones transversales.")

    if not longitudinal_axis.empty:
        chart_long_axis = (
            alt.Chart(longitudinal_axis)
            .mark_point()
            .encode(
                x=alt.X("km_eje:Q", title="Km sobre eje del cauce"),
                y=alt.Y("elevacion_m:Q", title="Cota curva intersectada (m)", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("km_eje:Q", format=".4f"), alt.Tooltip("elevacion_m:Q", format=".2f"), "contour_id"],
            )
            .properties(height=300, title="Cruces directos eje-curvas de nivel")
            .interactive()
        )
        st.altair_chart(chart_long_axis, use_container_width=True)
        st.dataframe(longitudinal_axis, use_container_width=True, hide_index=True)
    else:
        st.info("El eje no intersectó directamente las curvas de nivel o las curvas no cruzan el eje dentro del tramo seleccionado.")

with tab_tablas:
    st.markdown("**Secciones generadas**")
    st.dataframe(sections_df, use_container_width=True, hide_index=True)

    st.markdown("**Resumen por sección**")
    st.dataframe(profile_summary, use_container_width=True, hide_index=True)

    st.markdown("**Control de calidad y secciones de relleno**")
    st.caption("DEBIL indica perfiles con poca información, sin cota de eje o con grandes tramos sin puntos de curva. Las filas con origen relleno_debil fueron agregadas automáticamente.")
    st.dataframe(section_quality, use_container_width=True, hide_index=True)

    if not profile_points.empty:
        st.markdown("**Puntos de perfiles transversales**")
        st.dataframe(profile_points, use_container_width=True, hide_index=True)

    hec_df = hec_ras_like_dataframe(profile_points)
    st.markdown("**Tabla preliminar tipo HEC-RAS: station–elevation**")
    st.caption("Formato base para revisar geometría: cada sección queda como progresiva/river station y pares estación–cota. Requiere depuración antes de modelación hidráulica formal.")
    st.dataframe(hec_df, use_container_width=True, hide_index=True)

    if not longitudinal_estimated.empty:
        st.markdown("**Perfil longitudinal estimado desde secciones**")
        st.dataframe(longitudinal_estimated, use_container_width=True, hide_index=True)

with tab_export:
    st.subheader("5) Exportación")
    zip_bytes = make_zip_download(
        sections,
        profile_points,
        profile_summary,
        longitudinal_axis,
        longitudinal_estimated,
        axis_metric_saved,
        contours_metric_saved,
        inv,
        metric_epsg=metric_epsg,
        section_quality=section_quality,
    )
    excel_bytes = make_excel_download(
        sections,
        profile_points,
        profile_summary,
        longitudinal_axis,
        longitudinal_estimated,
        inv,
        metric_epsg=metric_epsg,
        section_quality=section_quality,
    )
    colw, colx, coly, colz = st.columns(4)
    with colw:
        st.download_button(
            "Descargar Excel secciones + perfil longitudinal",
            data=excel_bytes,
            file_name="secciones_y_perfil_longitudinal.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with colx:
        st.download_button(
            "Descargar paquete ZIP completo",
            data=zip_bytes,
            file_name="secciones_transversales_kmz_v4.zip",
            mime="application/zip",
        )
    with coly:
        st.download_button(
            "Descargar CSV puntos perfil",
            data=profile_points.to_csv(index=False).encode("utf-8-sig"),
            file_name="puntos_perfiles_transversales.csv",
            mime="text/csv",
        )
    with colz:
        st.download_button(
            "Descargar KMZ secciones+puntos",
            data=make_kmz(sections, profile_points, inv),
            file_name="secciones_y_puntos.kmz",
            mime="application/vnd.google-earth.kmz",
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Descargar DXF planta UTM",
            data=make_plan_dxf(axis_metric_saved, sections, contours_metric_saved).encode("utf-8"),
            file_name="planta_utm_secciones_eje_curvas.dxf",
            mime="application/dxf",
        )
    with col2:
        st.download_button(
            "Descargar DXF perfiles transversales",
            data=make_profiles_dxf(profile_points, sections[0].line_metric.length if sections else width_m).encode("utf-8"),
            file_name="perfiles_transversales_2d_offset_cota.dxf",
            mime="application/dxf",
        )
    with col3:
        long_for_dxf = longitudinal_estimated if not longitudinal_estimated.empty else longitudinal_axis
        st.download_button(
            "Descargar DXF perfil longitudinal",
            data=make_longitudinal_dxf(long_for_dxf).encode("utf-8"),
            file_name="perfil_longitudinal_2d_progresiva_cota.dxf",
            mime="application/dxf",
        )

    st.caption("Recomendación: revisar en Google Earth/QGIS/CAD que el eje, curvas y secciones estén en la misma zona y escala antes de usar los perfiles en hidráulica.")

st.info(
    "Uso técnico: esta aplicación entrega geometría preliminar de cauce. Para socavación o transporte de sedimentos debe complementarse con caudales de diseño, rugosidad, pendiente de energía, granulometría, estratigrafía y validación topográfica de terreno."
)
