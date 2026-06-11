# Generador de secciones transversales desde KMZ/KML - v7

Aplicación Streamlit para generar secciones transversales de cauces a partir de un archivo **KMZ/KML** que contenga:

1. Eje del cauce como línea.
2. Curvas de nivel como líneas con cota detectable o editable.

## Novedades v7

- Control de calidad de secciones transversales.
- Detección de **secciones débiles** cuando:
  - tienen pocos puntos de intersección con curvas de nivel;
  - no permiten estimar la cota del eje;
  - presentan tramos largos sin datos de cota.
- Relleno automático opcional con **secciones intermedias** alrededor de perfiles débiles.
- Identificación del origen de cada sección:
  - `base`: sección solicitada por separación estándar o densificación manual;
  - `relleno_debil`: sección agregada automáticamente para reforzar una zona débil.
- Excel consolidado con nueva hoja `07_Calidad_Relleno`.
- Excel con **dibujo cartesiano de cada sección transversal**, una hoja por sección `XS_001`, `XS_002`, etc.
- Hoja `08_Indice_XS` con vínculos internos a cada dibujo de sección.
- Cada dibujo incluye tabla offset-cota, gráfico XY editable y línea vertical del eje del cauce `X=0`.
- ZIP exportado con CSV `06_calidad_y_relleno_secciones.csv`.

## Funciones principales

- Carga de KMZ/KML.
- Selección manual del eje del cauce.
- Revisión y edición de cotas de curvas de nivel.
- Generación de secciones transversales por:
  - ancho de sección;
  - km inicial y km final;
  - separación estándar;
  - tramo densificado con N perfiles.
- Generación de perfil transversal cartesiano:
  - X = offset desde eje del cauce;
  - Y = cota.
- Perfil longitudinal del eje:
  - estimado desde secciones;
  - por cruces directos eje-curvas.
- Exportación a Excel, CSV, GeoJSON, KMZ y DXF.

## Instalación

```bash
pip install -r requirements.txt
streamlit run app_secciones_kmz.py
```

En Windows también puedes usar:

```text
ejecutar_app_windows.bat
```

## Parámetros principales

- Ancho total de sección transversal.
- Km inicial y km final de generación.
- Separación estándar entre secciones.
- Tramo de densificación entre km inicial y km final.
- Número de perfiles en tramo densificado.
- Activar o desactivar relleno de secciones débiles.
- Número mínimo de puntos por sección.
- Máximo tramo sin dato permitido.
- Exigir o no cota estimada en el eje.
- Número de rellenos intermedios por tramo débil.

## Salidas principales

### Excel consolidado

Archivo: `secciones_y_perfil_longitudinal.xlsx`

Hojas:

- `00_Metodologia`
- `01_Secciones`
- `02_Resumen_XS`
- `03_Perfiles_XS`
- `04_Long_Secciones`
- `05_Long_Eje_Curvas`
- `06_HEC_RAS`
- `07_Calidad_Relleno`
- `08_Indice_XS`
- `XS_001`, `XS_002`, ... una hoja por cada sección, con dibujo cartesiano.
- `09_Grafico_XS_Ref` cuando existan puntos de perfil transversal, como gráfico de referencia.

### Otros formatos

- CSV de puntos de perfil transversal.
- CSV de perfil longitudinal.
- CSV de calidad y relleno de secciones.
- KMZ para Google Earth.
- GeoJSON para QGIS.
- DXF de planta, perfiles transversales y perfil longitudinal.

## Nota técnica

La geometría obtenida desde curvas de nivel es una base preliminar. Para cálculo formal de socavación o transporte de sedimentos se recomienda complementar con topografía de detalle, MDE/LiDAR, granulometría, rugosidad, caudal de diseño y validación en terreno.


## Dibujo de secciones en Excel

La versión v7 genera una hoja individual por sección transversal. Cada hoja contiene:

- datos básicos: sección, progresiva, ancho, origen y calidad;
- tabla de puntos con `offset_m`, `elevacion_m`, estación desde margen izquierdo, coordenadas UTM y coordenadas geográficas;
- gráfico cartesiano editable en Excel con X = offset desde el eje del cauce e Y = cota;
- línea vertical roja en X = 0 para representar el eje del cauce;
- advertencia visual si la sección es débil o no tiene suficientes cruces con curvas de nivel.
