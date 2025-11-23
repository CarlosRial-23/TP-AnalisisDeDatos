import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

print("--- Generando Mapa Político con Provincias (Fuente Oficial) ---")

# 1. CARGAR MAPA DE PROVINCIAS (API Oficial de Argentina)
print("Descargando provincias desde GeoRef (Gobierno Nacional)...")
try:
    # Usamos la API oficial de Datos Argentina (formato GeoJSON)
    url_oficial = "https://apis.datos.gob.ar/georef/api/v2.0/provincias.geojson"
    argentina_provincias = gpd.read_file(url_oficial)
    
    # Si la descarga funcionó, filtramos columnas útiles para que sea más liviano
    argentina_provincias = argentina_provincias[['id', 'nombre', 'geometry']]
    
except Exception as e:
    print(f"Error descargando mapa oficial: {e}")
    print("Intenta revisar tu conexión a internet.")
    exit()

# 2. CARGAR AGLOMERADOS
print("Procesando aglomerados...")
try:
    gdf_aglo = gpd.read_file('aglomerados_eph.json')
    
    # Asignamos proyección POSGAR 2007 (EPSG:5347) si no tiene
    if gdf_aglo.crs is None:
        gdf_aglo.set_crs(epsg=5347, inplace=True)
    
    gdf_aglo['AGLOMERADO'] = gdf_aglo['eph_codagl'].astype(int)
    
except Exception as e:
    print(f"Error cargando JSON local: {e}")
    exit()

# 3. CARGAR RESULTADOS DEL TP
try:
    df_resultados = pd.read_csv('Resultados_TP2.csv', sep=';', decimal=',')
except:
    print("No se encuentra Resultados_TP2.csv. Ejecuta el TP.py primero.")
    exit()

# Filtrar último periodo
ultimo_anio = df_resultados['ANO4'].max()
ultimo_trim = df_resultados[df_resultados['ANO4'] == ultimo_anio]['TRIMESTRE'].max()
df_actual = df_resultados[
    (df_resultados['ANO4'] == ultimo_anio) & 
    (df_resultados['TRIMESTRE'] == ultimo_trim)
].copy()

# 4. UNIR Y CREAR PUNTOS
# Unimos datos
gdf_final = gdf_aglo.merge(df_actual, on='AGLOMERADO', how='inner')
gdf_final = gdf_final[gdf_final.geometry.notna()]

# ALINEACIÓN DE COORDENADAS (Crucial)
# El mapa oficial viene en Lat/Lon (EPSG:4326).
# Tus aglomerados están en Metros (POSGAR). Los convertimos a Lat/Lon para que coincidan.
gdf_final = gdf_final.to_crs(argentina_provincias.crs)

# Convertimos las "formas de ciudad" en "PUNTOS" (Centroides) para hacer burbujas
gdf_puntos = gdf_final.copy()
gdf_puntos['geometry'] = gdf_puntos.geometry.centroid

# 5. GRAFICAR
fig, ax = plt.subplots(figsize=(10, 16)) # Formato vertical

# CAPA 1: Provincias (Fondo)
argentina_provincias.plot(ax=ax, color='#f8f9fa', edgecolor='#adb5bd', linewidth=0.8)

# CAPA 2: Burbujas de Datos
if not gdf_puntos.empty:
    gdf_puntos.plot(
        ax=ax,
        column='Ingreso_Promedio_Real',
        cmap='RdYlGn',      # Rojo a Verde
        legend=True,
        markersize=1000,    # Tamaño grande para ver el color
        alpha=0.9,          # Leve transparencia
        edgecolor='black',
        linewidth=1.5,
        legend_kwds={
            'label': "Ingreso Promedio Real ($)", 
            'orientation': 'horizontal', 
            'shrink': 0.6,
            'pad': 0.02
        }
    )

    # 6. ETIQUETAS
    for idx, row in gdf_puntos.iterrows():
        # Texto: Nombre + Monto (ej: $850k)
        texto = f"{row['Nombre_Aglomerado']}\n${row['Ingreso_Promedio_Real']/1000:.0f}k"
        
        # Movemos la etiqueta según la ciudad para que no tape el punto
        # Si es CABA (32), a la derecha (Mar). Si es Corrientes (12), a la izquierda.
        offset_x = 80 if row['AGLOMERADO'] == 32 else -80
        
        ax.annotate(
            texto,
            xy=(row.geometry.x, row.geometry.y),
            xytext=(offset_x, 0), textcoords="offset points",
            ha='center', va='center', fontsize=11, fontweight='bold',
            arrowprops=dict(arrowstyle="->", color='black', lw=1.5),
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", alpha=0.9)
        )

# Ajustes de zoom y títulos
plt.title(f'Mapa de Ingresos Reales: CABA vs Corrientes\n({ultimo_anio} - Trimestre {ultimo_trim})', fontsize=16)
plt.axis('off')

# Recorte para centrar en la zona de interés (Norte/Centro de Argentina)
# Si quisieras ver el país entero, borra estas dos líneas:
plt.ylim(-42, -21)  # Latitud (corta la Patagonia sur para hacer zoom)
plt.xlim(-70, -53)  # Longitud

plt.tight_layout()
plt.savefig('Mapa_Provincias_Final.png', dpi=300)
plt.show()

print("¡Éxito! Mapa guardado como 'Mapa_Provincias_Final.png'")