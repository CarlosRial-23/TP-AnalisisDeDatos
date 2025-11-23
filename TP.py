import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Configuración de visualización
pd.options.display.float_format = '{:.2f}'.format

# ==========================================
# PASO 1: CARGA Y PROCESAMIENTO DE INFLACIÓN
# ==========================================

print("--- 1. Procesando Inflación ---")
# 1. Cargar el archivo de inflación
# Usamos encoding='latin-1' para leer tildes y decimal=',' para los números
df_ipc = pd.read_csv('serie_ipc_divisiones.csv', sep=';', decimal=',', encoding='latin-1')

# 2. Filtrar (Nivel General para GBA y Noreste)
df_inflacion = df_ipc[
    (df_ipc['Codigo'] == '0') & 
    (df_ipc['Region'].isin(['GBA', 'Noreste']))
].copy()

# 3. Preparar columnas de fecha
df_inflacion['ANO4'] = df_inflacion['Periodo'] // 100
df_inflacion['Mes'] = df_inflacion['Periodo'] % 100
df_inflacion['TRIMESTRE'] = (df_inflacion['Mes'] - 1) // 3 + 1

# 4. Agrupar por Trimestre
df_ipc_trim = df_inflacion.groupby(['Region', 'ANO4', 'TRIMESTRE'])['Indice_IPC'].mean().reset_index()

# 5. Asignar Aglomerados
def asignar_aglomerado(region):
    if region == 'GBA':
        return 32  # CABA
    elif region == 'Noreste':
        return 12  # Corrientes
    return None

df_ipc_trim['AGLOMERADO'] = df_ipc_trim['Region'].apply(asignar_aglomerado)

# 6. Calcular Coeficiente (Base: 4to Trimestre 2025)
# Nota: Si tu serie llega hasta otro año, ajusta el 2025 aquí.
base_ipc = df_ipc_trim[
    (df_ipc_trim['ANO4'] == 2025) & 
    (df_ipc_trim['TRIMESTRE'] == 4)
][['Region', 'Indice_IPC']].rename(columns={'Indice_IPC': 'IPC_BASE_2025'})

df_final_ipc = pd.merge(df_ipc_trim, base_ipc, on='Region', how='left')
df_final_ipc['COEFICIENTE'] = df_final_ipc['IPC_BASE_2025'] / df_final_ipc['Indice_IPC']

print("Tabla de coeficientes lista.")


# ==========================================
# PASO 2: CARGA AUTOMÁTICA DE EPH
# ==========================================

ruta_bases = 'C:/Users/CHINO-PC/Desktop/Bases_EPH/' 
cols_posibles = ['ANO4', 'TRIMESTRE', 'AGLOMERADO', 'ESTADO', 'PONDERA', 'PONDII', 'IPCF', 'P21', 'CH04', 'CH06', 'NIVEL_ED']
lista_dfs = []

print(f"\n--- 2. Buscando archivos EPH en: {ruta_bases} ---")

for anio in range(16, 26):
    for trim in range(1, 5):
        nombre_archivo = f"usu_individual_T{trim}{anio}.txt"
        ruta_completa = os.path.join(ruta_bases, nombre_archivo)
        
        if os.path.exists(ruta_completa):
            try:
                # Leer solo encabezado
                header = pd.read_csv(ruta_completa, sep=';', nrows=0)
                cols_a_usar = [c for c in cols_posibles if c in header.columns]
                
                # Cargar datos (con decimal=',')
                df_temp = pd.read_csv(ruta_completa, sep=';', decimal=',', usecols=cols_a_usar, low_memory=False)
                
                # --- CORRECCIÓN DE DUPLICADOS PONDERA ---
                if 'PONDII' in df_temp.columns:
                    # Si existe PONDII, borramos PONDERA (si existe) y renombramos PONDII
                    if 'PONDERA' in df_temp.columns:
                        df_temp = df_temp.drop(columns=['PONDERA'])
                    df_temp = df_temp.rename(columns={'PONDII': 'PONDERA'})
                
                # Filtrar CABA (32) y Corrientes (12)
                df_filtrado = df_temp[df_temp['AGLOMERADO'].isin([32, 12])].copy()
                
                lista_dfs.append(df_filtrado)
                print(f"[OK] {nombre_archivo}: {len(df_filtrado)} filas.")
                
            except Exception as e:
                print(f"[ERROR] {nombre_archivo}: {e}")

if lista_dfs:
    df_eph_total = pd.concat(lista_dfs, ignore_index=True)
    print(f"\n¡CARGA EXITOSA! Total filas: {len(df_eph_total)}")
else:
    print("\n[ALERTA] No se cargaron archivos.")
    exit()


# ==========================================
# PASO 3: CÁLCULOS FINALES (Con Corrección de Ceros)
# ==========================================

print("\n--- 3. Procesando Indicadores ---")

# Unir EPH con IPC
df_completo = pd.merge(
    df_eph_total,
    df_final_ipc[['ANO4', 'TRIMESTRE', 'AGLOMERADO', 'COEFICIENTE']],
    on=['ANO4', 'TRIMESTRE', 'AGLOMERADO'],
    how='left'
)

# --- CORRECCIÓN CRÍTICA: Eliminar períodos sin inflación ---
# Esto evita que aparezcan ingresos en $0 para trimestres viejos donde no hay IPC cargado.
filas_sin_ipc = df_completo['COEFICIENTE'].isna().sum()
if filas_sin_ipc > 0:
    print(f"AVISO: Se eliminaron {filas_sin_ipc} registros (T2/T3 2016) por falta de datos de inflación.")
    df_completo = df_completo.dropna(subset=['COEFICIENTE'])

# Limpiar ingresos inválidos y tipos de datos
df_completo['IPCF'] = pd.to_numeric(df_completo['IPCF'], errors='coerce').replace(-9, np.nan)
df_completo['P21']  = pd.to_numeric(df_completo['P21'], errors='coerce').replace(-9, np.nan)

# Deflactar (Crear columnas REALES)
df_completo['IPCF_REAL'] = df_completo['IPCF'] * df_completo['COEFICIENTE']
df_completo['ING_LABORAL_REAL'] = df_completo['P21'] * df_completo['COEFICIENTE']

# Función de cálculo ponderado
def calcular_indicadores(grupo):
    pob_total = grupo['PONDERA'].sum()
    
    # Tasas Laborales
    pea = grupo[grupo['ESTADO'].isin([1, 2])]['PONDERA'].sum()
    ocupados = grupo[grupo['ESTADO'] == 1]['PONDERA'].sum()
    desocupados = grupo[grupo['ESTADO'] == 2]['PONDERA'].sum()
    
    tasa_actividad = (pea / pob_total * 100) if pob_total > 0 else 0
    tasa_empleo = (ocupados / pob_total * 100) if pob_total > 0 else 0
    tasa_desocupacion = (desocupados / pea * 100) if pea > 0 else 0
    
    # Ingreso Promedio Real (Ponderado)
    sub_ingreso = grupo.dropna(subset=['IPCF_REAL'])
    if sub_ingreso['PONDERA'].sum() > 0:
        ingreso_prom = np.average(sub_ingreso['IPCF_REAL'], weights=sub_ingreso['PONDERA'])
    else:
        ingreso_prom = 0

    return pd.Series({
        'Tasa_Actividad': tasa_actividad,
        'Tasa_Empleo': tasa_empleo,
        'Tasa_Desocupacion': tasa_desocupacion,
        'Ingreso_Promedio_Real': ingreso_prom
    })

# Ejecutar agrupación
resultados = df_completo.groupby(['ANO4', 'TRIMESTRE', 'AGLOMERADO']).apply(calcular_indicadores).reset_index()

# Formato final
nombres_aglo = {32: 'CABA', 12: 'Corrientes'}
resultados['Nombre_Aglomerado'] = resultados['AGLOMERADO'].map(nombres_aglo)

# Ordenar cronológicamente
resultados = resultados.sort_values(by=['ANO4', 'TRIMESTRE'])

print("\n" + "="*60)
print("RESULTADOS FINALES")
print("="*60)
print(resultados[['ANO4', 'TRIMESTRE', 'Nombre_Aglomerado', 'Tasa_Actividad', 'Ingreso_Promedio_Real']].head(6))

# Guardar Resultados Generales
resultados.to_csv('Resultados_TP2.csv', index=False, sep=';', decimal=',')
print("\nArchivo 'Resultados_TP2.csv' guardado exitosamente.")


# ==========================================
# PASO 4: GENERACIÓN DE GRÁFICOS (Objetivo 3)
# ==========================================

print("\n--- Generando Gráficos ---")
# Etiqueta corta para el eje X (Ej: T324)
resultados['Etiqueta_Corta'] = "T" + resultados['TRIMESTRE'].astype(str) + resultados['ANO4'].astype(str).str[-2:]

caba = resultados[resultados['Nombre_Aglomerado'] == 'CABA']
corrientes = resultados[resultados['Nombre_Aglomerado'] == 'Corrientes']

# Gráfico 1: Desocupación
plt.figure(figsize=(12, 6))
plt.plot(caba['Etiqueta_Corta'], caba['Tasa_Desocupacion'], marker='o', label='CABA', color='blue')
plt.plot(corrientes['Etiqueta_Corta'], corrientes['Tasa_Desocupacion'], marker='o', label='Corrientes', color='orange')
plt.title('Evolución de la Tasa de Desocupación')
plt.ylabel('Porcentaje (%)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('Grafico_Desocupacion.png')

# Gráfico 2: Ingresos
plt.figure(figsize=(12, 6))
plt.plot(caba['Etiqueta_Corta'], caba['Ingreso_Promedio_Real'], marker='s', label='CABA', color='green')
plt.plot(corrientes['Etiqueta_Corta'], corrientes['Ingreso_Promedio_Real'], marker='s', label='Corrientes', color='red')
plt.title('Evolución del Ingreso Real Promedio')
plt.ylabel('Pesos ($ constantes)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('Grafico_Ingresos.png')

print("¡Gráficos guardados!")


# ==========================================
# PASO 5: ANÁLISIS POR GÉNERO (Objetivo 2)
# ==========================================

print("\n--- Análisis por Género ---")

resultados_genero = df_completo.groupby(['ANO4', 'TRIMESTRE', 'AGLOMERADO', 'CH04']).apply(calcular_indicadores).reset_index()
resultados_genero['Nombre_Aglomerado'] = resultados_genero['AGLOMERADO'].map({32: 'CABA', 12: 'Corrientes'})
resultados_genero['Sexo_Nombre'] = resultados_genero['CH04'].map({1: 'Varón', 2: 'Mujer'})

resultados_genero.to_csv('Resultados_Genero.csv', index=False, sep=';', decimal=',')
print("Archivo 'Resultados_Genero.csv' guardado.")

# Gráfico de Brecha de Género (Último período)
ultimo_anio = resultados_genero['ANO4'].max()
ultimo_trim = resultados_genero[resultados_genero['ANO4'] == ultimo_anio]['TRIMESTRE'].max()

datos_grafico = resultados_genero[
    (resultados_genero['ANO4'] == ultimo_anio) & 
    (resultados_genero['TRIMESTRE'] == ultimo_trim)
]

datos_grafico['Etiqueta'] = datos_grafico['Nombre_Aglomerado'] + ' - ' + datos_grafico['Sexo_Nombre']

plt.figure(figsize=(10, 6))
barras = plt.bar(datos_grafico['Etiqueta'], datos_grafico['Ingreso_Promedio_Real'], color=['blue', 'lightblue', 'orange', 'navajowhite'])
plt.title(f'Brecha de Ingresos Reales por Género ({ultimo_anio} T{ultimo_trim})')
plt.ylabel('Ingreso Promedio ($)')
plt.grid(axis='y', linestyle='--', alpha=0.5)

for bar in barras:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, height, f'${int(height):,}', ha='center', va='bottom')

plt.savefig('Grafico_Brecha_Genero.png')
print("Gráfico de brecha guardado.")


# ==========================================
# PASO 6: MODELO DE IMPUTACIÓN (Objetivo 4)
# ==========================================

print("\n" + "="*60)
print("MODELO DE IMPUTACIÓN DE INGRESOS (Objetivo 4)")
print("="*60)

# Trabajamos solo con OCUPADOS (Estado 1)
df_ocupados = df_completo[df_completo['ESTADO'] == 1].copy()

# Variables predictoras y objetivo
features = ['CH06', 'NIVEL_ED', 'CH04', 'AGLOMERADO']
target = 'ING_LABORAL_REAL'

# Limpieza
df_model = df_ocupados.dropna(subset=features)

# División: Train (Con ingreso) vs Predict (Sin ingreso o 0)
data_train = df_model[df_model[target] > 0].copy()
data_predict = df_model[(df_model[target].isna()) | (df_model[target] == 0)].copy()

print(f"Casos para entrenar (respondieron): {len(data_train)}")
print(f"Casos a imputar (no respondieron): {len(data_predict)}")

if len(data_train) > 50:
    # Armado del modelo
    X = data_train[features]
    y = data_train[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    modelo = LinearRegression()
    modelo.fit(X_train, y_train)

    # Evaluación
    y_pred = modelo.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\n--- Evaluación ---")
    print(f"R²: {r2:.4f}")
    print(f"Error Medio Absoluto: ${mae:,.2f}")

    # Coeficientes
    print("\n--- Influencia de Variables ---")
    coefs = pd.DataFrame(modelo.coef_, features, columns=['Impacto en $'])
    print(coefs)
    
    # Imputación
    if len(data_predict) > 0:
        ingresos_imputados = modelo.predict(data_predict[features])
        ingresos_imputados = np.maximum(ingresos_imputados, 0) # No permitir negativos
        
        # Guardar en dataframe original
        df_completo.loc[data_predict.index, 'ING_LABORAL_REAL'] = ingresos_imputados
        print(f"\n¡Éxito! Se imputaron ingresos a {len(data_predict)} personas.")
        
        nuevo_promedio = df_completo[df_completo['ESTADO']==1]['ING_LABORAL_REAL'].mean()
        print(f"Nuevo Ingreso Promedio Ocupados: ${nuevo_promedio:,.2f}")
    else:
        print("No había casos vacíos para imputar.")
else:
    print("No hay suficientes datos válidos para entrenar el modelo.")

print("\n--- PROCESO FINALIZADO CON ÉXITO ---")