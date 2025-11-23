import pandas as pd
import matplotlib.pyplot as plt

# 1. Cargar datos
df = pd.read_csv('Resultados_TP2.csv', sep=';', decimal=',')

# --- CAMBIO CLAVE 1: Crear etiqueta corta "T324" ---
# Fórmula: "T" + Trimestre + Últimos 2 dígitos del año
df['Etiqueta_Corta'] = "T" + df['TRIMESTRE'].astype(str) + df['ANO4'].astype(str).str[-2:]

# Separar por ciudad
caba = df[df['Nombre_Aglomerado'] == 'CABA']
corrientes = df[df['Nombre_Aglomerado'] == 'Corrientes']

# --- GRÁFICO 1: Tasa de Desocupación ---
plt.figure(figsize=(14, 7)) # Un poco más ancho para que entren todas las etiquetas
plt.plot(caba['Etiqueta_Corta'], caba['Tasa_Desocupacion'], marker='o', label='CABA', color='blue', markersize=5)
plt.plot(corrientes['Etiqueta_Corta'], corrientes['Tasa_Desocupacion'], marker='o', label='Corrientes', color='orange', markersize=5)

plt.title('Evolución de la Tasa de Desocupación')
plt.ylabel('Porcentaje (%)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

# --- CAMBIO CLAVE 2: Mostrar TODOS los datos rotados ---
# Al no poner "xticks" manualmente con saltos, matplotlib intentará poner todos
# La rotación ayuda a que no se pisen
plt.xticks(rotation=45) 

plt.tight_layout()
plt.savefig('Grafico_Desocupacion.png')
plt.show()

# --- GRÁFICO 2: Ingreso Real Promedio ---
plt.figure(figsize=(14, 7))
plt.plot(caba['Etiqueta_Corta'], caba['Ingreso_Promedio_Real'], marker='s', label='CABA', color='green', markersize=5)
plt.plot(corrientes['Etiqueta_Corta'], corrientes['Ingreso_Promedio_Real'], marker='s', label='Corrientes', color='red', markersize=5)

plt.title('Evolución del Ingreso Real Promedio (Base T4-2025)')
plt.ylabel('Pesos ($)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

# Eje X con todos los datos rotados
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('Grafico_Ingresos.png')
plt.show()

print("¡Gráficos actualizados con formato corto (ej: T324) y todos los puntos!")