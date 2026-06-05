# =============================================================================
# PROBLEMA 13: PREDICCIÓN DE PRECIOS DE VIVIENDA
# =============================================================================
# Objetivo: Predecir el precio de venta de una vivienda en pesos colombianos (COP)
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - area_m2             : Área construida de la vivienda en m² (30 - 250)
#   - estrato             : Estrato socioeconómico del barrio (1 - 6)
#   - num_habitaciones    : Número de habitaciones (1 - 5)
#   - anos_antiguedad     : Años desde la construcción del inmueble (0 - 40)
#   - distancia_centro_km : Distancia al centro de la ciudad en km (1 - 25)
#
# Variable objetivo:
#   - precio_COP : Precio de venta en pesos colombianos
#
# ¿Por qué estas variables?
#   Son los determinantes clásicos del valor inmobiliario. Mayor área y
#   estrato más alto incrementan el precio. La antigüedad y la distancia
#   al centro lo reducen. El número de habitaciones refleja la capacidad
#   del inmueble y tiene impacto positivo en el valor comercial.
#
# Librerías usadas:
#   - numpy, pandas        : Generación y manejo del dataset
#   - scikit-learn         : LinearRegression, train_test_split,
#                            StandardScaler, métricas (R², RMSE)
#   - matplotlib, seaborn  : Scatter de precios reales vs predichos
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "area_m2":             np.random.uniform(30, 250, n),
    "estrato":             np.random.randint(1, 7, n),
    "num_habitaciones":    np.random.randint(1, 6, n),
    "anos_antiguedad":     np.random.randint(0, 40, n),
    "distancia_centro_km": np.random.uniform(1, 25, n),
})
df["precio_COP"] = (
    2_500_000 * df["area_m2"] +
    40_000_000 * df["estrato"] +
    15_000_000 * df["num_habitaciones"] -
    2_000_000  * df["anos_antiguedad"] -
    5_000_000  * df["distancia_centro_km"] +
    np.random.normal(0, 20_000_000, n)
).clip(50_000_000, None)

X = df.drop("precio_COP", axis=1); y = df["precio_COP"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y_test, y_pred)):,.0f} COP")
plt.scatter(y_test/1e6, y_pred/1e6, alpha=0.7)
plt.plot([y.min()/1e6, y.max()/1e6],[y.min()/1e6, y.max()/1e6],"r--")
plt.xlabel("Real (M COP)"); plt.ylabel("Predicho (M COP)")
plt.title("Precios de vivienda"); plt.tight_layout(); plt.show()