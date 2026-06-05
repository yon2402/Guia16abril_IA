# =============================================================================
# PROBLEMA 7: PREDICCIÓN DE TEMPERATURA
# =============================================================================
# Objetivo: Predecir la temperatura máxima diaria en grados Celsius
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - mes                : Mes del año, captura estacionalidad (1 - 12)
#   - temp_dia_anterior  : Temperatura máxima del día anterior (inercia térmica)
#   - humedad_pct        : Porcentaje de humedad relativa (30 - 90%)
#   - nubosidad_pct      : Cobertura de nubes en porcentaje (0 - 100%)
#   - velocidad_viento   : Velocidad del viento en km/h (0 - 40)
#
# Variable objetivo:
#   - temperatura_maxima_C : Temperatura máxima del día en °C
#
# ¿Por qué estas variables?
#   La temperatura tiene inercia: el día anterior es el mejor predictor individual.
#   El mes captura el ciclo estacional. La humedad, nubosidad y viento son
#   variables meteorológicas directamente causales en el balance térmico diario.
#
# Librerías usadas:
#   - numpy, pandas   : Generación y manejo del dataset
#   - scikit-learn    : LinearRegression, train_test_split,
#                       StandardScaler, métricas (R², RMSE)
#   - matplotlib      : Scatter de temperatura real vs predicha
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
meses = np.random.randint(1, 13, n)
df = pd.DataFrame({
    "mes":               meses,
    "temp_dia_anterior": 15 + 12*np.sin((meses-1)*np.pi/6) + np.random.normal(0, 2, n),
    "humedad_pct":       np.random.uniform(30, 90, n),
    "nubosidad_pct":     np.random.uniform(0, 100, n),
    "velocidad_viento":  np.random.uniform(0, 40, n),
})
df["temperatura_maxima_C"] = (
    df["temp_dia_anterior"] * 0.8 +
    -0.05 * df["humedad_pct"] +
    -0.03 * df["nubosidad_pct"] +
    -0.08 * df["velocidad_viento"] +
    np.random.normal(0, 1.5, n)
)

X = df.drop("temperatura_maxima_C", axis=1); y = df["temperatura_maxima_C"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} °C")
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Real"); plt.ylabel("Predicho")
plt.title("Temperatura: Real vs Predicho")
plt.tight_layout(); plt.show()