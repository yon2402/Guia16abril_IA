# =============================================================================
# PROBLEMA 15: PREDICCIÓN DE CONSUMO ELÉCTRICO
# =============================================================================
# Objetivo: Predecir el consumo eléctrico mensual de un hogar o local en kWh
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - area_m2               : Área del inmueble en metros cuadrados (25 - 250)
#   - num_electrodomesticos : Cantidad de electrodomésticos conectados (1 - 15)
#   - temperatura_promedio  : Temperatura promedio del mes en °C (12 - 35)
#   - num_personas          : Número de personas que habitan el inmueble (1 - 7)
#   - horas_pico_uso        : Horas diarias de uso en horario pico (2 - 12)
#
# Variable objetivo:
#   - consumo_kwh : Consumo eléctrico mensual en kilovatios-hora
#
# ¿Por qué estas variables?
#   El consumo es directamente proporcional al área, la cantidad de
#   electrodomésticos y el número de personas. La temperatura alta
#   aumenta el uso de aire acondicionado. Las horas pico reflejan
#   el momento de mayor carga en la red eléctrica del hogar.
#
# Librerías usadas:
#   - numpy, pandas  : Generación y manejo del dataset
#   - scikit-learn   : LinearRegression, train_test_split,
#                      StandardScaler, métricas (R², RMSE)
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "area_m2":               np.random.uniform(25, 250, n),
    "num_electrodomesticos": np.random.randint(1, 15, n),
    "temperatura_promedio":  np.random.uniform(12, 35, n),
    "num_personas":          np.random.randint(1, 7, n),
    "horas_pico_uso":        np.random.uniform(2, 12, n),
})
df["consumo_kwh"] = (
    1.5 * df["area_m2"] +
    20  * df["num_electrodomesticos"] +
    5   * df["temperatura_promedio"] +
    15  * df["num_personas"] +
    8   * df["horas_pico_uso"] +
    np.random.normal(0, 20, n)
).clip(50, None)

X = df.drop("consumo_kwh", axis=1); y = df["consumo_kwh"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} kWh")
for c, v in zip(X.columns, model.coef_):
    print(f"  {c}: {v:.3f}")