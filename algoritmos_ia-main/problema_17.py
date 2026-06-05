# =============================================================================
# PROBLEMA 17: PREDICCIÓN DE DEMANDA DE PRODUCTO
# =============================================================================
# Objetivo: Predecir cuántas unidades de un producto se venderán en la semana
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - precio_unitario    : Precio de venta del producto (15 - 80)
#   - hay_promocion      : 1 si hay promoción activa, 0 si no la hay
#   - semana_del_anio    : Semana del año para capturar estacionalidad (1 - 52)
#   - stock_disponible   : Unidades disponibles en inventario (50 - 600)
#   - precio_competencia : Precio del producto equivalente en la competencia
#
# Variable objetivo:
#   - unidades_demandadas : Cantidad de unidades vendidas en la semana
#
# ¿Por qué estas variables?
#   La demanda sube cuando hay promociones y cuando la competencia cobra más.
#   Un precio propio alto reduce la demanda (elasticidad precio). El stock
#   limita cuánto se puede vender. La semana captura picos de temporada
#   como navidad, vacaciones o días especiales de descuento.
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
    "precio_unitario":    np.random.uniform(15, 80, n),
    "hay_promocion":      np.random.randint(0, 2, n),
    "semana_del_anio":    np.random.randint(1, 53, n),
    "stock_disponible":   np.random.randint(50, 600, n),
    "precio_competencia": np.random.uniform(15, 80, n),
})
df["unidades_demandadas"] = (
    500 - 5*df["precio_unitario"] +
    200*df["hay_promocion"] +
    3*df["precio_competencia"] +
    np.random.normal(0, 30, n)
).clip(10, None)

X = df.drop("unidades_demandadas", axis=1); y = df["unidades_demandadas"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.1f} unidades")