# =============================================================================
# PROBLEMA 3: PREDICCIÓN DE VENTAS
# =============================================================================
# Objetivo: Predecir el total de ventas mensuales de una empresa (valor numérico)
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - inversion_publicidad : Dinero invertido en publicidad ese mes (100 - 5000)
#   - mes_del_anio         : Mes del año, captura estacionalidad (1 - 12)
#   - descuento_pct        : Porcentaje de descuento aplicado (0 - 30%)
#   - num_vendedores       : Cantidad de vendedores activos ese mes (1 - 10)
#   - precio_promedio      : Precio promedio de los productos vendidos (15 - 40)
#
# Variable objetivo:
#   - ventas_mensuales : Total de ventas en el mes (unidades monetarias)
#
# ¿Por qué estas variables?
#   La inversión en publicidad y el número de vendedores impulsan las ventas.
#   Los descuentos atraen más clientes. El precio alto puede reducir la demanda.
#   El mes captura picos estacionales como diciembre o temporadas especiales.
#
# Librerías usadas:
#   - numpy, pandas    : Generación y manejo del dataset
#   - scikit-learn     : LinearRegression, train_test_split,
#                        StandardScaler, métricas (R², RMSE)
#   - matplotlib       : Gráfica de ventas reales vs predichas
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
    "inversion_publicidad": np.random.uniform(100, 5000, n),
    "mes_del_anio":         np.random.randint(1, 13, n),
    "descuento_pct":        np.random.uniform(0, 30, n),
    "num_vendedores":       np.random.randint(1, 10, n),
    "precio_promedio":      np.random.uniform(15, 40, n),
})
df["ventas_mensuales"] = (
    10  * df["inversion_publicidad"] +
    500 * df["num_vendedores"] +
    200 * df["descuento_pct"] -
    300 * df["precio_promedio"] +
    np.random.normal(0, 3000, n)
).clip(1000, None)

X = df.drop("ventas_mensuales", axis=1); y = df["ventas_mensuales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.0f}")

plt.plot(y_test.values, label="Real", marker="o", linestyle="--", markersize=4)
plt.plot(y_pred, label="Predicho", marker="x", markersize=4)
plt.legend(); plt.title("Ventas: Real vs Predicho")
plt.tight_layout(); plt.show()