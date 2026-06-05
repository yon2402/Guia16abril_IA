# =============================================================================
# PROBLEMA 10: PREDICCIÓN DE TRÁFICO
# =============================================================================
# Objetivo: Predecir el número de vehículos por hora en una vía
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - hora_dia    : Hora del día en que se mide el tráfico (0 - 23)
#   - dia_semana  : Día de la semana (1 = lunes ... 7 = domingo)
#   - es_festivo  : 1 si es día festivo, 0 si es día hábil
#   - temperatura : Temperatura ambiente en °C (10 - 35)
#   - lluvia_mm   : Milímetros de lluvia registrados en la hora (distribución exponencial)
#
# Variable objetivo:
#   - num_vehiculos_hora : Número de vehículos que circulan en esa hora
#
# ¿Por qué estas variables?
#   El tráfico sigue patrones cíclicos muy marcados: horas pico (7-9 AM, 5-7 PM),
#   días laborables vs fin de semana, y festivos con tráfico reducido.
#   La lluvia aumenta la congestión y los festivos reducen el flujo vehicular.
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
hora = np.random.randint(0, 24, n)
dia  = np.random.randint(1, 8, n)
df = pd.DataFrame({
    "hora_dia":    hora,
    "dia_semana":  dia,
    "es_festivo":  np.random.choice([0,0,0,1], n),
    "temperatura": np.random.uniform(10, 35, n),
    "lluvia_mm":   np.random.exponential(2, n),
})
pico = np.where(((hora>=7)&(hora<=9)) | ((hora>=17)&(hora<=19)), 1, 0)
df["num_vehiculos_hora"] = (
    3000*pico + 500*(dia<=5) - 200*df["es_festivo"] -
    30*df["lluvia_mm"] + np.random.normal(0, 200, n)
).clip(100, None)

X = df.drop("num_vehiculos_hora", axis=1); y = df["num_vehiculos_hora"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.0f} vehículos")