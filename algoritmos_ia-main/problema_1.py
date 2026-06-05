# =============================================================================
# PROBLEMA 1: PREDICCIÓN DE NOTAS
# =============================================================================
# Objetivo: Predecir la nota final de un estudiante (valor numérico 1.0 - 5.0)
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - horas_estudio       : Horas diarias dedicadas a estudiar (1 - 10)
#   - asistencia_pct      : Porcentaje de clases a las que asiste (50 - 100%)
#   - promedio_tareas     : Promedio de calificaciones en tareas (2.0 - 5.0)
#   - horas_sueno         : Horas de sueño por noche (4 - 9)
#   - participacion_clase : Nivel de participación en clase (escala 1 - 5)
#
# Variable objetivo:
#   - nota_final : Nota final del estudiante (1.0 - 5.0)
#
# ¿Por qué estas variables?
#   Tienen correlación directa y comprobada con el rendimiento académico.
#   Más horas de estudio y mayor asistencia incrementan la exposición al
#   contenido. El promedio de tareas refleja constancia. El sueño afecta
#   la concentración y la participación indica compromiso activo.
#
# Librerías usadas:
#   - numpy, pandas       : Generación y manejo del dataset
#   - scikit-learn        : LinearRegression, train_test_split,
#                           StandardScaler, métricas (R², RMSE)
#   - matplotlib, seaborn : Visualización real vs predicho
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "horas_estudio":       np.random.uniform(1, 10, n),
    "asistencia_pct":      np.random.uniform(50, 100, n),
    "promedio_tareas":     np.random.uniform(2.0, 5.0, n),
    "horas_sueno":         np.random.uniform(4, 9, n),
    "participacion_clase": np.random.randint(1, 6, n),
})
df["nota_final"] = (
    0.35 * df["horas_estudio"] +
    0.02 * df["asistencia_pct"] +
    0.40 * df["promedio_tareas"] +
    0.10 * df["horas_sueno"] +
    0.15 * df["participacion_clase"] +
    np.random.normal(0, 0.3, n)
).clip(1.0, 5.0)

X = df.drop("nota_final", axis=1)
y = df["nota_final"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
for col, coef in zip(X.columns, model.coef_):
    print(f"  {col}: {coef:.4f}")

plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Real"); plt.ylabel("Predicho")
plt.title("Notas: Real vs Predicho")
plt.tight_layout(); plt.show()