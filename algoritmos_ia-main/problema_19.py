# =============================================================================
# PROBLEMA 19: PREDICCIÓN DE RENDIMIENTO LABORAL
# =============================================================================
# Objetivo: Predecir la puntuación de rendimiento anual de un empleado (0 - 100)
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - anos_experiencia      : Años de experiencia laboral del empleado (0 - 20)
#   - num_capacitaciones    : Número de capacitaciones tomadas en el año (0 - 10)
#   - satisfaccion_laboral  : Nivel de satisfacción reportado (escala 1 - 5)
#   - proyectos_completados : Proyectos finalizados exitosamente en el año (0 - 20)
#   - ausentismo_dias       : Días de ausencia injustificada en el año (0 - 20)
#
# Variable objetivo:
#   - puntuacion_rendimiento : Puntaje de evaluación de desempeño (0 - 100)
#
# ¿Por qué estas variables?
#   La experiencia y las capacitaciones acumulan habilidades técnicas.
#   La satisfacción reduce el ausentismo y mejora la productividad.
#   Los proyectos completados miden resultados concretos. El ausentismo
#   tiene impacto negativo directo en la evaluación de desempeño.
#   Se grafica la importancia de cada variable con los coeficientes del modelo.
#
# Librerías usadas:
#   - numpy, pandas        : Generación y manejo del dataset
#   - scikit-learn         : LinearRegression, train_test_split,
#                            StandardScaler, métricas (R², RMSE)
#   - matplotlib, seaborn  : Gráfica de importancia de variables (coeficientes)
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
    "anos_experiencia":      np.random.randint(0, 20, n),
    "num_capacitaciones":    np.random.randint(0, 10, n),
    "satisfaccion_laboral":  np.random.randint(1, 6, n),
    "proyectos_completados": np.random.randint(0, 20, n),
    "ausentismo_dias":       np.random.randint(0, 20, n),
})
df["puntuacion_rendimiento"] = (
    2 * df["anos_experiencia"] +
    4 * df["num_capacitaciones"] +
    8 * df["satisfaccion_laboral"] +
    2 * df["proyectos_completados"] -
    3 * df["ausentismo_dias"] +
    np.random.normal(0, 5, n)
).clip(0, 100)

X = df.drop("puntuacion_rendimiento", axis=1); y = df["puntuacion_rendimiento"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} puntos")

importancias = pd.Series(abs(model.coef_), index=X.columns).sort_values()
importancias.plot(kind="barh")
plt.title("Importancia de variables - Rendimiento laboral")
plt.tight_layout(); plt.show()