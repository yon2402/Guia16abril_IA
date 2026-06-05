# =============================================================================
# PROBLEMA 16: CLASIFICACIÓN DE ESTUDIANTES (APRUEBA / REPRUEBA)
# =============================================================================
# Objetivo: Predecir si un estudiante aprobará (1) o reprobará (0) el semestre
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - horas_estudio_semana       : Horas semanales dedicadas a estudiar (0 - 15)
#   - asistencia_pct             : Porcentaje de clases asistidas (40 - 100%)
#   - promedio_semestre_anterior : Nota promedio del semestre previo (2.0 - 5.0)
#   - trabaja                    : 1 si el estudiante tiene trabajo, 0 si no
#   - num_materias               : Número de materias inscritas ese semestre (3 - 8)
#
# Variable objetivo:
#   - aprueba : 1 si aprueba el semestre, 0 si reprueba
#
# ¿Por qué estas variables?
#   El promedio anterior es el predictor más fuerte (tendencia académica previa).
#   Trabajar reduce el tiempo disponible para estudiar. Muchas materias aumentan
#   la carga académica. La asistencia y las horas de estudio son factores
#   directamente controlables por el estudiante.
#
# Librerías usadas:
#   - numpy, pandas        : Generación y manejo del dataset
#   - scikit-learn         : LogisticRegression, train_test_split,
#                            StandardScaler, classification_report, confusion_matrix
#   - matplotlib, seaborn  : Matriz de confusión
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "horas_estudio_semana":       np.random.uniform(0, 15, n),
    "asistencia_pct":             np.random.uniform(40, 100, n),
    "promedio_semestre_anterior": np.random.uniform(2.0, 5.0, n),
    "trabaja":                    np.random.randint(0, 2, n),
    "num_materias":               np.random.randint(3, 8, n),
})
score = (0.3*df["horas_estudio_semana"] + 0.01*df["asistencia_pct"]
         + 0.5*df["promedio_semestre_anterior"] - 0.5*df["trabaja"]
         - 0.1*df["num_materias"] + np.random.normal(0, 0.5, n))
df["aprueba"] = (score > score.median()).astype(int)

X = df.drop("aprueba", axis=1); y = df["aprueba"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(classification_report(y_test, y_pred))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Aprueba/Reprueba"); plt.tight_layout(); plt.show()