# =============================================================================
# PROBLEMA 20: PREDICCIÓN DE ÉXITO ACADÉMICO (GRADUACIÓN)
# =============================================================================
# Objetivo: Predecir si un estudiante terminará exitosamente su carrera (1 = sí, 0 = no)
# Tipo de modelo: Regresión Logística (Clasificación binaria) + Curva ROC
#
# Variables predictoras:
#   - promedio_admision      : Promedio con el que ingresó a la universidad (3.0 - 5.0)
#   - ingreso_familiar_smmlv : Ingreso familiar en salarios mínimos (1 - 7)
#   - apoyo_familiar         : Nivel de apoyo y acompañamiento familiar (escala 1 - 5)
#   - motivacion_escala      : Nivel de motivación e interés declarado (escala 1 - 5)
#   - horas_trabajo_semana   : Horas semanales que dedica a trabajar (0 - 48)
#
# Variable objetivo:
#   - graduara : 1 si el estudiante se gradúa, 0 si deserta o no termina
#
# ¿Por qué estas variables?
#   El promedio de admisión refleja la base académica previa. El ingreso familiar
#   determina la estabilidad económica para sostener los estudios. El apoyo
#   familiar y la motivación son factores protectores contra la deserción.
#   Trabajar muchas horas compite directamente con el tiempo de estudio y
#   es uno de los principales predictores de abandono universitario.
#
# Librerías usadas:
#   - numpy, pandas   : Generación y manejo del dataset
#   - scikit-learn    : LogisticRegression, train_test_split, StandardScaler,
#                       classification_report, roc_auc_score, roc_curve
#   - matplotlib      : Curva ROC para evaluar la capacidad discriminativa
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "promedio_admision":      np.random.uniform(3.0, 5.0, n),
    "ingreso_familiar_smmlv": np.random.randint(1, 8, n),
    "apoyo_familiar":         np.random.randint(1, 6, n),
    "motivacion_escala":      np.random.randint(1, 6, n),
    "horas_trabajo_semana":   np.random.randint(0, 48, n),
})
score = (1.5*df["promedio_admision"] + 0.3*df["ingreso_familiar_smmlv"]
         + 0.4*df["apoyo_familiar"] + 0.5*df["motivacion_escala"]
         - 0.05*df["horas_trabajo_semana"] + np.random.normal(0, 0.5, n))
df["graduara"] = (score > score.median()).astype(int)

X = df.drop("graduara", axis=1); y = df["graduara"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
y_prob = model.predict_proba(X_test_s)[:,1]
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test,y_prob):.2f}")
plt.plot([0,1],[0,1],"r--"); plt.legend()
plt.title("ROC - Éxito académico"); plt.tight_layout(); plt.show()