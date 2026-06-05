# =============================================================================
# PROBLEMA 11: PREDICCIÓN DE ENFERMEDADES (DIABETES)
# =============================================================================
# Objetivo: Predecir si un paciente desarrollará diabetes (1 = sí, 0 = no)
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - glucosa_mg_dl    : Nivel de glucosa en sangre en mg/dL (70 - 200)
#   - imc              : Índice de Masa Corporal del paciente (18 - 42)
#   - presion_arterial : Presión arterial diastólica en mmHg (60 - 100)
#   - edad             : Edad del paciente en años (20 - 70)
#   - antecedentes     : 1 si tiene antecedentes familiares de diabetes, 0 si no
#
# Variable objetivo:
#   - tiene_diabetes : 1 si el paciente tiene diabetes, 0 si no
#
# ¿Por qué estas variables?
#   Son los indicadores clínicos más validados en la literatura médica para
#   diabetes tipo 2. Glucosa alta, IMC elevado y presión alta son factores
#   de riesgo directos. La edad y los antecedentes familiares añaden contexto
#   de riesgo genético y biológico al modelo.
#
# Librerías usadas:
#   - numpy, pandas   : Generación y manejo del dataset
#   - scikit-learn    : LogisticRegression, train_test_split,
#                       StandardScaler, classification_report,
#                       roc_auc_score, roc_curve
#   - matplotlib      : Curva ROC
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
    "glucosa_mg_dl":    np.random.uniform(70, 200, n),
    "imc":              np.random.uniform(18, 42, n),
    "presion_arterial": np.random.uniform(60, 100, n),
    "edad":             np.random.randint(20, 70, n),
    "antecedentes":     np.random.randint(0, 2, n),
})
score = (0.04*df["glucosa_mg_dl"] + 0.1*df["imc"] + 0.02*df["presion_arterial"]
         + 0.02*df["edad"] + df["antecedentes"] + np.random.normal(0, 1, n))
df["tiene_diabetes"] = (score > score.median()).astype(int)

X = df.drop("tiene_diabetes", axis=1); y = df["tiene_diabetes"]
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
plt.plot(fpr, tpr); plt.plot([0,1],[0,1],"r--")
plt.title("ROC - Diabetes"); plt.tight_layout(); plt.show()