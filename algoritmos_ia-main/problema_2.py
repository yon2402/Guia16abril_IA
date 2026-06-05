# =============================================================================
# PROBLEMA 2: ABANDONO DE CLIENTES (CHURN)
# =============================================================================
# Objetivo: Predecir si un cliente cancelará su contrato (1 = abandona, 0 = se queda)
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - meses_cliente     : Tiempo como cliente en meses (1 - 60)
#   - num_quejas        : Número de quejas registradas (0 - 8)
#   - llamadas_soporte  : Llamadas al servicio al cliente (0 - 10)
#   - uso_mensual       : Uso promedio del servicio al mes (5 - 100)
#   - tipo_contrato     : Tipo de contrato: "mes" o "anual" (codificado)
#   - cargo_mensual     : Valor del cargo mensual en USD (20 - 80)
#
# Variable objetivo:
#   - abandono : 1 si el cliente abandona, 0 si permanece
#
# ¿Por qué estas variables?
#   Clientes con pocas quejas, contratos anuales y alto uso tienden a quedarse.
#   Muchas llamadas de soporte y quejas frecuentes son señales de insatisfacción.
#   El tipo de contrato afecta la facilidad para cancelar el servicio.
#
# Librerías usadas:
#   - numpy, pandas       : Generación y manejo del dataset
#   - scikit-learn        : LogisticRegression, train_test_split,
#                           StandardScaler, LabelEncoder,
#                           classification_report, roc_auc_score, roc_curve
#   - matplotlib          : Curva ROC para evaluar el modelo
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "meses_cliente":    np.random.randint(1, 60, n),
    "num_quejas":       np.random.randint(0, 8, n),
    "llamadas_soporte": np.random.randint(0, 10, n),
    "uso_mensual":      np.random.uniform(5, 100, n),
    "tipo_contrato":    np.random.choice(["mes", "anual"], n),
    "cargo_mensual":    np.random.uniform(20, 80, n),
})
le = LabelEncoder()
df["tipo_contrato_enc"] = le.fit_transform(df["tipo_contrato"])
score = (-0.03*df["meses_cliente"] + 0.4*df["num_quejas"]
         + 0.3*df["llamadas_soporte"] - 0.02*df["uso_mensual"]
         + 0.5*df["tipo_contrato_enc"] + np.random.normal(0, 0.5, n))
df["abandono"] = (score > score.median()).astype(int)

features = ["meses_cliente","num_quejas","llamadas_soporte","uso_mensual","tipo_contrato_enc","cargo_mensual"]
X = df[features]; y = df["abandono"]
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
plt.plot([0,1],[0,1],"r--")
plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("ROC - Abandono de clientes")
plt.legend(); plt.tight_layout(); plt.show()