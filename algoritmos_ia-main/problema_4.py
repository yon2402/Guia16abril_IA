# =============================================================================
# PROBLEMA 4: DETECCIÓN DE FRAUDE
# =============================================================================
# Objetivo: Clasificar si una transacción bancaria es fraudulenta (1) o legítima (0)
# Tipo de modelo: Regresión Logística con balanceo de clases (SMOTE)
#
# Variables predictoras:
#   - monto_transaccion      : Valor de la transacción (distribución exponencial)
#   - hora_dia               : Hora en que ocurrió la transacción (0 - 23)
#   - distancia_ubicacion_km : Distancia desde la ubicación habitual del cliente
#   - num_transacciones_dia  : Cuántas transacciones hizo ese día (1 - 15)
#   - categoria              : Categoría del comercio (codificada con LabelEncoder)
#
# Variable objetivo:
#   - es_fraude : 1 si es fraude, 0 si es legítima
#
# ¿Por qué estas variables?
#   Las transacciones fraudulentas suelen ocurrir a horas inusuales (madrugada),
#   en ubicaciones lejanas a las habituales, con montos atípicamente altos y
#   en categorías de alto riesgo como electrónica. SMOTE se usa porque los
#   datos de fraude son naturalmente desbalanceados (pocos fraudes reales).
#
# Librerías usadas:
#   - numpy, pandas        : Generación y manejo del dataset
#   - scikit-learn         : LogisticRegression, train_test_split,
#                            StandardScaler, LabelEncoder,
#                            classification_report, confusion_matrix
#   - imbalanced-learn     : SMOTE para balancear clases (pip install imbalanced-learn)
#   - matplotlib, seaborn  : Matriz de confusión
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "monto_transaccion":      np.random.exponential(100, n),
    "hora_dia":               np.random.randint(0, 24, n),
    "distancia_ubicacion_km": np.random.exponential(10, n),
    "num_transacciones_dia":  np.random.randint(1, 15, n),
    "categoria":              np.random.choice(["supermercado","electronica","ropa","restaurante"], n),
})
le = LabelEncoder()
df["categoria_enc"] = le.fit_transform(df["categoria"])
score = (0.005*df["monto_transaccion"] + 0.1*df["num_transacciones_dia"]
         + 0.01*df["distancia_ubicacion_km"] + np.random.normal(0, 0.3, n))
df["es_fraude"] = (score > score.quantile(0.85)).astype(int)

features = ["monto_transaccion","hora_dia","distancia_ubicacion_km","num_transacciones_dia","categoria_enc"]
X = df[features]; y = df["es_fraude"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sm = SMOTE(random_state=42, k_neighbors=min(3, y_train.sum()-1))
X_res, y_res = sm.fit_resample(X_train, y_train)
scaler = StandardScaler()
X_res_s  = scaler.fit_transform(X_res)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_res_s, y_res)
y_pred = model.predict(X_test_s)

print(classification_report(y_test, y_pred))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Matriz de confusión - Fraude")
plt.tight_layout(); plt.show()