# =============================================================================
# PROBLEMA 8: CLASIFICACIÓN DE CORREOS (SPAM)
# =============================================================================
# Objetivo: Detectar si un correo electrónico es spam (1) o legítimo (0)
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - num_palabras_spam  : Cantidad de palabras típicas de spam en el cuerpo (0 - 20)
#   - num_enlaces        : Número de enlaces o URLs en el correo (0 - 15)
#   - longitud_asunto    : Longitud en caracteres del asunto del correo (10 - 100)
#   - remitente_conocido : 1 si el remitente está en contactos, 0 si es desconocido
#   - mayusculas_pct     : Porcentaje del texto escrito en mayúsculas (0 - 60%)
#
# Variable objetivo:
#   - es_spam : 1 si es spam, 0 si es correo legítimo
#
# ¿Por qué estas variables?
#   Los filtros de spam tradicionales se basan en estas características léxicas.
#   Palabras como "gratis", "ganaste", "oferta" son señales claras. Los correos
#   con muchos enlaces y remitentes desconocidos son sospechosos. El abuso de
#   mayúsculas es una técnica común en mensajes no deseados.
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
    "num_palabras_spam":  np.random.randint(0, 20, n),
    "num_enlaces":        np.random.randint(0, 15, n),
    "longitud_asunto":    np.random.randint(10, 100, n),
    "remitente_conocido": np.random.randint(0, 2, n),
    "mayusculas_pct":     np.random.uniform(0, 60, n),
})
score = (0.5*df["num_palabras_spam"] + 0.3*df["num_enlaces"]
         + 0.2*df["mayusculas_pct"] - 3*df["remitente_conocido"]
         + np.random.normal(0, 1, n))
df["es_spam"] = (score > score.median()).astype(int)

X = df.drop("es_spam", axis=1); y = df["es_spam"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(classification_report(y_test, y_pred))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Purples")
plt.title("Matriz de confusión - Spam")
plt.tight_layout(); plt.show()