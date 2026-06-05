# =============================================================================
# PROBLEMA 14: DETECCIÓN DE ANOMALÍAS EN SENSORES
# =============================================================================
# Objetivo: Detectar si la lectura de un sensor es anómala (1) o normal (0)
# Tipo de modelo: Regresión Logística con class_weight="balanced"
#
# Variables predictoras:
#   - valor_sensor               : Lectura del sensor en la muestra actual
#   - desviacion_media           : Qué tan lejos está del valor histórico promedio
#   - frecuencia_cambios         : Cuántos cambios bruscos hubo en el período
#   - correlacion_otros_sensores : Correlación con sensores vecinos (0 - 1)
#   - hora                       : Hora del día en que se tomó la lectura (0 - 23)
#
# Variable objetivo:
#   - es_anomalia : 1 si la lectura es anómala, 0 si es normal
#
# ¿Por qué estas variables?
#   Las anomalías se manifiestan como valores muy alejados de la media,
#   con alta variabilidad, baja correlación con otros sensores y en horarios
#   atípicos. Se usa class_weight="balanced" porque los datos normales son
#   mucho más frecuentes que los anómalos en sistemas reales.
#
# Librerías usadas:
#   - numpy, pandas  : Generación y manejo del dataset (datos normales + anómalos)
#   - scikit-learn   : LogisticRegression, train_test_split,
#                      StandardScaler, classification_report
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100
normal = int(n*0.85); anom = n - normal
df_n = pd.DataFrame({
    "valor_sensor":               np.random.normal(50, 2, normal),
    "desviacion_media":           np.abs(np.random.normal(0.5, 0.2, normal)),
    "frecuencia_cambios":         np.random.randint(1, 5, normal),
    "correlacion_otros_sensores": np.random.uniform(0.8, 1.0, normal),
    "hora":                       np.random.randint(6, 22, normal),
    "es_anomalia": 0
})
df_a = pd.DataFrame({
    "valor_sensor":               np.random.uniform(150, 300, anom),
    "desviacion_media":           np.random.uniform(10, 20, anom),
    "frecuencia_cambios":         np.random.randint(20, 40, anom),
    "correlacion_otros_sensores": np.random.uniform(0, 0.2, anom),
    "hora":                       np.random.randint(0, 6, anom),
    "es_anomalia": 1
})
df = pd.concat([df_n, df_a], ignore_index=True).sample(frac=1, random_state=42)

X = df.drop("es_anomalia", axis=1); y = df["es_anomalia"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_s, y_train)
print(classification_report(y_test, model.predict(X_test_s)))