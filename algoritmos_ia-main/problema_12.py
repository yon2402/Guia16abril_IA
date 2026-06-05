# =============================================================================
# PROBLEMA 12: CLASIFICACIÓN DE IMÁGENES
# =============================================================================
# Objetivo: Clasificar imágenes en categorías (ejemplo: "perro" o "gato")
#           usando características extraídas manualmente (sin redes neuronales)
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - brillo_promedio       : Brillo medio de los píxeles de la imagen (80 - 220)
#   - contraste             : Diferencia entre zonas claras y oscuras (15 - 70)
#   - relacion_aspecto      : Ancho / Alto de la imagen (0.8 - 1.5)
#   - num_bordes_detectados : Cantidad de bordes detectados (textura) (300 - 1000)
#   - histograma_hue        : Tono de color dominante en la imagen (5 - 40)
#
# Variable objetivo:
#   - categoria : "perro" o "gato"
#
# ¿Por qué estas variables?
#   Sin usar CNNs, se extraen características visuales básicas como indicadores
#   de forma, textura y color. Imágenes con más bordes y menor brillo tienden
#   a corresponder a una categoría. Es un enfoque de ML clásico sobre visión.
#
# Librerías usadas:
#   - numpy, pandas  : Generación y manejo del dataset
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
df = pd.DataFrame({
    "brillo_promedio":       np.random.uniform(80, 220, n),
    "contraste":             np.random.uniform(15, 70, n),
    "relacion_aspecto":      np.random.uniform(0.8, 1.5, n),
    "num_bordes_detectados": np.random.randint(300, 1000, n),
    "histograma_hue":        np.random.uniform(5, 40, n),
})
df["categoria"] = np.where(
    (df["brillo_promedio"] < 150) & (df["num_bordes_detectados"] > 600), "perro", "gato"
)

X = df.drop("categoria", axis=1); y = df["categoria"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
print(classification_report(y_test, model.predict(X_test_s)))