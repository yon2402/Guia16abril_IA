# =============================================================================
# PROBLEMA 9: ANÁLISIS DE SENTIMIENTO
# =============================================================================
# Objetivo: Clasificar una reseña como positiva, neutra o negativa
# Tipo de modelo: Regresión Logística Multiclase (multinomial)
#
# Variables predictoras:
#   - palabras_positivas  : Conteo de palabras positivas en el texto (ej. "excelente")
#   - palabras_negativas  : Conteo de palabras negativas en el texto (ej. "terrible")
#   - longitud_texto      : Número de caracteres del texto (20 - 300)
#   - signos_exclamacion  : Cantidad de signos de exclamación en el texto
#   - puntuacion_estrella : Puntuación dada por el usuario (1 - 5 estrellas)
#
# Variable objetivo:
#   - sentimiento : "positivo" (4-5 estrellas), "neutro" (3), "negativo" (1-2)
#
# ¿Por qué estas variables?
#   La polaridad de las palabras es la señal más directa del sentimiento.
#   Los signos de exclamación intensifican el tono. La puntuación en estrellas
#   actúa como etiqueta débil que guía la tendencia del dataset.
#   Se usa multinomial porque hay tres clases de salida posibles.
#
# Librerías usadas:
#   - numpy, pandas  : Generación y manejo del dataset
#   - scikit-learn   : LogisticRegression (multi_class="multinomial"),
#                      train_test_split, StandardScaler, classification_report
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100
estrellas = np.random.randint(1, 6, n)
df = pd.DataFrame({
    "palabras_positivas":  np.clip(estrellas*2 + np.random.randint(-2, 3, n), 0, None),
    "palabras_negativas":  np.clip((6-estrellas)*2 + np.random.randint(-2, 3, n), 0, None),
    "longitud_texto":      np.random.randint(20, 300, n),
    "signos_exclamacion":  np.where(estrellas >= 4, np.random.randint(0,6,n), np.random.randint(0,2,n)),
    "puntuacion_estrella": estrellas,
})
df["sentimiento"] = df["puntuacion_estrella"].apply(lambda e: "positivo" if e>=4 else ("neutro" if e==3 else "negativo"))

X = df.drop("sentimiento", axis=1); y = df["sentimiento"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, multi_class="multinomial")
model.fit(X_train_s, y_train)
print(classification_report(y_test, model.predict(X_test_s)))