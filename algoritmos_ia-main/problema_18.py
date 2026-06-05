# =============================================================================
# PROBLEMA 18: ANÁLISIS DE REDES SOCIALES (ALCANCE DE PUBLICACIONES)
# =============================================================================
# Objetivo: Predecir el alcance total (número de vistas) de una publicación
# Tipo de modelo: Regresión Lineal
#
# Variables predictoras:
#   - num_seguidores           : Seguidores de la cuenta al momento de publicar
#   - likes_primera_hora       : Likes recibidos en la primera hora (0 - 1000)
#   - comentarios_primera_hora : Comentarios en la primera hora (0 - 100)
#   - hora_publicacion         : Hora del día en que se publicó (0 - 23)
#   - longitud_texto           : Número de caracteres del texto publicado (10 - 500)
#
# Variable objetivo:
#   - alcance_total : Número total de vistas o impresiones de la publicación
#
# ¿Por qué estas variables?
#   El engagement en la primera hora es la señal más fuerte para los algoritmos
#   de redes sociales (determinan si amplificar el contenido). Los seguidores
#   establecen el techo potencial de alcance. La hora y la longitud afectan
#   la probabilidad de interacción inicial.
#
# Librerías usadas:
#   - numpy, pandas  : Generación y manejo del dataset
#   - scikit-learn   : LinearRegression, train_test_split,
#                      StandardScaler, métricas (R², RMSE)
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "num_seguidores":            np.random.randint(100, 100000, n),
    "likes_primera_hora":        np.random.randint(0, 1000, n),
    "comentarios_primera_hora":  np.random.randint(0, 100, n),
    "hora_publicacion":          np.random.randint(0, 24, n),
    "longitud_texto":            np.random.randint(10, 500, n),
})
df["alcance_total"] = (
    0.5  * df["num_seguidores"] +
    100  * df["likes_primera_hora"] +
    150  * df["comentarios_primera_hora"] +
    np.random.normal(0, 5000, n)
).clip(0, None)

X = df.drop("alcance_total", axis=1); y = df["alcance_total"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):,.0f} vistas")