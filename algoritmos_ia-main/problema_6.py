# =============================================================================
# PROBLEMA 6: RECOMENDACIÓN DE PRODUCTOS
# =============================================================================
# Objetivo: Predecir si un cliente comprará un producto recomendado (1 = sí, 0 = no)
# Tipo de modelo: Regresión Logística (Clasificación binaria)
#
# Variables predictoras:
#   - num_compras_categoria : Cuántas veces compró en esa categoría antes (0 - 15)
#   - rating_promedio_dado  : Calificación promedio que da el cliente (1 - 5)
#   - similaridad_usuario   : Similitud con otros compradores del producto (0 - 1)
#   - precio_producto       : Precio del producto recomendado (10 - 300)
#   - compras_totales       : Total de compras históricas del cliente (1 - 80)
#
# Variable objetivo:
#   - comprara : 1 si compra el producto recomendado, 0 si no lo compra
#
# ¿Por qué estas variables?
#   El historial en la categoría revela afinidad. La similaridad con otros
#   usuarios permite filtrado colaborativo. Un precio alto puede desincentivar
#   la compra, y buenos ratings indican un cliente satisfecho y activo.
#
# Librerías usadas:
#   - numpy, pandas   : Generación y manejo del dataset
#   - scikit-learn    : LogisticRegression, train_test_split,
#                       StandardScaler, classification_report, roc_auc_score
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "num_compras_categoria": np.random.randint(0, 15, n),
    "rating_promedio_dado":  np.random.uniform(1, 5, n),
    "similaridad_usuario":   np.random.uniform(0, 1, n),
    "precio_producto":       np.random.uniform(10, 300, n),
    "compras_totales":       np.random.randint(1, 80, n),
})
score = (0.3*df["num_compras_categoria"] + 0.5*df["rating_promedio_dado"]
         + 2*df["similaridad_usuario"] - 0.005*df["precio_producto"]
         + 0.02*df["compras_totales"] + np.random.normal(0, 0.5, n))
df["comprara"] = (score > score.median()).astype(int)

X = df.drop("comprara", axis=1); y = df["comprara"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test_s)[:,1]):.4f}")