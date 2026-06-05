# =============================================================================
# PROBLEMA 5: SEGMENTACIÓN DE CLIENTES
# =============================================================================
# Objetivo: Agrupar clientes según su comportamiento de compra (sin etiqueta previa)
# Tipo de modelo: K-Means Clustering (aprendizaje no supervisado)
#
# Variables (todas son predictoras, no hay variable objetivo explícita):
#   - frecuencia_compras       : Cuántas veces compra en el período (1 - 60)
#   - monto_promedio           : Ticket promedio por compra (50 - 10000)
#   - dias_ultima_compra       : Días desde la última compra (1 - 180)
#   - num_categorias_compradas : Diversidad de categorías compradas (1 - 10)
#   - total_anual              : Gasto total en el año (500 - 50000)
#
# Variable objetivo:
#   - cluster : Grupo asignado por el algoritmo (0, 1, 2, 3...)
#
# ¿Por qué estas variables?
#   Siguen el modelo RFM (Recency, Frequency, Monetary) ampliamente usado
#   en marketing. Permiten identificar: clientes VIP (frecuentes y alto gasto),
#   clientes dormidos (muchos días sin comprar), clientes ocasionales, etc.
#   El método del codo ayuda a elegir el número óptimo de grupos (k).
#
# Librerías usadas:
#   - numpy, pandas       : Generación y manejo del dataset
#   - scikit-learn        : KMeans, StandardScaler, silhouette_score
#   - matplotlib, seaborn : Método del codo y scatter de clusters
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "frecuencia_compras":        np.random.randint(1, 60, n),
    "monto_promedio":            np.random.uniform(50, 10000, n),
    "dias_ultima_compra":        np.random.randint(1, 180, n),
    "num_categorias_compradas":  np.random.randint(1, 10, n),
    "total_anual":               np.random.uniform(500, 50000, n),
})
scaler = StandardScaler()
X_s = scaler.fit_transform(df)

inercias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_s).inertia_ for k in range(2, 9)]
plt.figure(figsize=(6,3))
plt.plot(range(2,9), inercias, "bo-")
plt.xlabel("k"); plt.ylabel("Inercia")
plt.title("Método del codo"); plt.tight_layout(); plt.show()

k = 4
model = KMeans(n_clusters=k, random_state=42, n_init=10)
df["cluster"] = model.fit_predict(X_s)
print(f"Silhouette: {silhouette_score(X_s, df['cluster']):.4f}")
print(df.groupby("cluster").mean().round(1))

sns.scatterplot(data=df, x="frecuencia_compras", y="total_anual", hue="cluster", palette="tab10")
plt.title("Segmentación de clientes")
plt.tight_layout(); plt.show()