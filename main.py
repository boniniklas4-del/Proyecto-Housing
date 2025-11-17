import os
import sys
import pandas as pd
import numpy as np

# matplotlib headless (no abrir ventanas)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report

# -----------------------------
# 0) AJUSTES: credenciales Kaggle
# -----------------------------
# Opción A: establecer variables de entorno aquí (temporal, para el script)
# os.environ["KAGGLE_USERNAME"] = "TU_USUARIO"
# os.environ["KAGGLE_KEY"] = "TU_API_KEY"

# Opción B (recomendada): colocar kaggle.json en C:\Users\<tu_usuario>\.kaggle\kaggle.json
# Si ya lo hiciste, no necesitas cambiar nada aquí.

# -----------------------------
# 1) DESCARGAR dataset (si no existe)
# -----------------------------
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

csv_path_candidates = [
    os.path.join(DATA_DIR, "housing.csv"),
    os.path.join(DATA_DIR, "housing.csv".lower()),
    "housing.csv"
]

def find_csv():
    for p in csv_path_candidates:
        if os.path.exists(p):
            return p
    return None

csv_found = find_csv()
if csv_found:
    print(f"Archivo CSV ya presente: {csv_found}")
else:
    print("Intentando descargar dataset desde Kaggle (camnugent/california-housing-prices)...")
    # intenta instalar kaggle CLI si no existe
    try:
        import kaggle  # noqa: F401
    except Exception:
        print("kaggle no está instalado. Instalando kaggle...")
        os.system(f"{sys.executable} -m pip install kaggle --quiet")
    # ejecutar descarga (requiere API token o kaggle.json en .kaggle)
    cmd = "kaggle datasets download -d camnugent/california-housing-prices -p {} --unzip".format(DATA_DIR)
    code = os.system(cmd)
    if code != 0:
        print("La descarga via kaggle CLI falló (revisa credenciales). Asegúrate de tener kaggle.json en ~/.kaggle/ o setear KAGGLE_USERNAME/Y_KEY.")
    else:
        # buscar archivo descomprimido
        csv_found = find_csv()
        if csv_found:
            print("Descargado y encontrado:", csv_found)
        else:
            print("Descarga hecha pero no encontré housing.csv en 'data/'. Revisa el contenido de la carpeta data/")

# -----------------------------
# 2) CARGAR CSV (seguro)
# -----------------------------
csv_found = find_csv()
if not csv_found:
    raise FileNotFoundError("No encontré 'housing.csv' en data/. Coloca el CSV en data/housing.csv o pon tu kaggle.json y ejecuta de nuevo.")

print("Cargando CSV:", csv_found)
df = pd.read_csv(csv_found, low_memory=False)
print("Dimensiones:", df.shape)
print(df.columns.tolist())

# -----------------------------
# 3) ESTADÍSTICA DESCRIPTIVA
# -----------------------------
desc = df.describe(include='all')
print("\n--- Estadística descriptiva (numérica) ---")
print(desc)

# guardar estadísticas resumidas
desc.to_csv(os.path.join(DATA_DIR, "estadistica_descriptiva.csv"))

# -----------------------------
# 4) VARIABLES: seleccionar candidatas
# -----------------------------
# Columnas estándar del dataset: ['longitude','latitude','housing_median_age',
# 'total_rooms','total_bedrooms','population','households','median_income','median_house_value']
# Validar que existan
expected_cols = ["longitude","latitude","housing_median_age","total_rooms",
                 "total_bedrooms","population","households","median_income","median_house_value"]

# comprobar y usar las columnas que estén presentes
available = [c for c in expected_cols if c in df.columns]
print("\nColumnas disponibles para modeling:", available)

# definir variables candidatas (necesitamos 6)
# si todas las esperadas están, tomamos las primeras 6 predictoras; si no, adaptamos
predictors = [c for c in available if c != "median_house_value"]
if len(predictors) >= 6:
    candidates = predictors[:6]
else:
    # si no hay 6, tomar todas excepto la target
    candidates = predictors

print("Variables candidatas (>=4 esperadas):", candidates)

# target
target = "median_house_value"
if target not in df.columns:
    raise KeyError("No encontré la columna de salida 'median_house_value' en el CSV. Asegúrate de usar el dataset correcto.")

# -----------------------------
# 5) LIMPIEZA BÁSICA
# -----------------------------
# eliminar filas con NA en las columnas que usaremos
df_model = df[candidates + [target]].copy()
df_model = df_model.dropna()
print("\nDimensiones tras dropna en candidatas:", df_model.shape)

# conversión a numérico si fuera necesario
for c in df_model.columns:
    df_model[c] = pd.to_numeric(df_model[c], errors="coerce")
df_model = df_model.dropna()
print("Dimensiones tras forzar numéricos:", df_model.shape)

# -----------------------------
# 6) CORRELACIÓN: elegir las 2 mejores variables
# -----------------------------
corr_with_target = df_model.corr()[target].abs().sort_values(ascending=False)
print("\nCorrelación absoluta con target:")
print(corr_with_target)

# tomar las 2 mejores predictoras (excluyendo target)
top2 = corr_with_target.drop(target).index.tolist()[:2]
print("\nTop 2 variables seleccionadas:", top2)

# guardar mapa de calor (correlaciones)
plt.figure(figsize=(8,6))
sns.heatmap(df_model.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Matriz de correlación (candidatas + target)")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "heatmap_correlacion.png"))
plt.close()

# -----------------------------
# 7) GRAFICOS DE DISPERSION (guardar png, no mostrar)
# -----------------------------
for col in candidates:
    plt.figure(figsize=(6,4))
    plt.scatter(df_model[col].sample(n=min(5000, len(df_model))), df_model[target].sample(n=min(5000, len(df_model))), s=5, alpha=0.6)
    plt.xlabel(col)
    plt.ylabel(target)
    plt.title(f"{col} vs {target}")
    plt.tight_layout()
    fname = os.path.join(DATA_DIR, f"dispersion_{col}.png")
    plt.savefig(fname)
    plt.close()

print("Gráficos de dispersión guardados en", DATA_DIR)

# -----------------------------
# 8) PREPARAR DATOS PARA MODELOS
# -----------------------------
# X (usamos las 6 candidatas para modelos múltiples), X_top2 para regresión simple
X = df_model[candidates]
X_top2 = df_model[top2] if len(top2) >= 2 else df_model[candidates[:2]]
y = df_model[target]

# normalizar para métodos basados en distancia
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_top2_scaled = scaler.fit_transform(X_top2)

# dividir train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
X2_train, X2_test, y2_train, y2_test = train_test_split(X_top2_scaled, y, test_size=0.25, random_state=42)

# -----------------------------
# 9) REGRESION LINEAL SIMPLE (usar la mejor de top2 si existe)
# -----------------------------
print("\n=== REGRESIÓN LINEAL SIMPLE ===")
if len(top2) >= 1:
    # tomar la variable con mayor correlación
    best1 = top2[0]
    X1 = df_model[[best1]].values
    X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y, test_size=0.25, random_state=42)
    lr = LinearRegression().fit(X1_train, y1_train)
    y1_pred = lr.predict(X1_test)
    print("Variable utilizada:", best1)
    print("Coeficiente:", lr.coef_)
    print("Intercepto:", lr.intercept_)
    print("MSE:", mean_squared_error(y1_test, y1_pred))
    print("R2:", r2_score(y1_test, y1_pred))
else:
    print("No hay suficiente variable para regresión simple.")

# -----------------------------
# 10) REGRESIÓN LINEAL MÚLTIPLE (usar las 6 candidatas)
# -----------------------------
print("\n=== REGRESIÓN LINEAL MÚLTIPLE ===")
lm = LinearRegression().fit(X_train, y_train)
y_lm_pred = lm.predict(X_test)
print("Coeficientes:", lm.coef_)
print("Intercepto:", lm.intercept_)
print("MSE:", mean_squared_error(y_test, y_lm_pred))
print("R2:", r2_score(y_test, y_lm_pred))

# -----------------------------
# 11) REGRESION LOGÍSTICA
# convertir a binaria: precio alto = 1 (encima de mediana)
# -----------------------------
print("\n=== REGRESIÓN LOGÍSTICA (clasificar precio alto/bajo) ===")
median_price = y.median()
y_class = (y > median_price).astype(int)

# usar X (candidatas) escaladas
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_scaled, y_class, test_size=0.25, random_state=42)
logr = LogisticRegression(max_iter=500).fit(Xc_train, yc_train)
y_log_pred = logr.predict(Xc_test)
print("Accuracy:", accuracy_score(yc_test, y_log_pred))
print("Classification report:\n", classification_report(yc_test, y_log_pred))

# -----------------------------
# 12) KNN (Regresión)
# -----------------------------
print("\n=== KNN REGRESIÓN (k=5) ===")
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
y_knn_pred = knn.predict(X_test)
print("MSE KNN:", mean_squared_error(y_test, y_knn_pred))
print("R2 KNN:", r2_score(y_test, y_knn_pred))

# -----------------------------
# 13) CLUSTERING (KMeans) con las 2 mejores variables (si existen)
# -----------------------------
print("\n=== K-MEANS CLUSTERING ===")
if len(top2) >= 2:
    cluster_data = df_model[top2].copy()
    # normalizar
    csc = StandardScaler()
    cluster_scaled = csc.fit_transform(cluster_data)
    kmeans = KMeans(n_clusters=4, random_state=42)
    clusters = kmeans.fit_predict(cluster_scaled)
    cluster_df = df_model.loc[cluster_data.index].copy()
    cluster_df["cluster"] = clusters
    cluster_df.to_csv(os.path.join(DATA_DIR, "clusters.csv"), index=False)
    print("Clusters guardados en data/clusters.csv")
    # guardar gráfico de clusters
    plt.figure(figsize=(7,6))
    plt.scatter(cluster_scaled[:,0], cluster_scaled[:,1], c=clusters, s=6, cmap='tab10')
    plt.xlabel(top2[0])
    plt.ylabel(top2[1])
    plt.title("Clusters (KMeans)")
    plt.tight_layout()
    plt.savefig(os.path.join(DATA_DIR, "kmeans_top2.png"))
    plt.close()
    print("Centroides:\n", kmeans.cluster_centers_)
else:
    print("No hay suficientes variables top2 para clustering 2D.")

# -----------------------------
# 14) GUARDAR PREDICCIONES (ejemplo regresión múltiple)
# -----------------------------
predictions_df = pd.DataFrame({
    "y_true": y_test,
    "y_pred_lm": y_lm_pred,
    "y_pred_knn": y_knn_pred
})
predictions_df.to_csv(os.path.join(DATA_DIR, "predictions_sample.csv"), index=False)
print("Predicciones guardadas en data/predictions_sample.csv")

# -----------------------------
# 15) CONCLUSIONES BÁSICAS (impresas)
# -----------------------------
print("\n=== CONCLUSIONES (resumen rápido) ===")
corr_sorted = corr_with_target.sort_values(ascending=False)
print("Variables ordenadas por correlación con target (abs):")
print(corr_sorted)

print("""
- Se seleccionaron {} variables candidatas.
- Las 2 variables más correlacionadas con 'median_house_value' son: {}
- Regresión múltiple (con las {} variables) obtuvo R2 = {:.4f}
- KNN (k=5) y regresión múltiple permiten comparar desempeño (MSE y R2 guardados en consola).
- La regresión logística puede separar precios alto/bajo con la exactitud mostrada arriba.
""".format(len(candidates), top2, len(candidates), r2_score(y_test, y_lm_pred)))

print("\nFIN DEL SCRIPT. Todas las gráficas y archivos están en la carpeta 'data/'.")

# =============================================================
# FIN
# =============================================================
