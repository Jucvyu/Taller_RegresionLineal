"""Entrena el modelo del ejercicio 2 y lo guarda en modelo_mantenimiento.pkl."""
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.DataFrame({
    "kilometros": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo": [150, 190, 220, 270, 300, 340, 380, 420],
})
X, y = df[["kilometros"]], df["costo"]

modelo = LinearRegression().fit(X, y)
r2 = float(r2_score(y, modelo.predict(X)))

joblib.dump({"modelo": modelo, "r2": r2}, "modelo_mantenimiento.pkl")
print(f"Modelo guardado. R2 = {r2:.4f}")
