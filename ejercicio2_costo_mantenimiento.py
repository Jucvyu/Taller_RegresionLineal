
# EJERCICIO 2. Predicción del costo de mantenimiento de un vehículo
# Estimar el costo de mantenimiento según los kilómetros recorridos.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Identificar las variables
# X: Kilómetros recorridos (miles).
# Y: Costo de mantenimiento (miles de COP).

# 2. Crear el DataFrame con Pandas
# Valores expresados en miles.
datos = {
    "kilometros": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo": [150, 190, 220, 270, 300, 340, 380, 420]
}
df = pd.DataFrame(datos)
print("DATOS DE LOS VEHÍCULOS")
print(df)

X = df[["kilometros"]]  # Entrada
y = df["costo"]         # Predicción

# 3. Graficar la relación entre kilómetros y costos
plt.scatter(X["kilometros"], y)
plt.xlabel("Kilómetros recorridos (miles)")
plt.ylabel("Costo de mantenimiento (miles COP)")
plt.title("Relación entre kilometraje y costo")
plt.grid()
plt.show()

# 4. Entrenar el modelo de regresión lineal
modelo = LinearRegression()
modelo.fit(X, y)

# 5. Obtener la ecuación de la recta
m = modelo.coef_[0]
b = modelo.intercept_
print("\nRESULTADOS DEL ENTRENAMIENTO")
print("Pendiente (m):", round(m, 2))
print("Intercepto (b):", round(b, 2))
print(f"Ecuación: Ŷ = {b:.2f} + {m:.2f}X")

# 6. Calcular el coeficiente R²
y_predicho = modelo.predict(X)
r2 = r2_score(y, y_predicho)
print("\nEVALUACIÓN")
print("R²:", round(r2, 4))

# 7. Predecir el costo para 100.000 km
nuevo_dato = pd.DataFrame({"kilometros": [80]})
prediccion = modelo.predict(nuevo_dato)
print("\nPREDICCIÓN")
print("Costo estimado para 100.000 km:", round(prediccion[0], 2), "miles de COP")
print(f"Es decir, aproximadamente ${prediccion[0] * 1000:,.0f} pesos")

# Gráfica final
plt.scatter(X["kilometros"], y, label="Datos reales")
plt.plot(X["kilometros"], y_predicho, color="red", label="Línea de regresión")
plt.scatter(100, prediccion[0], color="green", marker="*", s=200, label="Predicción 100.000 km")
plt.xlabel("Kilómetros recorridos (miles)")
plt.ylabel("Costo de mantenimiento (miles COP)")
plt.title("Regresión lineal: kilometraje y costo de mantenimiento")
plt.legend()
plt.grid()
plt.show()

# PREGUNTA DE ANÁLISIS
# ¿Cómo influye el kilometraje en los costos de mantenimiento?
print("\nANÁLISIS")
print(f"A mayor kilometraje, mayor costo. Por cada 1.000 km adicionales el costo")
print(f"sube cerca de {m:.2f} mil pesos (unos ${m * 1000:,.0f}). Con un R² de {r2:.4f}")
print("el kilometraje es un muy buen indicador del costo de mantenimiento.")