"""API del Ejercicio 2: predicción del costo de mantenimiento de un vehículo.

- POST /mantenimiento : recibe los kilómetros (en miles) y calcula la predicción.
- GET  /mantenimiento : devuelve la última predicción calculada.
Swagger UI disponible en la raíz ("/").
"""
import os

import pandas as pd
from flask import Flask
from flask_restx import Api, Resource, fields
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---- Modelo (mismos datos del ejercicio 2) ----
df = pd.DataFrame({
    "kilometros": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo": [150, 190, 220, 270, 300, 340, 380, 420],
})
modelo = LinearRegression().fit(df[["kilometros"]], df["costo"])
R2 = float(r2_score(df["costo"], modelo.predict(df[["kilometros"]])))

# Última predicción (en memoria)
ultima = {"prediccion": None}

# ---- API + Swagger ----
app = Flask(__name__)
api = Api(
    app,
    version="1.0",
    title="Predicción de costo de mantenimiento",
    description="Regresión lineal: kilómetros recorridos (miles) -> costo de "
                "mantenimiento (miles de COP).",
    doc="/",
)
ns = api.namespace("mantenimiento", description="Predicción de mantenimiento")

entrada = ns.model("Kilometros", {
    "kilometros": fields.Float(
        required=True, description="Kilómetros recorridos, en miles", example=100),
})

salida = ns.model("Prediccion", {
    "kilometros": fields.Float(description="Kilómetros (miles) usados"),
    "costo_estimado_miles_cop": fields.Float(description="Costo estimado en miles de COP"),
    "costo_estimado_cop": fields.Float(description="Costo estimado en pesos"),
    "r2": fields.Float(description="R² del modelo"),
})


def construir(km: float) -> dict:
    pred = float(modelo.predict(pd.DataFrame({"kilometros": [km]}))[0])
    return {
        "kilometros": km,
        "costo_estimado_miles_cop": round(pred, 2),
        "costo_estimado_cop": round(pred * 1000, 0),
        "r2": round(R2, 4),
    }


@ns.route("")
class Mantenimiento(Resource):
    @ns.doc("obtener_prediccion")
    @ns.response(200, "Última predicción", salida)
    @ns.response(404, "Aún no se ha enviado ningún kilometraje")
    def get(self):
        """Obtiene la última predicción de mantenimiento."""
        if ultima["prediccion"] is None:
            api.abort(404, "Aún no hay predicción. Envíe los kilómetros con POST.")
        return ultima["prediccion"]

    @ns.doc("crear_prediccion")
    @ns.expect(entrada, validate=True)
    @ns.response(201, "Predicción calculada", salida)
    @ns.response(400, "Kilómetros inválidos")
    def post(self):
        """Envía los kilómetros (miles) y calcula la predicción."""
        km = api.payload["kilometros"]
        if km < 0:
            api.abort(400, "Los kilómetros no pueden ser negativos.")
        ultima["prediccion"] = construir(km)
        return ultima["prediccion"], 201


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
