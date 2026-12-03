"""modelo.py: vuestro modelo (Aprendizaje Automático y Deep Learning).

Se sube junto a un único archivo de modelo (.joblib, .pkl o .onnx). Para cambiar de modelo,
subid otro archivo: sustituye al anterior.

ENTRA  df: el dataset DATASET que sale de vuestra ETL, con label "?" (el modelo no ve la etiqueta).
SALE   predecir() devuelve una etiqueta por dibujo: {drawing_id: "3"} o una Series indexada por
       drawing_id. Las etiquetas son el texto "0" a "9", "+", "-", "*" o "/", no el índice de la clase.

Podéis importar numpy, pandas, scipy, sklearn, joblib y onnxruntime. El servidor no tiene
TensorFlow ni PyTorch: exportad esas redes a ONNX (tf2onnx, torch.onnx.export).
"""
import pandas as pd

DATASET = "posiciones"   # o "desplazamientos"


def cargar(ruta: str):
    """Abre el archivo de modelo que habéis subido."""
    import joblib
    return joblib.load(ruta)
    # ONNX: import onnxruntime as ort; return ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])


def predecir(modelo, df: pd.DataFrame) -> dict:
    predicciones = {}
    for drawing_id, dibujo in df.groupby("drawing_id", sort=False):
        predicciones[drawing_id] = "0"   # TODO
    return predicciones
