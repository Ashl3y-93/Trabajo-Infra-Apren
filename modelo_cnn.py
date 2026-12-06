"""Inferencia de la CNN de dibujos en el aire.

Este archivo implementa el contrato que usa la plataforma:
    DATASET = "posiciones"
    cargar(ruta) -> abre el archivo ONNX
    predecir(modelo, df) -> {drawing_id: etiqueta_texto}

PyTorch solo se usa en el notebook para entrenar. Aquí la predicción se ejecuta
con ONNX Runtime, que sí está disponible en el servidor.
"""

import numpy as np
import pandas as pd
import onnxruntime as ort
from scipy.ndimage import gaussian_filter

# La ETL entrega posiciones x, y, z. La etiqueta de salida tiene que ser texto.
DATASET = "posiciones"
CLASES = ["*", "+", "-", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
TAMANO_IMAGEN = 32
REPRESENTACION_POR_DEFECTO = "xy_zy_temporal"


def _rasterizar_plano(
    dibujo: pd.DataFrame,
    eje_horizontal: str,
    eje_vertical: str,
    tamano: int = TAMANO_IMAGEN,
    margen: int = 3,
    suavizado: float = 0.8,
    codificar_orden: bool = False,
) -> np.ndarray:
    """Convierte dos coordenadas del dibujo en una imagen 2D de valores 0..1.

    Cada trazo se dibuja por separado para no inventar líneas al levantar el
    lápiz. La misma escala en ambos ejes conserva la forma del símbolo.
    """
    lienzo = np.zeros((tamano, tamano), dtype=np.float32)
    puntos = dibujo[[eje_horizontal, eje_vertical]].to_numpy(dtype=np.float32)
    if len(puntos) == 0:
        return lienzo

    # Centramos el dibujo y escalamos usando su dimensión más larga.
    minimo = puntos.min(axis=0)
    maximo = puntos.max(axis=0)
    escala = float(max(maximo[0] - minimo[0], maximo[1] - minimo[1], 1e-4))
    zona_util = tamano - 2 * margen - 1
    centro = (minimo + maximo) / 2.0

    # stroke y sample reconstruyen el orden real de los puntos.
    ordenado = dibujo.sort_values(["stroke", "sample"])
    total_puntos = max(len(ordenado) - 1, 1)
    indice_global = 0

    for _, trazo in ordenado.groupby("stroke", sort=False):
        coordenadas = trazo[[eje_horizontal, eje_vertical]].to_numpy(dtype=np.float32)
        normalizadas = (coordenadas - centro) / escala
        px = normalizadas[:, 0] * zona_util + (tamano - 1) / 2.0
        # En una matriz de imagen, la fila cero queda arriba.
        py = -normalizadas[:, 1] * zona_util + (tamano - 1) / 2.0

        # Un trazo puede contener un único punto; se conserva como píxel.
        if len(px) == 1:
            fila = int(np.clip(round(py[0]), 0, tamano - 1))
            columna = int(np.clip(round(px[0]), 0, tamano - 1))
            valor = 0.2 + 0.8 * (indice_global / total_puntos) if codificar_orden else 1.0
            lienzo[fila, columna] = max(lienzo[fila, columna], valor)
            indice_global += 1
            continue

        # Interpola entre muestras para que no queden huecos en la línea.
        for i in range(len(px) - 1):
            x0, y0, x1, y1 = px[i], py[i], px[i + 1], py[i + 1]
            pasos = max(int(np.ceil(max(abs(x1 - x0), abs(y1 - y0))) * 2), 1)
            t = np.linspace(0.0, 1.0, pasos + 1)
            columnas = np.clip(np.rint(x0 + (x1 - x0) * t).astype(int), 0, tamano - 1)
            filas = np.clip(np.rint(y0 + (y1 - y0) * t).astype(int), 0, tamano - 1)
            valor = 0.2 + 0.8 * ((indice_global + i) / total_puntos) if codificar_orden else 1.0
            lienzo[filas, columnas] = np.maximum(lienzo[filas, columnas], valor)
        indice_global += len(px)

    # Un pequeño suavizado reduce discontinuidades causadas por la rasterización.
    if suavizado > 0:
        lienzo = gaussian_filter(lienzo, sigma=suavizado)
        pico = lienzo.max()
        if pico > 0:
            lienzo /= pico
    return lienzo


def _dibujo_a_imagen(dibujo: pd.DataFrame, representacion: str) -> np.ndarray:
    """Prepara canales de imagen según la representación guardada en el ONNX."""
    xy = _rasterizar_plano(dibujo, "x", "y")

    if representacion == "xy":
        # Representación ganadora de la comparación del notebook: una vista.
        return xy[None, :, :].astype(np.float32)
    if representacion == "xy_zy_temporal":
        # Vista frontal, vista lateral y XY sombreada por orden de dibujo.
        zy = _rasterizar_plano(dibujo, "z", "y")
        temporal = _rasterizar_plano(dibujo, "x", "y", codificar_orden=True)
        return np.stack([xy, zy, temporal], axis=0).astype(np.float32)
    if representacion == "xy_xz_yz":
        # Tres proyecciones ortogonales para conservar más información 3D.
        xz = _rasterizar_plano(dibujo, "x", "z")
        yz = _rasterizar_plano(dibujo, "y", "z")
        return np.stack([xy, xz, yz], axis=0).astype(np.float32)

    raise ValueError("Representación de imagen desconocida: " + str(representacion))


def cargar(ruta: str):
    """Carga ONNX en CPU y lee qué representación espera el modelo entrenado."""
    sesion = ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])
    metadatos = sesion.get_modelmeta().custom_metadata_map
    representacion = metadatos.get("image_representation", REPRESENTACION_POR_DEFECTO)
    return {"sesion": sesion, "representacion": representacion}


def predecir(modelo, df: pd.DataFrame) -> dict:
    """Devuelve una predicción de texto por dibujo, sin consultar la columna label."""
    if df.empty:
        return {}

    sesion = modelo["sesion"]
    representacion = modelo["representacion"]
    ids, imagenes = [], []

    # Un dibujo puede ocupar varias filas (muestras); la red recibe una imagen.
    for drawing_id, dibujo in df.groupby("drawing_id", sort=False):
        ids.append(drawing_id)
        imagenes.append(_dibujo_a_imagen(dibujo, representacion))

    lote = np.stack(imagenes).astype(np.float32)
    nombre_entrada = sesion.get_inputs()[0].name
    logits = sesion.run(None, {nombre_entrada: lote})[0]
    indices = np.argmax(logits, axis=1)

    # Los índices internos se convierten en etiquetas del contrato: "3", "+", etc.
    return {drawing_id: CLASES[int(indice)] for drawing_id, indice in zip(ids, indices)}
