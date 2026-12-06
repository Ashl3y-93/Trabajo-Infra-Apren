"""Inferencia LSTM + K-Means sobre posiciones, según la plantilla oficial."""
import json
import pandas as pd
import onnxruntime as ort

DATASET = "posiciones"
SYMBOLS = set("0123456789+-*/")

import numpy as np
from scipy.interpolate import interp1d

def normalize_coordinates(coords):

    centered = coords - coords.mean(axis=0)

    scale = np.linalg.norm(centered, axis=1).max()

    if scale > 0:
        centered = centered / scale

    return centered

def resample_stroke(coords, n_points):

    if len(coords) == 1:
        return np.repeat(coords, n_points, axis=0)

    distances = np.linalg.norm(
        np.diff(coords, axis=0),
        axis=1
    )

    cumulative = np.concatenate([
        [0],
        np.cumsum(distances)
    ])

    if cumulative[-1] == 0:
        return np.repeat(coords[:1], n_points, axis=0)

    unique_distances, indices = np.unique(
        cumulative,
        return_index=True
    )

    interpolator = interp1d(
        unique_distances,
        coords[indices],
        axis=0,
        kind="linear"
    )

    new_distances = np.linspace(
        0,
        cumulative[-1],
        n_points
    )

    return interpolator(new_distances)

N_POINTS = 100

def allocate_points(strokes, total_points=100):

    lengths = np.array([
        np.linalg.norm(
            np.diff(stroke, axis=0),
            axis=1
        ).sum()
        for stroke in strokes
    ])

    minimum = np.array([
        1 if length == 0 else 2
        for length in lengths
    ])

    remaining = total_points - minimum.sum()

    if remaining < 0:
        minimum = np.ones(len(strokes), dtype=int)
        remaining = total_points - minimum.sum()
        if remaining < 0:
            raise ValueError("Demasiados trazos para la secuencia")

    if lengths.sum() == 0:
        weights = np.ones(len(strokes)) / len(strokes)
    else:
        weights = lengths / lengths.sum()

    quotas = weights * remaining

    allocation = minimum + np.floor(quotas).astype(int)

    missing = total_points - allocation.sum()

    order = np.argsort(-(quotas - np.floor(quotas)))

    allocation[order[:missing]] += 1

    return allocation

def prepare_drawing(drawing, n_points=100):

    drawing = drawing.sort_values(
        ["stroke", "sample"]
    )

    coords = drawing[["x", "y", "z"]].to_numpy(
        dtype=np.float32
    )

    normalized = normalize_coordinates(coords)

    drawing = drawing.copy()

    drawing[["x", "y", "z"]] = normalized

    strokes = [
        group[["x", "y", "z"]].to_numpy()
        for _, group in drawing.groupby("stroke", sort=False)
    ]

    if len(strokes) > n_points:
        indices = np.linspace(0, len(strokes) - 1, n_points, dtype=int)
        strokes = [strokes[i] for i in indices]

    allocation = allocate_points(strokes, n_points)

    sequences = []

    for stroke, n in zip(strokes, allocation):

        resampled = resample_stroke(stroke, n)

        stroke_start = np.zeros((n, 1))

        stroke_start[0, 0] = 1

        sequence = np.concatenate(
            [resampled, stroke_start],
            axis=1
        )

        sequences.append(sequence)

    return np.concatenate(
        sequences,
        axis=0
    ).astype(np.float32)


CLUSTER_MAPPING = {0: '6', 1: '1', 2: '4', 3: '5', 4: '7', 5: '-', 6: '0', 7: '3', 8: '1', 9: '2', 10: '+', 11: '2', 12: '8', 13: '9', 14: '0', 15: '+', 16: '/', 17: '5', 18: '*', 19: '-', 20: '3', 21: '7', 22: '0', 23: '3', 24: '9', 25: '/', 26: '0', 27: '*', 28: '3', 29: '9', 30: '*', 31: '1', 32: '8', 33: '0', 34: '3', 35: '2', 36: '0', 37: '6', 38: '1', 39: '2'}


def cargar(ruta: str):
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    metadata = sesion.get_modelmeta().custom_metadata_map
    mapping = {int(k): str(v) for k, v in json.loads(metadata["cluster_mapping"]).items()} if "cluster_mapping" in metadata else CLUSTER_MAPPING.copy()
    if set(mapping) != set(range(40)) or set(mapping.values()) != SYMBOLS:
        raise ValueError("Correspondencia de clusters incompatible")
    return sesion, mapping


def predecir(modelo, df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    sesion, mapping = modelo
    ids, secuencias = [], []
    for drawing_id, dibujo in df.groupby("drawing_id", sort=False):
        ids.append(drawing_id)
        secuencias.append(prepare_drawing(dibujo, N_POINTS))
    lote = np.stack(secuencias).astype(np.float32)
    clusters = sesion.run(None, {sesion.get_inputs()[0].name: lote})[0].reshape(-1)
    if len(clusters) != len(ids):
        raise ValueError("Número de predicciones incorrecto")
    return {drawing_id: mapping[int(cluster)] for drawing_id, cluster in zip(ids, clusters)}
