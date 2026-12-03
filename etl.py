"""etl.py: ETL de Infraestructura y Computación en la Nube.

ENTRA  crudo: las filas de los CSV del dashboard, apiladas en orden.
SALE   {"posiciones": DataFrame, "desplazamientos": DataFrame}, una fila por muestra:
       posiciones:      drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, x, y, z
       desplazamientos: drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, dx, dy, dz

Reglas de los eventos (se recorren en orden):
  stroke_start  empieza un trazo de esa mano.
  stroke_end    acaba el trazo y se guarda en el dibujo actual.
                Si trae "lost": true (se perdió el mando) el trazo se tira.
  label         cierra el dibujo actual y le pone la etiqueta ("0".."9", "+", "-", "*", "/" o "?").
  clear         borra los trazos que no tienen etiqueta todavía.
  Los demás eventos (music, grab, release...) se ignoran.

Puntos de un trazo: filas entre su stroke_start y su stroke_end en las que esa mano tiene ink == 1.
t_ms: milisegundos desde el primer punto del dibujo.
dx, dy, dz: diferencia con el punto anterior del mismo trazo (el primer punto de cada trazo lleva 0).
"""
import json

import numpy as np
import pandas as pd

MANOS = ["left", "right"]
ETIQUETAS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "*", "/", "?"]
COLUMNAS = ["drawing_id", "device_id", "session_id", "label", "stroke", "hand", "sample", "t_ms"]


def limpiar(crudo):
    """Pasa las columnas a número, quita paquetes repetidos y ordena por sesión y seq."""
    numericas = ["seq", "t_device"]
    for mano in MANOS:
        numericas += [mano + "_tip_x", mano + "_tip_y", mano + "_tip_z", mano + "_ink"]

    for columna in numericas + ["session_id", "device_id"]:
        if columna not in crudo.columns:
            raise ValueError("Falta la columna " + columna)

    df = crudo.copy()
    for columna in numericas:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")
    df["events"] = df["events"].fillna("").astype(str)

    df = df.drop_duplicates(subset=["session_id", "seq"])
    df = df.sort_values(["session_id", "seq"], kind="stable")
    df = df.reset_index(drop=True)
    return df


def leer_eventos(texto):
    """Convierte el texto de la columna events en una lista de eventos ordenada por n."""
    texto = texto.strip()
    if not texto.startswith("["):        # celda vacía o sin eventos
        return []
    eventos = json.loads(texto)
    eventos = [e for e in eventos if isinstance(e, dict)]
    eventos.sort(key=lambda e: e.get("n", 0))
    return eventos


def buscar_dibujos(df):
    """Recorre los eventos y devuelve una lista de dibujos.

    Cada dibujo es (session_id, etiqueta, trazos) y cada trazo es (mano, fila_inicio, fila_fin).
    """
    dibujos = []
    abiertos = {}       # mano -> fila donde empezó el trazo
    pendientes = []     # trazos acabados que esperan su etiqueta
    sesion_actual = None

    for i in df.index:
        if len(df.at[i, "events"]) <= 2:     # "" o "[]": fila sin eventos
            continue

        sesion = df.at[i, "session_id"]
        if sesion != sesion_actual:          # empieza otra sesión: se olvida lo anterior
            abiertos = {}
            pendientes = []
            sesion_actual = sesion

        for evento in leer_eventos(df.at[i, "events"]):
            tipo = evento.get("type")
            mano = evento.get("hand")

            if tipo == "stroke_start" and mano in MANOS:
                if mano in abiertos:                         # no llegó su stroke_end
                    pendientes.append((mano, abiertos[mano], i - 1))
                abiertos[mano] = i

            elif tipo == "stroke_end" and mano in abiertos:
                inicio = abiertos.pop(mano)
                if evento.get("lost") != True:               # los trazos perdidos se tiran
                    pendientes.append((mano, inicio, i))

            elif tipo == "label":
                for m in abiertos:                           # trazo sin acabar al etiquetar
                    pendientes.append((m, abiertos[m], i))
                etiqueta = str(evento.get("label", "?"))
                if etiqueta not in ETIQUETAS:
                    etiqueta = "?"
                if len(pendientes) > 0:                      # una etiqueta sin trazos no es un dibujo
                    pendientes.sort(key=lambda trazo: trazo[1])
                    dibujos.append((sesion, etiqueta, pendientes))
                abiertos = {}
                pendientes = []

            elif tipo == "clear":                            # se borró la pizarra
                abiertos = {}
                pendientes = []

    return dibujos


def transformar(crudo: pd.DataFrame) -> dict:
    df = limpiar(crudo)
    tablas = []
    contador = {}       # session_id -> número de dibujos que lleva

    for sesion, etiqueta, trazos in buscar_dibujos(df):
        # Puntos con tinta de cada trazo
        puntos_trazos = []
        for mano, inicio, fin in trazos:
            filas = df.loc[inicio:fin]
            filas = filas[filas[mano + "_ink"] == 1]
            filas = filas.dropna(subset=[mano + "_tip_x", mano + "_tip_y", mano + "_tip_z", "t_device"])
            if len(filas) > 0:
                puntos_trazos.append((mano, filas))

        if len(puntos_trazos) == 0:          # dibujo sin ningún punto
            continue

        numero = contador.get(sesion, 0)
        contador[sesion] = numero + 1
        drawing_id = sesion + "_" + str(numero).zfill(4)
        t_inicio = min(filas["t_device"].iloc[0] for mano, filas in puntos_trazos)

        for stroke, (mano, filas) in enumerate(puntos_trazos):
            tabla = pd.DataFrame({
                "drawing_id": drawing_id,
                "device_id": filas["device_id"].iloc[0],
                "session_id": sesion,
                "label": etiqueta,
                "stroke": stroke,
                "hand": mano,
                "sample": np.arange(len(filas)),
                "t_ms": filas["t_device"].to_numpy() - t_inicio,
                "x": filas[mano + "_tip_x"].to_numpy(),
                "y": filas[mano + "_tip_y"].to_numpy(),
                "z": filas[mano + "_tip_z"].to_numpy(),
            })
            tablas.append(tabla)

    if len(tablas) == 0:
        posiciones = pd.DataFrame(columns=COLUMNAS + ["x", "y", "z"])
    else:
        posiciones = pd.concat(tablas, ignore_index=True)

    # Desplazamientos: punto actual menos el anterior dentro del mismo trazo
    desplazamientos = posiciones[COLUMNAS].copy()
    diferencias = posiciones.groupby(["drawing_id", "stroke"])[["x", "y", "z"]].diff()
    diferencias = diferencias.fillna(0.0)    # primer punto de cada trazo
    desplazamientos["dx"] = diferencias["x"].to_numpy()
    desplazamientos["dy"] = diferencias["y"].to_numpy()
    desplazamientos["dz"] = diferencias["z"].to_numpy()

    return {"posiciones": posiciones, "desplazamientos": desplazamientos}


def comprobar(salida):
    """Comprueba que la salida cumple el contrato. Lanza un error si algo falla."""
    posiciones = salida["posiciones"]
    desplazamientos = salida["desplazamientos"]

    if list(posiciones.columns) != COLUMNAS + ["x", "y", "z"]:
        raise ValueError("Columnas de posiciones incorrectas")
    if list(desplazamientos.columns) != COLUMNAS + ["dx", "dy", "dz"]:
        raise ValueError("Columnas de desplazamientos incorrectas")
    if posiciones.isna().any().any() or desplazamientos.isna().any().any():
        raise ValueError("Hay valores NaN")
    if not posiciones["hand"].isin(MANOS).all():
        raise ValueError("Hay manos que no son left ni right")
    if not posiciones["label"].isin(ETIQUETAS).all():
        raise ValueError("Hay etiquetas no válidas")
    if posiciones.duplicated(["drawing_id", "stroke", "sample"]).any():
        raise ValueError("Hay puntos repetidos")
    if (posiciones["t_ms"] < 0).any():
        raise ValueError("Hay tiempos negativos")


if __name__ == "__main__":
    # Prueba en local:  python etl.py muestra.csv
    # Guardar CSV:      python etl.py datos/*.csv --guardar processed
    import sys
    import os

    archivos = sys.argv[1:]
    carpeta = None
    if "--guardar" in archivos:
        posicion = archivos.index("--guardar")
        carpeta = archivos[posicion + 1]
        archivos = archivos[:posicion]

    texto = {c: str for c in ("iso_time", "device_id", "session_id", "events")}
    crudo = pd.concat([pd.read_csv(p, dtype=texto) for p in sorted(archivos)], ignore_index=True)
    crudo["events"] = crudo["events"].fillna("")

    salida = transformar(crudo)
    comprobar(salida)
    for nombre, df in salida.items():
        print(nombre, df.shape)
        print(df.head())

    dibujos = salida["posiciones"].groupby("drawing_id")["label"].first()
    print("Dibujos:", len(dibujos))
    print(dibujos.value_counts().sort_index())

    if carpeta is not None:
        os.makedirs(carpeta, exist_ok=True)
        for nombre, df in salida.items():
            df.to_csv(os.path.join(carpeta, nombre + ".csv"), index=False)
        print("Guardado en", carpeta)
