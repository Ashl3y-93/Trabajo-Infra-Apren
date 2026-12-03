"""etl.py: vuestra ETL (Infraestructura y Computación en la Nube).

ENTRA  crudo: DataFrame con las filas de las partes CSV del dashboard, apiladas en orden.
       Mismas columnas que el CSV (iso_time, server_time, device_id, session_id, seq, t_device,
       head_*, left_*, right_*, events). events es el texto de una lista JSON.
SALE   {"posiciones": DataFrame, "desplazamientos": DataFrame}, una fila por muestra:
       posiciones:      drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, x, y, z
       desplazamientos: drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, dx, dy, dz

Cuando las gafas piden una predicción, la etiqueta del evento label llega como "?".
Ese dibujo también tiene que salir, con label "?".
Podéis importar numpy, pandas, scipy y la biblioteca estándar de cálculo. Nada de red ni archivos.
"""
import pandas as pd


def transformar(crudo: pd.DataFrame) -> dict:
    posiciones = pd.DataFrame()       # TODO
    desplazamientos = pd.DataFrame()  # TODO
    return {"posiciones": posiciones, "desplazamientos": desplazamientos}


if __name__ == "__main__":
    # Prueba en local: python etl.py muestra.csv (o varias partes). El servidor lee los CSV así.
    import sys
    texto = {c: str for c in ("iso_time", "device_id", "session_id", "events")}
    crudo = pd.concat([pd.read_csv(p, dtype=texto) for p in sorted(sys.argv[1:])], ignore_index=True)
    crudo["events"] = crudo["events"].fillna("")
    for nombre, df in transformar(crudo).items():
        print(nombre, df.shape)
        print(df.head())
