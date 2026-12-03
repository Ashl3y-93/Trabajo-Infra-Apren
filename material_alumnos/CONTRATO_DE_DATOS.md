# Contrato de datos: ETL y modelo

Qué entra y qué sale de vuestros dos archivos. Cómo se hace la transformación es cosa vuestra.

## etl.py (Infraestructura y Computación en la Nube)

```python
def transformar(crudo: pd.DataFrame) -> dict:
    return {"posiciones": DataFrame, "desplazamientos": DataFrame}
```

**Entra** `crudo`: las filas de las partes CSV del dashboard (`xr_Q03_<fecha>_parteNNN.csv`),
apiladas en orden. Se leen así, igual que en el bloque de prueba de la plantilla:

```python
pd.read_csv(parte, dtype={c: str for c in ("iso_time", "device_id", "session_id", "events")})
```

| Columnas | Qué son |
|---|---|
| `iso_time`, `server_time` | Hora de llegada al servidor |
| `device_id`, `session_id` | Gafas y sesión (cambia al recargar la página) |
| `seq`, `t_device` | Contador de paquetes y reloj de las gafas en ms |
| `head_x` … `head_qw` | Posición y giro de la cabeza |
| `left_*`, `right_*` | Cada mando: pose (`x` … `qw`), punta del pincel (`tip_x/y/z`), `trigger`, `grip` e `ink` (1 si deja tinta) |
| `events` | Lista JSON de eventos del paquete, vacía en la mayoría de filas |

Eventos que os importan: `stroke_start` y `stroke_end` (empieza y acaba un trazo), `label`
(la tecla pulsada: `"0"` a `"9"`, `"+"`, `"-"`, `"*"`, `"/"`), `clear` (borrado; `reason`
dice por qué) y `predict` (alguien pulsó PREDECIR). Cada evento lleva un contador `n`.

**Sale** un diccionario con dos DataFrames, una fila por muestra y exactamente estas columnas:

| Dataset | Columnas |
|---|---|
| `posiciones` | `drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, x, y, z` |
| `desplazamientos` | `drawing_id, device_id, session_id, label, stroke, hand, sample, t_ms, dx, dy, dz` |

`drawing_id` distinto por dibujo, `label` como texto, `hand` = `left` o `right`, `stroke` y
`sample` enteros desde 0, coordenadas en metros, sin NaN.

Cuando las gafas piden una predicción, el servidor os pasa las filas del dibujo con un evento
`label` cuyo valor es `"?"`. Ese dibujo tiene que salir igual, con `label` = `"?"`.

## modelo.py (Aprendizaje Automático y Deep Learning)

```python
DATASET = "posiciones"            # o "desplazamientos"
def cargar(ruta: str): ...        # abre vuestro archivo de modelo
def predecir(modelo, df) -> dict: # {drawing_id: "3", ...}
```

**Entra** `df`: el dataset `DATASET` que sale de vuestra ETL (o de la de referencia si no
subís `etl.py`), con `label` = `"?"`. El modelo nunca ve la etiqueta.

**Sale** una etiqueta por dibujo: un dict `{drawing_id: etiqueta}` o una Series indexada por
`drawing_id`. Las etiquetas son el texto `"0"` a `"9"`, `"+"`, `"-"`, `"*"` o `"/"`, no el
índice de la clase.

Se sube un único archivo de modelo: `.joblib`, `.pkl` o `.onnx`. El servidor tiene las
versiones de `requirements-alumnos.txt` y no tiene TensorFlow ni PyTorch: exportad esas redes
a ONNX y cargadlas con `onnxruntime`.

## Reglas del servidor

- Podéis importar numpy, pandas, scipy, sklearn, joblib, onnxruntime y la biblioteca estándar
  de cálculo (math, json, collections…). Nada de red, procesos ni archivos fuera de la entrega.
- Cada ejecución tiene un límite de tiempo y de memoria.
- Al subir se prueba todo con `muestra.csv`: veréis el % de coincidencia de vuestra ETL con la
  de referencia y los aciertos del modelo. Solo pasa a las gafas si funciona.
