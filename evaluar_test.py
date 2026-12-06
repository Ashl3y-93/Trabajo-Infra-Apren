from pathlib import Path
import importlib.util
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from etl import transformar, comprobar

ROOT = Path(__file__).resolve().parent
SYMBOLS = list("0123456789+-*/")
TEXT = {c: str for c in ("iso_time", "device_id", "session_id", "events")}


def importar(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def main():
    archivos = sorted((ROOT / "datos_test").glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(ROOT / "datos_test")
    crudo = pd.concat([pd.read_csv(p, dtype=TEXT) for p in archivos], ignore_index=True)
    salida = transformar(crudo)
    comprobar(salida)
    posiciones = salida["posiciones"]
    for nombre in ("train", "val_LSTM", "val_Kmeans"):
        desarrollo = pd.read_csv(ROOT / "processed" / nombre / "posiciones.csv", dtype={"session_id": str, "drawing_id": str})
        assert not set(desarrollo.session_id) & set(posiciones.session_id), f"Sesiones compartidas: {nombre}"
        assert not set(desarrollo.drawing_id) & set(posiciones.drawing_id), f"Dibujos compartidos: {nombre}"
    carpeta = ROOT / "processed" / "test"
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in salida.items():
        tabla.to_csv(carpeta / f"{nombre}.csv", index=False)
    datos = posiciones[posiciones.label.isin(SYMBOLS)].copy()
    assert datos.groupby("drawing_id").label.nunique().eq(1).all()
    reales = datos.groupby("drawing_id", sort=False).label.first()
    assert len(reales), "No hay dibujos etiquetados"
    entrada = datos.assign(label="?")
    print("Dibujos etiquetados:", len(reales), "| sesiones:", datos.session_id.nunique())
    print("Sesiones e IDs disjuntos; comprobar identidad de personas por separado.")
    resultados = []
    for nombre, script, archivo in [
        ("LSTM_KMeans", ROOT / "notebooks/modelo_LSTM_Kmeans/modelo.py", "lstm_kmeans.onnx"),
        ("CNN", ROOT / "notebooks/modelo_CNN/modelo_cnn.py", "cnn_imagenes.onnx")
    ]:
        modulo = importar(nombre, script)
        modelo = modulo.cargar(str(ROOT / "modelos" / archivo))
        pred = modulo.predecir(modelo, entrada.copy())
        assert set(pred) == set(reales.index), "Faltan o sobran predicciones"
        assert set(pred.values()) <= set(SYMBOLS), "Símbolos no válidos"
        y_pred = pd.Series(pred).loc[reales.index]
        resultados.append({"modelo": nombre, "dibujos": len(reales), "accuracy": accuracy_score(reales, y_pred), "precision_macro": precision_score(reales, y_pred, labels=SYMBOLS, average="macro", zero_division=0), "recall_macro": recall_score(reales, y_pred, labels=SYMBOLS, average="macro", zero_division=0), "f1_macro": f1_score(reales, y_pred, labels=SYMBOLS, average="macro", zero_division=0)})
        matriz = pd.DataFrame(confusion_matrix(reales, y_pred, labels=SYMBOLS), index=SYMBOLS, columns=SYMBOLS)
        matriz.to_csv(carpeta / f"{nombre}_confusion.csv")
        pd.DataFrame(classification_report(reales, y_pred, labels=SYMBOLS, output_dict=True, zero_division=0)).T.to_csv(carpeta / f"{nombre}_por_simbolo.csv")
        pd.DataFrame({"real": reales, "prediccion": y_pred}).to_csv(carpeta / f"{nombre}_predicciones.csv")
        print(nombre, "\n", matriz)
    comparativa = pd.DataFrame(resultados)
    comparativa.to_csv(carpeta / "comparativa.csv", index=False)
    print(comparativa.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
