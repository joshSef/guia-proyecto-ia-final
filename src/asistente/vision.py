"""Inferencia local con artefacto Keras de este proyecto, no de terceros."""
from threading import Lock
import numpy as np

CLASES = ("codigo", "diagrama_arquitectura", "grafica_metricas")

def cargar_modelo(archivo):
    import tensorflow as tf
    model = tf.keras.models.load_model(archivo, compile=False, safe_mode=True)
    lock = Lock()
    def inferir(imagen):
        batch = np.asarray(imagen.resize((224, 224)), dtype=np.float32)[None]
        with lock:
            scores = np.asarray(model(batch, training=False))[0]
        if scores.shape != (3,) or not np.isfinite(scores).all():
            raise ValueError("Salida visual inválida")
        rank = np.argsort(scores)
        idx = int(rank[-1])
        return {"tipo": CLASES[idx], "puntaje": float(scores[idx]),
                "margen": float(scores[idx] - scores[rank[-2]])}
    return inferir
