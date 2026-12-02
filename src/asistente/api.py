"""API Flask: texto y/o imagen. Los datos no se guardan ni se incluyen en logs."""
import io
import hmac
import logging
import os
from pathlib import Path
from collections import Counter
from threading import Lock
from time import perf_counter
from uuid import uuid4

from flask import Flask, g, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from .agente import Agente
from .text_classifier import DEFAULT_DATA, TextChatbot, build_pipeline, load_data
from .vision import cargar_modelo

ROOT = Path(__file__).resolve().parents[2]
MAX_IMG = 4 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_TEXT = 1200

def modelo_textual():
    dataset = [r for r in load_data(DEFAULT_DATA) if r["split"] == "train"]
    model = build_pipeline(.5).fit([r["text"] for r in dataset], [r["intent"] for r in dataset])
    return TextChatbot(model, .25)

def leer_imagen(archivo):
    data = archivo.stream.read(MAX_IMG + 1)
    if len(data) > MAX_IMG:
        raise RequestEntityTooLarge()
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as src:
        if src.width * src.height > MAX_PIXELS or getattr(src, "is_animated", False):
            raise ValueError("Imagen demasiado grande o animada.")
        return ImageOps.exif_transpose(src).convert("RGB")

def create_app(agente=None):
    app = Flask(__name__)
    app.logger.setLevel(logging.INFO)
    app.config.update(MAX_CONTENT_LENGTH=5 * 1024 * 1024, MAX_FORM_MEMORY_SIZE=128 * 1024,
                      MAX_FORM_PARTS=8)
    token = os.environ.get("ASISTENTE_API_TOKEN", "")
    if os.environ.get("ASISTENTE_MODO_PUBLICO") == "1" and len(token) < 32:
        raise RuntimeError("Se requiere ASISTENTE_API_TOKEN de al menos 32 caracteres.")
    if agente is None:
        archivo = Path(os.getenv("ASISTENTE_MODELO_VISUAL", str(ROOT / "modelos" / "evidencia.keras")))
        lector = None
        if archivo.is_file():
            try:
                lector = cargar_modelo(archivo)
            except Exception as exc:
                app.logger.error("carga_visual_fallida tipo=%s", type(exc).__name__)
        agente = Agente(modelo_textual(), lector)
    conteos, lock = Counter(), Lock()

    @app.before_request
    def inicio():
        g.t0, g.rid = perf_counter(), uuid4().hex
        if token and request.endpoint in {"inferir", "metricas"}:
            if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
                return error("Acceso no autorizado.", 401)

    @app.after_request
    def registrar(resp):
        ruta = request.endpoint or "desconocida"
        with lock:
            conteos[f"{ruta}:{resp.status_code}"] += 1
        resp.headers["X-Request-ID"] = g.rid
        resp.headers["Cache-Control"] = "no-store"
        app.logger.info("evento=%s estado=%d ms=%.2f id=%s", ruta, resp.status_code,
                        (perf_counter() - g.t0) * 1000, g.rid)
        return resp

    def error(mensaje, status):
        return jsonify(error=mensaje, solicitud_id=g.rid), status

    @app.errorhandler(HTTPException)
    def error_http(exc):
        mensajes = {400: "Solicitud inválida.", 404: "Ruta inexistente.",
                    405: "Método no permitido.", 413: "La carga supera el tamaño permitido.",
                    415: "Formato de solicitud no admitido."}
        return error(mensajes.get(exc.code, "No se pudo completar la solicitud."), exc.code or 400)

    @app.errorhandler(Exception)
    def error_inesperado(exc):
        app.logger.error("inferencia_fallida tipo=%s id=%s", type(exc).__name__, g.rid)
        return error("No se pudo completar la inferencia.", 500)

    @app.get("/health")
    def health():
        return jsonify(estado="listo" if agente.vision else "degradado",
                       texto=True, vision=agente.vision is not None)

    @app.get("/api/v1/metricas")
    def metricas():
        with lock:
            return jsonify(dict(conteos))

    @app.post("/api/v1/inferir")
    def inferir():
        imagen = None
        if request.is_json:
            body = request.get_json()
            if not isinstance(body, dict) or set(body) - {"pregunta"}:
                return error("Usa un objeto JSON con el campo pregunta.", 400)
            pregunta = body.get("pregunta", "")
        elif request.mimetype == "multipart/form-data":
            if set(request.form) - {"pregunta"} or set(request.files) - {"imagen"} or len(request.files.getlist("imagen")) > 1:
                return error("Envía una pregunta y, como máximo, una imagen.", 400)
            pregunta = request.form.get("pregunta", "")
            img = request.files.get("imagen")
            if img is not None:
                try:
                    imagen = leer_imagen(img)
                except HTTPException:
                    return error("La imagen excede 4 MiB.", 413)
                except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
                    return error("Usa una imagen PNG o JPEG válida, no animada y de hasta 16 MP.", 400)
        else:
            return error("Usa JSON para texto o multipart/form-data para imagen.", 415)
        if not isinstance(pregunta, str) or len(pregunta) > MAX_TEXT:
            return error("Pregunta inválida: se aceptan hasta 1200 caracteres.", 400)
        pregunta = pregunta.strip()
        if not pregunta and imagen is None:
            return error("Incluye una pregunta o una imagen.", 400)
        respuesta = agente.procesar(pregunta, imagen)
        vision_fallida = imagen is not None and respuesta["vision"] is None
        if vision_fallida:
            with lock:
                conteos["vision_sin_resultado"] += 1
            app.logger.warning("vision_sin_resultado id=%s", g.rid)
        status = 503 if vision_fallida and not pregunta else 200
        return jsonify(**respuesta, solicitud_id=g.rid), status

    return app
