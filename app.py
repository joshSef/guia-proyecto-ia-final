"""Pantalla del estudiante. No conserva las consultas al cerrar la sesión."""
import os
import requests
import streamlit as st
from requests.exceptions import RequestException

st.set_page_config(page_title="Guía de proyecto IA", page_icon="🧭", layout="centered")
st.title("Guía de proyecto IA")
st.write("Pregunta por tu proyecto o adjunta una evidencia para estimar su tipo.")
st.info("Usa ejemplos ficticios o sin datos personales. La herramienta no califica ni reemplaza al docente.")
if os.environ.get("ASISTENTE_API_URL"):
    base = os.environ["ASISTENTE_API_URL"]
    token = os.environ.get("ASISTENTE_API_TOKEN", "")
else:
    try:
        base = st.secrets["API_URL"]
        token = st.secrets.get("API_TOKEN", "")
    except (KeyError, FileNotFoundError):
        base, token = "http://127.0.0.1:8000", ""
base = base.rstrip("/")
with st.form("orientacion"):
    pregunta = st.text_area("Pregunta", placeholder="¿Qué evidencias debo guardar?", max_chars=1200)
    archivo = st.file_uploader("Evidencia opcional (PNG o JPEG; máximo 4 MiB)", type=["png","jpeg","jpg"])
    enviar = st.form_submit_button("Obtener orientación")
if enviar:
    if not pregunta.strip() and archivo is None:
        st.warning("Agrega una pregunta o una imagen.")
    elif archivo is not None and archivo.size > 4 * 1024 * 1024:
        st.error("La imagen no puede exceder 4 MiB.")
    else:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            with st.spinner("Analizando…"):
                kwargs = ({"data":{"pregunta":pregunta},"files":{"imagen":("evidencia",archivo.getvalue(),archivo.type)}}
                          if archivo is not None else {"json":{"pregunta":pregunta}})
                r = requests.post(base + "/api/v1/inferir", headers=headers, timeout=(4, 30), **kwargs)
                resultado = r.json()
            if r.ok or r.status_code == 503 and "avisos" in resultado:
                if resultado.get("texto"):
                    t = resultado["texto"]
                    st.subheader("Orientación de texto")
                    st.write(t["respuesta"])
                    st.caption("Tema detectado: " + t["intencion"])
                if resultado.get("vision"):
                    v = resultado["vision"]
                    st.subheader("Orientación visual")
                    st.write(f'Tipo {v["estado"]}: {v["tipo"].replace("_", " ")}')
                    st.write(v["guia"])
                    st.caption(v["limite"])
                for aviso in resultado.get("avisos", []):
                    st.warning(aviso)
                st.caption("Referencia: " + resultado["solicitud_id"])
            else:
                st.error(resultado.get("error", "El servicio no pudo procesar la solicitud."))
        except (RequestException, ValueError):
            st.error("No fue posible consultar el servicio. Intenta de nuevo en unos minutos.")
