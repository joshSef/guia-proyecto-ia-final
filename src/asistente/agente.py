"""Agente reactivo: coordina modelos y aplica reglas de respuesta, sin efectos externos."""
from dataclasses import asdict
from .chatbot import RuleBasedChatbot, normalize
from .text_classifier import preprocess

GUIA = {
 "codigo": "Incluye código legible, el archivo de origen y una prueba ejecutada.",
 "diagrama_arquitectura": "Identifica los componentes y etiqueta el flujo entre ellos.",
 "grafica_metricas": "Identifica el conjunto evaluado y explica qué indican los resultados.",
}
RESPUESTAS_FINAL = {
 "saludo": "Hola. Puedo orientarte sobre objetivo, alcance, tecnologías, arquitectura y pruebas del proyecto.",
 "objetivo": "El objetivo es orientar a estudiantes sobre cómo documentar un proyecto de IA, mediante texto y clasificación de evidencias visuales.",
 "alcance": "El alcance incluye orientación sobre el proyecto y estimación de tres tipos de evidencia. No califica ni sustituye las instrucciones del docente.",
 "tecnologias": "Las tecnologías son Python, NLTK, scikit-learn, TensorFlow/Keras, Flask y Streamlit. GitHub y Colab apoyan la reproducibilidad.",
 "arquitectura": "La arquitectura conecta Streamlit con Flask. El agente decide qué módulos invocar y combina una respuesta controlada con una orientación visual.",
 "pruebas": "Ejecuta pytest y conserva las conversaciones completas, las matrices y el reporte HTTP con entradas y resultados observados.",
}
OPCIONES = "objetivo, alcance, tecnologías, arquitectura, pruebas o saludo"
class Agente:
    def __init__(self, texto, vision=None):
        self.texto, self.vision = texto, vision
        self.reglas = RuleBasedChatbot(seed=7)
        self.respuestas = RESPUESTAS_FINAL

    def procesar(self, pregunta, imagen=None):
        resultado = {"texto": None, "vision": None, "avisos": []}
        if pregunta:
            p = self.texto.classify(pregunta)
            entrada = normalize(pregunta).strip()
            ruta, intencion = "clasificador", p.intent
            stems = set(preprocess(pregunta))
            if any(w.startswith("preproces") for w in stems):
                ruta, intencion = "regla_preprocesamiento", "tecnologias"
            elif any(w.startswith("prueb") for w in stems) and any(w.startswith(("corr", "ejecut")) for w in stems):
                ruta, intencion = "regla_ejecucion_pruebas", "pruebas"
            if entrada in {"hola", "buenos dias", "buenas tardes", "que tal"} and self.reglas.classify(pregunta).intent == "saludo":
                ruta, intencion = "regla_saludo", "saludo"
            if entrada in {"ayuda", "no entiendo", "que hago", "no se", "tengo una duda", "necesito ayuda"}:
                ruta, intencion = "aclaracion", "fallback"
            if intencion == "fallback":
                ruta = "aclaracion"
                respuesta = f"¿Tu duda es sobre {OPCIONES}? Reformula con una opción. Si necesitas validar la consigna, consulta al docente."
            else:
                respuesta = self.respuestas[intencion]
                if intencion == "tecnologias" and any(s.startswith("preproces") for s in stems):
                    respuesta = "El NLP normaliza, tokeniza, elimina palabras frecuentes (excepto «no») y aplica stemming en español. TF-IDF prepara la entrada para Naive Bayes."
                if intencion == "pruebas" and any(s.startswith(("corr", "ejecut")) for s in stems):
                    respuesta = "Ejecuta pytest desde la raíz. Las pruebas de API no requieren nube; el entrenamiento visual original se documentó en Colab."
            resultado["texto"] = {"intencion": intencion, "ruta": ruta, "respuesta": respuesta,
                                  "clasificador": asdict(p)}
        if imagen is not None:
            if self.vision is None:
                resultado["avisos"].append("La inferencia visual no está disponible; no se estimó una clase.")
            else:
                try:
                    v = self.vision(imagen)
                    clase = v["tipo"]
                    margen = v.get("margen", 0.0)
                    incierta = v["puntaje"] < .50 or margen < .10
                    resultado["vision"] = {**v, "estado": "tentativa" if incierta else "estimada",
                        "guia": ("Revisa que la imagen contenga una sola evidencia legible. " if incierta else "") + GUIA[clase],
                        "limite": "Es una estimación de tipo visual, no una calificación ni una verificación de contenido."}
                except Exception:
                    resultado["avisos"].append("No se pudo clasificar la imagen; puedes continuar con texto.")
        return resultado
