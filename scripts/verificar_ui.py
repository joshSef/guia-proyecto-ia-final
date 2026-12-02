"""Pruebas Streamlit AppTest; la consulta de texto va a la API real local."""
import json, os
from pathlib import Path
from streamlit.testing.v1 import AppTest

def app():
    return AppTest.from_file("app.py").run(timeout=30)
def use():
    at=app()
    assert not at.exception, at.exception
    assert at.title[0].value=="Guía de proyecto IA"
    at.button[0].click().run(timeout=30)
    assert "Agrega una pregunta" in at.warning[-1].value
    at.text_area[0].input("¿Dónde se ejecutan las pruebas?")
    at.button[0].click().run(timeout=30)
    assert not at.exception and not at.error, at.error
    assert any("desde la raíz" in x.value for x in at.markdown)
    at.text_area[0].input("no entiendo")
    at.button[0].click().run(timeout=30)
    assert any("Reformula" in x.value for x in at.markdown)
    os.environ["ASISTENTE_API_URL"]="http://127.0.0.1:1"
    at.text_area[0].input("hola")
    at.button[0].click().run(timeout=15)
    assert any("No fue posible" in x.value for x in at.error)
    out={"resumen":"4 rutas verificadas con AppTest; texto y aclaración llamaron a Flask real.",
         "casos":["formulario vacío","texto contra API local","aclaración contra API local","API inaccesible"],
         "limite":"AppTest no simula la carga de archivo en el navegador; multipart comprobado por HTTP."}
    Path("reportes/pruebas_ui.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(out["resumen"])
if __name__=="__main__":use()
