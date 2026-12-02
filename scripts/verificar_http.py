"""Pruebas reproducibles vía HTTP. Registra datos ficticios, no evidencia de usuarios."""
import argparse, csv, json, time
from pathlib import Path
from statistics import median
import requests

CASES = [
 ("hola","saludo","Puedo orientarte"),
 ("¿Cuál es el objetivo del proyecto?","objetivo","objetivo"),
 ("¿Qué queda fuera del alcance?","alcance","alcance"),
 ("¿Qué herramientas y librerías se usan?","tecnologias","tecnologías"),
 ("¿Cómo se organizan los componentes de la arquitectura?","arquitectura","La arquitectura conecta"),
 ("¿Qué evidencias debo guardar para probar el chatbot?","pruebas","pytest"),
 ("¿Dónde se ejecutan las pruebas?","pruebas","desde la raíz"),
 ("¿Qué elementos se requieren para el preprocesamiento?","tecnologias","tokeniza"),
 ("no entiendo","fallback","Reformula"),
 ("¿Cuál es el CVE de nginx?","fallback","Reformula"),
 ("¿Cómo solicito un reembolso de colegiatura?","fallback","Reformula"),
 ("Tengo un diagrama y no sé cómo documentar las conexiones","arquitectura","La arquitectura conecta")
]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--requiere-vision",action="store_true")
    a=p.parse_args()
    s=requests.Session()
    health=s.get(a.url+"/health",timeout=10)
    health.raise_for_status()
    base=a.url+"/api/v1/inferir"
    resultados=[]
    for pregunta,esperada,criterio in CASES:
        t=time.perf_counter()
        r=s.post(base,json={"pregunta":pregunta},timeout=35)
        r.raise_for_status()
        x=r.json()["texto"]
        resultados.append({"pregunta":pregunta,"esperada":esperada,"criterio_respuesta":criterio,
           "intencion":x["intencion"],"ruta":x["ruta"],"respuesta":x["respuesta"],
           "coincide_intencion":esperada==x["intencion"],
           "contiene_marcador":criterio.casefold() in x["respuesta"].casefold(),
           "ms":round((time.perf_counter()-t)*1000,2)})
    integrado=[]
    for f,esperada in [("codigo","codigo"),("diagrama","diagrama_arquitectura"),("grafica","grafica_metricas")]:
        with (Path("evidencias/avance2")/(f+".png")).open("rb") as imagen:
            t=time.perf_counter()
            resp=s.post(base,data={"pregunta":"¿Qué evidencias debo guardar?"},
                        files={"imagen":(f+".png",imagen,"image/png")},timeout=45)
        resp.raise_for_status()
        body=resp.json()
        integrado.append({"archivo":f+".png","esperada":esperada,"respuesta":body,
                          "ms":round((time.perf_counter()-t)*1000,2),"http":resp.status_code})
    malos=s.post(base,files={"imagen":("incorrecta.png",b"no es una imagen","image/png")},timeout=10)
    assert malos.status_code==400
    if a.requiere_vision:
        assert health.json()["vision"] and all(c["respuesta"]["vision"] for c in integrado)
    assert len(resultados)>=10 and all(x["respuesta"] for x in resultados)
    assert any(x["ruta"]=="aclaracion" for x in resultados)
    resumen={"origen":"Casos de integración diseñados para comprobar rutas; no conjunto ciego ni usuarios reales.",
       "entorno":"HTTP local, una solicitud a la vez; medición cliente; no prueba de carga",
       "salud":health.json(),"n":len(resultados),"intenciones_correctas":sum(x["coincide_intencion"] for x in resultados),
       "marcadores_de_respuesta":sum(x["contiene_marcador"] for x in resultados),
       "aclaraciones":sum(x["ruta"]=="aclaracion" for x in resultados),
       "mediana_texto_ms":median(x["ms"] for x in resultados),
       "mediana_multimodal_ms":median(x["ms"] for x in integrado) if all(x["respuesta"]["vision"] for x in integrado) else None,
       "multimodal":integrado,
       "imagen_invalida":{"http":malos.status_code,"error":malos.json()["error"]},
       "conversaciones":resultados}
    Path("reportes/pruebas_http.json").write_text(json.dumps(resumen,ensure_ascii=False,indent=2)+"\n")
    with Path("reportes/conversaciones.csv").open("w",encoding="utf-8",newline="") as file:
        w=csv.DictWriter(file,fieldnames=resultados[0]); w.writeheader(); w.writerows(resultados)
    print(json.dumps({k:v for k,v in resumen.items() if k not in ("multimodal","conversaciones")},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
