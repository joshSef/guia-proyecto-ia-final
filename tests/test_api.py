import io
import json
from PIL import Image
from asistente.api import create_app, modelo_textual
from asistente.agente import Agente

def client(visual=True):
    fake = (lambda im: {"tipo":"codigo","puntaje":.91,"margen":.83}) if visual else None
    return create_app(Agente(modelo_textual(),fake)).test_client()

def png():
    f=io.BytesIO()
    Image.new("RGB",(32,32)).save(f,format="PNG")
    f.seek(0)
    return f

def test_multimodal_with_controlled_visual():
    r=client().post("/api/v1/inferir",data={"pregunta":"¿Qué evidencias debo guardar?","imagen":(png(),"demo.png")})
    assert r.status_code==200 and r.json["texto"]["intencion"]=="pruebas"
    assert r.json["vision"]["tipo"]=="codigo"
    assert r.headers["X-Request-ID"]==r.json["solicitud_id"]

def test_clarification_and_greeting():
    c=client()
    for q, wanted in [("hola","regla_saludo"),("no entiendo","aclaracion"),("CVE nginx","aclaracion")]:
        p=c.post("/api/v1/inferir",json={"pregunta":q})
        assert p.status_code==200 and p.json["texto"]["ruta"]==wanted

def test_invalid_requests():
    c=client()
    for body in ({},{"pregunta":42},{"pregunta":"x"*1201},{"pregunta":"hola","ignorar":0}):
        assert c.post("/api/v1/inferir",json=body).status_code==400
    assert c.post("/api/v1/inferir",data=b"x",content_type="text/plain").status_code==415
    assert c.post("/api/v1/inferir",data={"imagen":(io.BytesIO(b"x"),"falsa.png")}).status_code==400
    assert c.post("/api/v1/inferir",data={"imagen":(io.BytesIO(b"x"*(4*1024**2+1)),"grande.png")}).status_code==413
    assert c.get("/api/v1/inferir").status_code==405

def test_partial_degradation():
    c=client(False)
    assert c.get("/health").json["estado"]=="degradado"
    r=c.post("/api/v1/inferir",data={"pregunta":"hola","imagen":(png(),"demo.png")})
    assert r.status_code==200 and r.json["texto"] and r.json["avisos"] and r.json["vision"] is None
    r=c.post("/api/v1/inferir",data={"imagen":(png(),"demo.png")})
    assert r.status_code==503 and r.json["vision"] is None

def test_production_auth(monkeypatch):
    monkeypatch.setenv("ASISTENTE_MODO_PUBLICO","1")
    monkeypatch.setenv("ASISTENTE_API_TOKEN","x"*32)
    c=client()
    assert c.get("/api/v1/metricas").status_code==401
    assert c.post("/api/v1/inferir",json={"pregunta":"hola"}).status_code==401
    hdr={"Authorization":"Bearer "+"x"*32}
    assert c.post("/api/v1/inferir",headers=hdr,json={"pregunta":"hola"}).status_code==200
    m=c.get("/api/v1/metricas",headers=hdr)
    assert m.status_code==200 and m.json["inferir:200"]==1
