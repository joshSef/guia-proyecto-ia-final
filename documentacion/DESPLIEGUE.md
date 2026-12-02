# Despliegue y verificación · Guía de proyecto IA

Estado inicial: local. No publicar una URL, evidencia o captura hasta verificarla.
El repositorio anterior es una referencia del Avance 1, no contiene la aplicación final.

## Diseño propuesto
- GitHub: copia académica limpia, con el código de esta entrega. No publicar la carpeta de desarrollo, credenciales, datos personales, el PDF con matrícula ni historial privado.
- Streamlit Community Cloud: conecta al repositorio y a `app.py`. Escoge Python 3.12. Usa exclusivamente `requirements.txt` para la UI.
- API Flask: en un host persistente autorizado con Python 3.12, activa `requirements-api.txt`, instala con `pip install -e .` y coloca `modelos/evidencia.keras` (verificar SHA-256). Dejar el servicio escuchando sólo en loopback y probarlo antes del túnel.
- Cloudflare Tunnel: usar un túnel nombrado y un DNS autorizado para llegar a la API. Un túnel rápido es una prueba temporal, no un enlace de evaluación que deba conservarse. No usar infraestructura ni DNS del trabajo para la entrega sin aprobación específica.

## Preparación del host de API
```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements-api.txt
pip install -e .
# Suministra ASISTENTE_API_TOKEN desde el gestor de secretos del host.
# Usa un valor aleatorio de al menos 32 caracteres. No lo imprimas ni guardes en Git.
export ASISTENTE_MODO_PUBLICO=1
waitress-serve --listen=127.0.0.1:8000 --threads=4 wsgi:app
```

El túnel nombrado debe enviar exclusivamente el hostname académico a `http://127.0.0.1:8000`. Conservar su credencial con permisos restringidos. Para esta demo, aplicar límites en el borde y no dirigir otros servicios a este túnel. En Streamlit Cloud, configurar **Secrets** (no se incluye el archivo local en Git):

```toml
API_URL = "https://<api-autorizada>"
API_TOKEN = "<mismo-token-del-backend>"
```

La UI hace las solicitudes desde el servidor, no pasa la credencial al navegador. El token no autentica al estudiante ante la UI; restringir el uso del piloto y no llamarlo autenticación de usuarios. Las métricas son locales a un proceso y se pierden si se reinicia. HTTPS del túnel no elimina el procesamiento por proveedores externos.

## Criterios de aceptación en una ventana ajena a la sesión
1. Abrir la URL pública **de Streamlit** y comprobar una pregunta, una imagen, ambos en la misma solicitud, una aclaración y un error recuperable. Confirmar que la orientación se vea completa.
2. Verificar `/health`: `texto:true`, `vision:true`; comprobar `401` de inferencia directa sin token y `200` con token legítimo. No mostrar el token en capturas o video.
3. Confirmar el commit evaluado, SHA-256 del modelo, fecha, versión de dependencias y evidencias. Probar de nuevo después de un reinicio en la máquina autorizada.
4. Capturar pantalla de interfaz pública con texto + imagen, despliegue activo de Community Cloud y comprobación de salud del backend. Ocultar tokens, usuario, nombres internos y paneles innecesarios. Conservar URL estable hasta que termine la evaluación.
5. Si hay error, conservar consola y registros con el ID de solicitud. Volver a la revisión previa desde GitHub y detener el túnel si se expusiera un servicio por error. Rotar credencial ante sospecha de exposición.

Fuentes: [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/) · [Flask y Waitress](https://flask.palletsprojects.com/en/stable/deploying/waitress/).
