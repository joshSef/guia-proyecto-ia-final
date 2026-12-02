# Guía de proyecto IA

Asistente educativo en español, continuación de los avances de Tecmilenio. Responde con contenido controlado sobre el proyecto y orienta sobre tres tipos de evidencia visual: código, diagrama de arquitectura y gráfica de métricas. No certifica calidad ni cumplimiento. Usa datos sintéticos y ejemplos del propio proyecto.

## Ejecutar la versión integrada (Python 3.12)
```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements-api.txt
pip install -e .
# Genera el modelo visual con los pesos oficiales de ImageNet.
python scripts/entrenar_vision.py
waitress-serve --listen=127.0.0.1:8000 wsgi:app
```
En otra terminal, con el mismo entorno activado:
```sh
streamlit run app.py --server.address 127.0.0.1
```
Abre la URL local que imprima Streamlit. Para iniciar ambos procesos con un solo comando, activa el entorno y ejecuta `bash scripts/iniciar_local.sh`; Ctrl+C detiene ambos. Una API iniciada sin modelo visual se declara degradada, responde texto y nunca simula clasificación visual.

## Reproducción y resultados
- `python -m asistente.text_classifier`: reproduce el Avance 2 sin tocar la aplicación.
- `python scripts/entrenar_vision.py`: EfficientNetB0 congelada y cabeza entrenada sobre las familias sintéticas. No utiliza el sondeo externo para el ajuste.
- `pip install -e '.[dev]'` y `pytest`: pruebas del código base y contratos de API. Algunas pruebas controladas inyectan un doble del modelo visual, explícitamente.
- Con el backend corriendo: `python scripts/verificar_http.py --requiere-vision` hace llamadas HTTP reales. No confundir aciertos en casos redactados con exactitud en estudiantes.
- El informe, el video, las evidencias originales y los pesos del modelo se entregan por separado. `documentacion/` contiene la guía de despliegue y el diagrama. Genera el modelo y las imágenes sintéticas de ejemplo antes de correr el sondeo HTTP.
- No iniciar un túnel ni publicar la app solamente para comprobar que responde en modo local.

## API
- `GET /health`: indica si está disponible texto y visión.
- `POST /api/v1/inferir`: JSON con `pregunta`, o multipart con `pregunta` y/o `imagen` PNG/JPEG (4 MiB, 16 MP). Incluye referencia de solicitud, salidas independientes y avisos. Cuando falla visión, se conserva la parte textual.
- `GET /api/v1/metricas`: conteo por ruta y estado HTTP desde el último arranque. El modo público exige token de backend; no guardar tokens en Git.
- Consulta [la guía](documentacion/DESPLIEGUE.md) antes de habilitar la salida a internet.

La primera versión de reglas sigue disponible en `python -m asistente`. No es una aplicación oficial de la universidad.
