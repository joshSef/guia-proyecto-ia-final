FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY README.md pyproject.toml wsgi.py ./
COPY src/ src/
COPY data/ data/
COPY modelos/evidencia.keras modelos/
RUN pip install --no-cache-dir --no-deps -e . && useradd -r -s /usr/sbin/nologin asistente
USER asistente
EXPOSE 8000
CMD ["waitress-serve", "--listen=0.0.0.0:8000", "--threads=4", "wsgi:app"]
