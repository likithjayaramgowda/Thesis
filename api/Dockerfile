# Build from the repository root:  docker build -f api/Dockerfile -t defect-api .
FROM python:3.11-slim

LABEL org.opencontainers.image.authors="Likith Jayaram Gowda" \
      org.opencontainers.image.source="https://github.com/likithjayaramgowda/Thesis" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/models ORT_DISABLE_TELEMETRY=1

WORKDIR /app
COPY api/requirements.txt api/requirements.txt
# No bytecode, test suites or onnxruntime model tooling, to keep the image under 500 MB.
RUN pip install --no-cache-dir --no-compile --disable-pip-version-check -r api/requirements.txt \
 && cd /usr/local/lib/python3.11/site-packages \
 && rm -rf onnxruntime/transformers onnxruntime/quantization onnxruntime/tools cv2/data \
 && find numpy -type d -name tests -prune -exec rm -rf {} +

COPY api/__init__.py api/main.py api/models.py api/
COPY tools/make_demo_fixtures.py tools/

RUN useradd --uid 10001 --no-create-home app
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
