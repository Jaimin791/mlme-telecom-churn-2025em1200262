FROM python:3.13-slim
WORKDIR /app
COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir -r requirements-serving.txt
COPY src/config.py src/__init__.py ./src/
COPY serving/app.py serving/predictor.py serving/schemas.py serving/__init__.py ./serving/
COPY artifacts/model.joblib artifacts/metadata.json artifacts/frozen_protocol.json ./artifacts/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
