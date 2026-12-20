# CPU image for the EvidenceCast dashboard (default) or the FastAPI service.
# Build: docker build -t forecast-sea .   Run: docker run -p 8501:8501 -v ${PWD}/models:/app/models -v ${PWD}/data:/app/data -v ${PWD}/artifacts:/app/artifacts forecast-sea
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501 8000
# API instead: docker run -p 8000:8000 ... forecast-sea uvicorn api.main:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
