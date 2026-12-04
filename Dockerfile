FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD python -m src.fetch_index && exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8080}
