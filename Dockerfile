FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY src/ src/
COPY config.yaml .

ENV MLFLOW_TRACKING_URI=file:/app/mlruns

CMD ["python", "src/train.py"]