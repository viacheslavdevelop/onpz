FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY data/processed ./data/processed
COPY eval/dataset.json ./eval/dataset.json

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000 7860

CMD ["onpz", "api", "--host", "0.0.0.0", "--port", "8000"]
