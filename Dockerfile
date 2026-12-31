FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    liblzma-dev \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN make \
    && pip install --no-cache-dir -r requirements-test.txt Pillow tifffile pytest-cov \
    && pip install --no-cache-dir -e .

CMD ["pytest", "-q"]
