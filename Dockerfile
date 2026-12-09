FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Сначала ставим зависимости (кэшируется Docker-слоем)
COPY pyproject.toml /app/pyproject.toml
RUN pip install --upgrade pip && pip install .

# Код монтируется через volume в docker-compose для мгновенного live-coding,
# а COPY нужен для автономных сборок (CI/CD)
COPY . /app

CMD ["pytest", "tests/test_unit.py"]
