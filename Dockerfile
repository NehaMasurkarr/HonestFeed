FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve,api]"
COPY frontend ./frontend

RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK --start-period=20s CMD python -c "import urllib.request as r; r.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "honestfeed.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
