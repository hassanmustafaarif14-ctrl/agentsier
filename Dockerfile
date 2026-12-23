# Agentsier backend image (Railway builds this automatically when it is in the repo root).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY main.py agent_graph.py shopify_tools.py database.py social_meta.py widget.js ./

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

# Railway sets $PORT. Proxy headers are needed so rate limits see the real client IP.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
