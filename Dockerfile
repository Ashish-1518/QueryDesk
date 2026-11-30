FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY backend/ ./backend/
COPY frontend/ ./frontend/

ENV PYTHONPATH=/app

# Single-process startup (no --reload) — required for OAuth session state to
# work correctly across the /login redirect and /callback return.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
