# --- 1) build du frontend ---
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- 2) backend + frontend compilé ---
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY backend/requirements.txt backend/requirements.txt
# torch CPU (plus léger) puis le reste
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r backend/requirements.txt
COPY backend/ backend/
COPY data/ data/
COPY --from=web /web/dist frontend/dist
WORKDIR /app/backend
EXPOSE 8000
CMD ["uvicorn", "app.api.main:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
