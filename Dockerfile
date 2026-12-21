# BridgeCall: web app + signaling + the full model API (Whisper, NLLB-200, MMS/Piper voices),
# CPU int8. All models are baked into the image: no downloads at start-up, nothing in the browser.
#   docker build -t bridgecall .
#   docker run -p 8000:8000 -e API_KEYS=bc_yourkey -e ADMIN_TOKEN=change-me -v bc-data:/data bridgecall
# Needs ~3 GB RAM and 2+ vCPUs.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE=/models HF_HOME=/models/hf HF_HUB_OFFLINE=0 \
    INFER_DEVICE=cpu ENABLE_INFERENCE=1 KEYS_DB=/data/keys.db
WORKDIR /app
COPY requirements.txt requirements-inference.txt ./
RUN pip install -r requirements-inference.txt
COPY server ./server
COPY scripts/prefetch_server_models.py ./scripts/
RUN python scripts/prefetch_server_models.py && rm -rf /root/.cache
COPY web ./web
# uid 1000 is what most container hosts expect; /data holds the API key database.
RUN useradd -m -u 1000 app && mkdir -p /data && chown -R app /app /data /models
USER app
ENV HF_HUB_OFFLINE=1 PORT=8000 FORWARDED_ALLOW_IPS="*"
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --ws-max-size 2097152"]
