FROM python:3.12-slim

WORKDIR /srv

# CPU-only PyTorch keeps the image much smaller than the default GPU build
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the model while building, so the container starts without internet
ARG MODEL_REPO=bilal7000/support-message-distilbert
ARG MODEL_REVISION=f3fe798b0a781809b2a6640a5b3dfbc5fa792ef5
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_REPO}', revision='${MODEL_REVISION}', local_dir='model')"
ENV MODEL_PATH=/srv/model HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

COPY app ./app

# Do not run as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
