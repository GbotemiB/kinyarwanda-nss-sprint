# Hugging Face Docker Space for the speech app (app/server.py). Build context: the folder made by deploy/space/make_space.sh,
# which holds only app/ (without the private CDLI phrase files) and the few src/ files the engine imports.
FROM python:3.11-slim

# libsndfile for soundfile
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch (for the MMS Kinyarwanda voice), then the rest
RUN pip install --no-cache-dir --user torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user -r requirements-app.txt

COPY --chown=user . .

# Download both int8 recognition models and the Kinyarwanda voice at build time, so the first request does not wait.
RUN python download_models.py

EXPOSE 7860
CMD ["python", "app/server.py", "--host", "0.0.0.0", "--port", "7860", "--threads", "2"]
