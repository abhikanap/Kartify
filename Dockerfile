# Kartify Support - Streamlit app image (Render free web service, or any container host).
# Model access at runtime (never baked in):
#   OPENAI_API_KEY (+ optional OPENAI_API_BASE, KARTIFY_OPENAI_MODEL)  -> KARTIFY_LLM_MODE=openai
# MLflow: by default a small server runs next to the app, with its UI read-only at /mlflow/ (KARTIFY_EMBED_MLFLOW=on below).
#   Set MLFLOW_TRACKING_URI to use your own server instead.
#   MLFLOW_TRACKING_URI pointing at an MLflow server with the Kartify gateway  -> KARTIFY_LLM_MODE=gateway
# The Codex CLI is a local-only route (it needs your ChatGPT sign-in), so it is not installed here.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MALLOC_ARENA_MAX=2 \
    KARTIFY_EMBED_MLFLOW=on \
    KARTIFY_LLM_MODE=auto \
    KARTIFY_RUNS_DIR=/tmp/kartify-runs \
    KARTIFY_OPS_DB=/tmp/kartify-runs/kartify_ops.db

RUN useradd -m -u 10001 appuser
WORKDIR /home/appuser/app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=appuser app.py kartify_ui.py ./
COPY --chown=appuser .streamlit ./.streamlit
COPY --chown=appuser kartify ./kartify
COPY --chown=appuser ui ./ui
COPY --chown=appuser scenarios ./scenarios
COPY --chown=appuser experiments ./experiments
COPY --chown=appuser policies ./policies
COPY --chown=appuser skills ./skills
COPY --chown=appuser data/kartify.db ./data/kartify.db
COPY --chown=appuser README.md ./README.md
COPY --chown=appuser docs ./docs

USER appuser
# Render sets $PORT (10000 unless you change it); 8501 for a plain `docker run`.
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health', timeout=4)"
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
