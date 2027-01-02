# JobFit Copilot API in a container (Day 8).
#
#   docker build -t jobfit-api .
#   docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/app/data" -v "$PWD/config:/app/config:ro" jobfit-api
#   then open http://127.0.0.1:8000/docs
#
# Why it is built this way:
#   - slim Python image and requirements-api.txt only (no torch/streamlit):
#     the API uses the classical fit models, so the image stays small;
#   - the code is copied, your data is NOT: .dockerignore keeps data/, .env,
#     config/profile.json and tests out; data/ and config/ are mounted when
#     the container starts, so the image holds nothing private and can be
#     rebuilt or shared freely;
#   - inside the container the server listens on 0.0.0.0 (otherwise Docker
#     cannot forward to it), and "-p 127.0.0.1:8000:8000" publishes it on
#     your machine's 127.0.0.1 only, so no other computer can reach it;
#   - it runs as an ordinary user, not root;
#   - a Groq key is passed only when you want tailoring with --llm:
#     add  --env-file .env  to docker run (the key never enters the image or a command line).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    JOBFIT_API_HOST=0.0.0.0 \
    JOBFIT_API_PORT=8000

WORKDIR /app

# dependencies first, so a code change does not reinstall them
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY jobfit ./jobfit

# uid 1000 = the usual first user in Ubuntu/WSL, so files the API writes in
# the mounted data/ folder stay yours
RUN useradd --create-home --uid 1000 jobfit \
 && mkdir -p /app/data /app/config \
 && chown jobfit /app/data
USER jobfit

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "jobfit.api.server"]