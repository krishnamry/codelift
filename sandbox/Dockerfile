FROM mcr.microsoft.com/devcontainers/python:3.11

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install nodejs, npm, and pyright
RUN apt-get update && \
    apt-get install -y --no-install-recommends nodejs npm && \
    npm install -g pyright && \
    rm -rf /var/lib/apt/lists/*

# Create and populate /opt/venv-old
RUN python3 -m venv /opt/venv-old && \
    /opt/venv-old/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv-old/bin/pip install --no-cache-dir "openai==0.28.1" pytest pytest-json-report click python-dotenv termcolor

# Create and populate /opt/venv-new
RUN python3 -m venv /opt/venv-new && \
    /opt/venv-new/bin/pip install --no-cache-dir --upgrade pip && \
<<<<<<< HEAD
    /opt/venv-new/bin/pip install --no-cache-dir "openai==1.0.0" pytest pytest-cov && \
=======
    /opt/venv-new/bin/pip install --no-cache-dir "openai>=1.0.0" pytest pytest-cov pytest-json-report click python-dotenv termcolor && \
>>>>>>> origin/main
    ln -sf $(which pyright) /opt/venv-new/bin/pyright

# Ensure read and execute permissions for arbitrary UID/GID
RUN chmod -R a+rwx /opt/venv-old /opt/venv-new

WORKDIR /workspace
CMD ["sleep", "infinity"]
