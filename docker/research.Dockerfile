# Research / dev environment: Python 3.11 + the pinned CPU research, backend, and dev deps.
#
# The repo is NOT copied into the image: docker-compose.yml bind-mounts it at /workspace, so
# edits on the host are live and results/, runs/, artifacts/ stay on the host. The image only
# changes when a requirements file, pyproject.toml, or this Dockerfile changes.
#
# CPU only. Real benchmark sweeps still run on a GPU (docs/COLAB_SPRINT3_RUNBOOK.md); CPU rows
# would block GPU runs of the same conditions (SweepKey has no device).

# Pinned to the exact interpreter the requirements were compiled for (`--python-version 3.11`).
FROM python:3.11.18-slim-bookworm

# git: runs record the git SHA (research/common/config.py get_git_sha).
# make: `make lint` / `make test` inside the container.
# libglib2.0-0, libgomp1: runtime libs for opencv-python-headless and torch CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git make libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace \
    MPLBACKEND=Agg

WORKDIR /tmp/build
COPY requirements-research-cpu.txt requirements-backend.txt pyproject.toml ./
# Same install as .github/workflows/ci.yml, minus the editable package: the source arrives via
# the bind mount and PYTHONPATH. Dev tools are read from pyproject.toml so pins live in one place.
RUN python -c "import tomllib; d = tomllib.load(open('pyproject.toml', 'rb')); \
print('\n'.join(d['project']['optional-dependencies']['dev']))" > requirements-dev.txt \
    && pip install -r requirements-research-cpu.txt -r requirements-backend.txt -r requirements-dev.txt \
    && rm -rf /tmp/build

# Run as the host user so files written into the bind mount are not root-owned.
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" app \
    && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash app \
    && mkdir -p /home/app/.cache \
    && chown app:app /home/app/.cache
USER app
WORKDIR /workspace

CMD ["bash"]
