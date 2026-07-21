# syntax=docker/dockerfile:1
# Builds the CPU search engine. The CUDA kernels are not built here -- compiling
# them needs the CUDA toolkit and is done separately (see scripts/build_cuda.sh);
# running them needs an NVIDIA GPU.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code + corpus.
COPY search ./search
COPY parallel ./parallel
COPY data ./data

# Default: run a sample query. Override the query at `docker run`:
#   docker run --rm gpu-mpi-search "rank web pages by incoming links"
ENTRYPOINT ["python", "-m", "search.cli"]
CMD ["staging tiles in shared memory on the gpu"]
