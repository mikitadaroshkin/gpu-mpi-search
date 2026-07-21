# Convenience targets. See the README for the full story.

PY ?= python

.PHONY: help install install-rerank test search eval eval-rerank parallel cuda docker clean

help:
	@echo "Targets:"
	@echo "  install         install core runtime + dev deps"
	@echo "  install-rerank  add torch + transformers for neural reranking"
	@echo "  test            run the pytest suite"
	@echo "  search          run a sample BM25 query"
	@echo "  eval            retrieval metrics over the labelled query set"
	@echo "  eval-rerank     retrieval metrics with the cross-encoder reranker"
	@echo "  parallel        run the data-parallel scoring benchmark"
	@echo "  cuda            compile the tiled CUDA kernels with nvcc (needs CUDA toolkit)"
	@echo "  docker          build the search-engine image"

install:
	$(PY) -m pip install -r requirements-dev.txt

install-rerank:
	$(PY) -m pip install -r requirements-rerank.txt

test:
	$(PY) -m pytest -q

search:
	$(PY) -m search.cli "staging tiles in shared memory on the gpu"

eval:
	$(PY) -m search.evaluate -k 5

eval-rerank:
	$(PY) -m search.evaluate -k 5 --rerank

parallel:
	$(PY) -m parallel.run_parallel

cuda:
	bash scripts/build_cuda.sh

docker:
	docker build -t gpu-mpi-search .

clean:
	$(MAKE) -C cuda clean
	rm -rf .pytest_cache **/__pycache__
