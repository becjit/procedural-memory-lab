FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5 AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY m2/*.py m2/
COPY m2/data/ m2/data/
COPY procedural_memory_m2_handoff/tools/score_results.py procedural_memory_m2_handoff/tools/

FROM base AS test
COPY requirements-test.txt pyproject.toml ./
RUN python -m pip install --no-cache-dir -r requirements-test.txt
COPY cpu_arc/*.py cpu_arc/
COPY data/*.json data/*.jsonl data/
COPY experiment.toml ./
COPY tests/ tests/
COPY procedural_memory_m2_handoff/tests/ procedural_memory_m2_handoff/tests/
RUN --network=none python -m cpu_arc.dataset && python -m pytest -q -p no:cacheprovider tests procedural_memory_m2_handoff/tests && touch /verified

FROM base AS runtime
COPY --from=test /verified /verified
RUN mkdir artifacts && chown 10001:10001 artifacts
USER 10001:10001
ENTRYPOINT ["python", "-m", "m2"]
