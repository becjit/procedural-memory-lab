FROM python:3.11.11-slim-bookworm AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY cpu_arc/*.py cpu_arc/
COPY data/*.json data/*.jsonl data/
COPY experiment.toml ./

FROM base AS test
COPY requirements-test.txt ./
RUN python -m pip install --no-cache-dir -r requirements-test.txt
COPY pyproject.toml ./
COPY tests/*.py tests/
RUN python -m cpu_arc.dataset && python -m pytest -q -p no:cacheprovider && touch /verified

FROM base AS runtime
COPY --from=test /verified /verified
RUN mkdir artifacts && chown 10001:10001 artifacts
USER 10001:10001
ENTRYPOINT ["python", "-m", "cpu_arc"]
