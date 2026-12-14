PYTHON ?= python3.11
.PHONY: test smoke audit loads docker-m2
test:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests

smoke:
	$(PYTHON) -m m2

audit:
	$(PYTHON) -m m2 --split audit

loads:
	@for i in 1 2 3; do $(PYTHON) -m m2 || exit 1; done

docker-m2:
	docker build --progress=plain -f Dockerfile.m2 -t cpu-arc:m2 .
	mkdir -p artifacts
	@set -e; run=m2-docker-$$(date -u +%Y%m%dT%H%M%SZ); \
	docker run --rm --network none --memory=512m --cpus=1 --read-only \
		--user "$$(id -u):$$(id -g)" -v "$$PWD/artifacts:/app/artifacts" \
		cpu-arc:m2 --run-id "$$run"; \
	$(PYTHON) -m m2 --run-id "$$run-native"; \
	$(PYTHON) tools/verify_m2.py "artifacts/$$run-native" "artifacts/$$run"

.PHONY: test-pilot pilot docker-pilot
test-pilot:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests pilot_tests

pilot:
	$(PYTHON) -m pilot

docker-pilot:
	docker build --progress=plain -f Dockerfile.pilot -t cpu-arc:pilot .
	mkdir -p artifacts
	@set -e; run=pilot-docker-$$(date -u +%Y%m%dT%H%M%SZ); \
	docker run --rm --network none --memory=512m --cpus=1 --read-only \
		--user "$$(id -u):$$(id -g)" -v "$$PWD/artifacts:/app/artifacts" \
		cpu-arc:pilot --run-id "$$run"; \
	$(PYTHON) -m pilot --run-id "$$run-native"; \
	$(PYTHON) tools/verify_pilot.py "artifacts/$$run-native" "artifacts/$$run"

.PHONY: test-canary canary-preflight canary-rehearse
test-canary:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests pilot_tests canary_tests

canary-preflight:
	$(PYTHON) -m canary preflight

canary-rehearse:
	$(PYTHON) -m canary rehearse

.PHONY: test-learning docker-learning
test-learning:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests pilot_tests canary_tests learning_tests

docker-learning:
	docker build --progress=plain -f Dockerfile.learning -t cpu-arc:learning .
	mkdir -p artifacts
	@set -e; run=$$(mktemp -d "$$PWD/artifacts/learning-docker-XXXXXX"); \
	echo "$$run"; \
	docker run --rm --network none --cpus=1 --memory=512m --pids-limit=32 \
		--read-only --cap-drop ALL --security-opt no-new-privileges \
		--user "$$(id -u):$$(id -g)" -v "$$run:/app/artifacts" cpu-arc:learning

.PHONY: test-semantic semantic-benchmark
test-semantic:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests pilot_tests canary_tests learning_tests semantic_tests

semantic-benchmark:
	$(PYTHON) -m semantic --model bge

.PHONY: docker-semantic
docker-semantic:
	docker build --progress=plain -f Dockerfile.learning -t cpu-arc:learning .
	mkdir -p artifacts
	@set -e; run=$$(mktemp -d "$$PWD/artifacts/semantic-docker-XXXXXX"); \
	echo "$$run"; \
	docker run --rm --network none --cpus=1 --memory=512m --pids-limit=32 \
		--read-only --cap-drop ALL --security-opt no-new-privileges \
		--user "$$(id -u):$$(id -g)" -v "$$PWD/semantic:/app/semantic:ro" \
		-v "$$PWD/procedures/generated/tracking_lookup/v2:/app/procedures/generated/tracking_lookup/v2:ro" \
		-v "$$run:/app/artifacts" --entrypoint python cpu-arc:learning \
		-m semantic --model lexical --output /app/artifacts/results

.PHONY: demo test-experiment
demo:
	$(PYTHON) -m experiment --config configs/mock.yaml

test-experiment:
	$(PYTHON) -m cpu_arc.dataset
	$(PYTHON) -m pytest -q tests procedural_memory_m2_handoff/tests pilot_tests canary_tests learning_tests semantic_tests experiment_tests
