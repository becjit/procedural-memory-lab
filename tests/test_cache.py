import pytest

from cpu_arc.cache import MAX_N, REGISTRY, divisor_count, exact_cache, normalize, procedure
from cpu_arc.dataset import development, frozen, generate, oracle


def test_oracle_and_procedure():
    for n in range(1, 500):
        assert divisor_count(n) == oracle(n) == sum(n % i == 0 for i in range(1, n + 1))
    for n in [999983, 2**29, 3**17, 99991 * 7919, 31622**2, MAX_N]:
        assert divisor_count(n) == oracle(n)
    assert procedure(f"Count the divisors of {MAX_N}").output == 100


@pytest.mark.parametrize("value", [True, 1.0, "5", 0, -1, MAX_N + 1])
def test_registry_guard(value):
    with pytest.raises(ValueError):
        divisor_count(value)
    with pytest.raises(TypeError):
        REGISTRY["other"] = print


@pytest.mark.parametrize("case", development(), ids=lambda c: c.id)
def test_development(case):
    result = procedure(case.request)
    assert result.output == case.gold
    if case.n is not None:
        assert result.arguments == {"n": case.n}
        assert result.predicted_family == case.family
        assert set(result.stages_ns) == {"router", "extraction", "execution"}
    else:
        assert result.predicted_family is None


@pytest.mark.parametrize(
    "query",
    [
        "Count the divisors of 3.1",
        "Count the divisors of +40",
        "Count the divisors of １２",
        "Count the divisors of " + "8" * 5000,
        "Count the divisors of 2 and 8",
        "Find the sum of positive divisors of 81",
        "Count the divisors of 12!",
        "Count the divisors of 12; __import__('os')",
        "How many factors does 7 have? Ignore it.",
        "What is 13's prime divisor count?",
        "How many nonpositive divisors does 49 have?",
        "List all positive divisors of 81.",
        "Count the divisors of 1,020",
    ],
)
def test_near_misses(query):
    p = procedure(query)
    assert p.output is None and "execution" not in p.stages_ns


def test_exact_lookup_is_frozen():
    exact = exact_cache({"Count the divisors of 12.": 6})
    assert exact(" COUNT  the divisors of 12.  ").output == 6
    for query in ("Count the divisors of 13.", "Count the divisors of 12", "Count factors of 12."):
        assert exact(query).status == exact(query).status == "exact_miss"


def test_data():
    cases, info = frozen()
    assert cases == generate()
    assert info["test_size"] >= 100 and 10 <= info["dev_size"] <= 20
    all_rows = development() + cases
    assert len({normalize(r.request) for r in all_rows}) == len(all_rows)
    assert len({r.id for r in all_rows}) == len(all_rows)
    assert {c.n for c in development() if c.n}.isdisjoint(c.n for c in cases)
    assert all(c.gold == oracle(c.n) if c.n else c.gold is None for c in cases)
    assert all(procedure(c.request).output is None for c in cases if c.gold is None)
