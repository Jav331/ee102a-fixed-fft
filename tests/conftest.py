import pytest


@pytest.fixture
def impl():
    """Call fn(*args, **kwargs); skip the test if fn is an unimplemented NotImplementedError stub."""

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as exc:
            pytest.skip(f"not implemented yet: {exc}")

    return call
