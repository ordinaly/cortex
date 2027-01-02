from __future__ import annotations
import json
import pytest

try:
    from cortex import Cortex, NATIVE_AVAILABLE, native_version
except Exception:
    NATIVE_AVAILABLE = False

pytestmark = pytest.mark.skipif(not NATIVE_AVAILABLE, reason="native Rust extension not built")


def test_smoke_api():
    m = Cortex(dim=3, budget=4)
    r = m.step([0.0, 0.0, 0.0], 1.0)
    assert r.stored == 1
    assert 0 <= r.prediction <= 1
    s = json.loads(m.snapshot_json())
    assert s["t"] == 1
    assert native_version()


def test_zero_refresh_interval_is_a_configuration_error():
    with pytest.raises(ValueError, match="refresh_every_active"):
        Cortex(dim=2, config_json=json.dumps({"refresh_every_active": 0}))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("invalid_outcome", [False, True])
def test_nonfinite_step_does_not_modify_trained_state(value, invalid_outcome):
    model = Cortex(dim=2)
    model.step([0.0, 0.0], 1.0)
    before = json.loads(model.snapshot_json())
    x, y = ([0.0, 0.0], value) if invalid_outcome else ([value, 0.0], 1.0)
    with pytest.raises(ValueError, match="finite"):
        model.step(x, y)
    assert json.loads(model.snapshot_json()) == before
    assert 0 <= model.step([0.0, 0.0], None).prediction <= 1
    assert json.loads(model.snapshot_json())["t"] == 2
