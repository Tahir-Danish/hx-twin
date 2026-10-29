"""The citation rule is enforced by tests."""
import pytest
import yaml

from hxtwin.params import ParamError, Params


def test_real_params_load_and_are_complete():
    rows = Params().register()
    assert len(rows) > 30
    assert all(r["status"] in {"cited", "derived", "assumption"} for r in rows)


def test_property_tables_are_consistent():
    P = Params()
    n = len(P["water_table.T_C"])
    for name in ("rho_kg_m3", "cp_J_kgK", "k_W_mK", "mu_Pa_s"):
        assert len(P[f"water_table.{name}"]) == n
    assert P["water_table.T_C"] == sorted(P["water_table.T_C"])
    assert len(P["r134a_table.T_F"]) == len(P["r134a_table.psat_psia"])


def test_every_day_has_a_known_role_and_a_plug_count():
    P = Params()
    roles = {"development", "calibration", "test_a", "test_b", "drift", "confounder"}
    days = {r["parameter"]: r["value"] for r in P.register() if r["parameter"].startswith("days.")}
    assert len(days) >= 30
    for spec in days.values():
        assert spec["role"] in roles
        assert 0 <= spec["plugged"] < P["condenser.n_tubes"]
    assert sum(1 for s in days.values() if s["role"] == "calibration") == 1


def _write(tmp_path, data):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


GOOD = {"value": 1.0, "unit": "m", "source": "A real source description", "status": "assumption", "verified": False}


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GOOD.items() if k != "source"},
    {**GOOD, "status": "guess"},
    {**GOOD, "verified": "yes"},
    {**GOOD, "source": "TODO find source"},
    {**GOOD, "source": "x"},
])
def test_bad_entries_rejected(tmp_path, bad):
    with pytest.raises(ParamError):
        Params(_write(tmp_path, {"g": {"x": bad}}))


def test_range_must_be_ordered(tmp_path):
    with pytest.raises(ParamError):
        Params(_write(tmp_path, {"g": {"x_range": {**GOOD, "value": [5, 1]}}}))
