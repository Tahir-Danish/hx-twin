"""Unit conversions (NIST SP 811) and property tables (Çengel Tables A-9, A-10E). Written before the code."""
import numpy as np
import pytest

from hxtwin import properties, units


def test_fahrenheit_to_celsius_fixed_points():
    assert units.f_to_c(32.0) == pytest.approx(0.0)
    assert units.f_to_c(212.0) == pytest.approx(100.0)
    assert units.f_to_c(np.array([50.0, 77.0])) == pytest.approx([10.0, 25.0])


def test_temperature_difference_in_kelvin():
    assert units.delta_f_to_k(9.0) == pytest.approx(5.0)


def test_gallons_per_minute_to_cubic_metres_per_second():
    # 1 US gpm = 3.785412e-3 m³ / 60 s = 6.30902e-5 m³/s
    assert units.gpm_to_m3_s(1.0) == pytest.approx(6.30902e-5, rel=1e-6)
    assert units.gpm_to_m3_s(268.0) == pytest.approx(0.016908, rel=1e-4)


def test_psig_to_absolute_pascal():
    assert units.psig_to_pa_abs(0.0) == pytest.approx(101325.0)
    assert units.psig_to_pa_abs(100.0) == pytest.approx(101325.0 + 689475.7)


@pytest.mark.parametrize("t, rho, cp, k, mu", [
    (20.0, 998.0, 4182.0, 0.598, 1.002e-3),     # Table A-9 rows, reproduced exactly at tabulated points
    (30.0, 996.0, 4178.0, 0.615, 0.798e-3),
])
def test_water_properties_at_table_points(t, rho, cp, k, mu):
    w = properties.water(t)
    assert w["rho"] == pytest.approx(rho)
    assert w["cp"] == pytest.approx(cp)
    assert w["k"] == pytest.approx(k)
    assert w["mu"] == pytest.approx(mu)


def test_water_properties_interpolate_linearly_and_vectorise():
    w = properties.water(np.array([22.5, 27.5]))
    assert w["rho"] == pytest.approx([(998.0 + 997.0) / 2, (997.0 + 996.0) / 2])


def test_water_properties_refuse_extrapolation():
    with pytest.raises(ValueError):
        properties.water(55.0)


def test_r134a_saturation_temperature_at_table_points():
    # Table A-10E: 100 °F at 138.9 psia
    p_pa = 138.9 * 6894.757
    assert properties.r134a_tsat_C(p_pa) == pytest.approx(units.f_to_c(100.0), abs=1e-6)


def test_dittus_boelter_property_factor_rises_with_temperature():
    # psi = k^0.6 cp^0.4 mu^-0.4: warmer water is less viscous, so h_i is higher at the same mass flow
    assert properties.dittus_boelter_factor(30.0) > properties.dittus_boelter_factor(20.0)
