"""
tests/test_unit_converter.py

测试 tools/unit_converter.py 中的函数:
- convert_units: 单位转换
- get_unit_category: 类别检测
- convert_temperature: 温度特殊转换
- list_unit_categories: 列出所有类别
"""

import pytest
from tools.unit_converter import (
    convert_temperature,
    convert_units,
    get_unit_category,
    list_unit_categories,
)


class TestGetUnitCategory:
    def test_length_units(self):
        assert get_unit_category("m") == "length"
        assert get_unit_category("km") == "length"
        assert get_unit_category("nm") == "length"

    def test_mass_units(self):
        assert get_unit_category("kg") == "mass"
        assert get_unit_category("g") == "mass"

    def test_energy_units(self):
        assert get_unit_category("J") == "energy"
        assert get_unit_category("eV") == "energy"

    def test_unknown_unit(self):
        assert get_unit_category("unknown_unit") is None

    def test_alias_resolution(self):
        assert get_unit_category("meters") is not None
        assert get_unit_category("kilograms") is not None


class TestConvertTemperature:
    def test_kelvin_to_celsius(self):
        result = convert_temperature(273.15, "K", "C")
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_celsius_to_kelvin(self):
        result = convert_temperature(0.0, "C", "K")
        assert result == pytest.approx(273.15, abs=1e-6)

    def test_celsius_to_fahrenheit(self):
        result = convert_temperature(100.0, "C", "F")
        assert result == pytest.approx(212.0, abs=1e-6)

    def test_fahrenheit_to_celsius(self):
        result = convert_temperature(32.0, "F", "C")
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_kelvin_to_fahrenheit(self):
        result = convert_temperature(273.15, "K", "F")
        assert result == pytest.approx(32.0, abs=1e-6)

    def test_same_unit(self):
        assert convert_temperature(100.0, "C", "celsius") == 100.0
        assert convert_temperature(300.0, "K", "kelvin") == 300.0


class TestConvertUnits:
    def test_length_conversion(self):
        result = convert_units(1000.0, "m", "km")
        assert result["result"] == pytest.approx(1.0)

    def test_length_inverse(self):
        result = convert_units(1.0, "km", "m")
        assert result["result"] == pytest.approx(1000.0)

    def test_mass_conversion(self):
        result = convert_units(1000.0, "g", "kg")
        assert result["result"] == pytest.approx(1.0)

    def test_energy_ev_to_joule(self):
        result = convert_units(1.0, "eV", "J")
        assert result["result"] == pytest.approx(1.602176634e-19, rel=1e-6)

    def test_temperature_conversion(self):
        result = convert_units(0.0, "C", "K")
        assert result["result"] == pytest.approx(273.15, abs=1e-6)

    def test_incompatible_units(self):
        result = convert_units(1.0, "m", "kg")
        assert "error" in result

    def test_unknown_from_unit(self):
        result = convert_units(1.0, "fake_unit", "m")
        assert "error" in result
        assert "supported_categories" in result

    def test_formula_field(self):
        result = convert_units(1.0, "m", "cm")
        assert "formula" in result
        assert "100" in result["formula"]

    def test_alias_units(self):
        result = convert_units(1.0, "meters", "cm")
        assert result["result"] == pytest.approx(100.0)


class TestListUnitCategories:
    def test_returns_all_categories(self):
        result = list_unit_categories()
        categories = result["categories"]
        assert "length" in categories
        assert "mass" in categories
        assert "time" in categories
        assert "energy" in categories
        assert "temperature" in categories

    def test_category_has_units(self):
        result = list_unit_categories()
        assert len(result["categories"]["length"]) > 0
        assert "m" in result["categories"]["length"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
