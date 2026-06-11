"""
科学单位转换工具。

使用 verl 的 @function_tool 装饰器实现无状态单位转换。

功能:
- convert_units: 在科学单位之间进行转换
- list_unit_categories: 列出支持的单位类别
"""

from typing import Optional

try:
    from verl.tools.function_tool import function_tool
except ImportError:

    def function_tool(func):
        return func


# 单位转换系数 (以 SI 单位为基准)
UNIT_CONVERSIONS: dict[str, dict[str, float]] = {
    "length": {
        "m": 1.0,
        "meter": 1.0,
        "km": 1000.0,
        "kilometer": 1000.0,
        "cm": 0.01,
        "centimeter": 0.01,
        "mm": 0.001,
        "millimeter": 0.001,
        "um": 1e-6,
        "micron": 1e-6,
        "nm": 1e-9,
        "nanometer": 1e-9,
        "angstrom": 1e-10,
        "A": 1e-10,
        "in": 0.0254,
        "inch": 0.0254,
        "ft": 0.3048,
        "foot": 0.3048,
        "mi": 1609.344,
        "mile": 1609.344,
        "au": 1.496e11,
        "astronomical_unit": 1.496e11,
        "ly": 9.461e15,
        "light_year": 9.461e15,
        "pc": 3.086e16,
        "parsec": 3.086e16,
    },
    "mass": {
        "kg": 1.0,
        "kilogram": 1.0,
        "g": 0.001,
        "gram": 0.001,
        "mg": 1e-6,
        "milligram": 1e-6,
        "ug": 1e-9,
        "ton": 1000.0,
        "lb": 0.453592,
        "pound": 0.453592,
        "oz": 0.0283495,
        "ounce": 0.0283495,
        "amu": 1.660539e-27,
        "u": 1.660539e-27,
        "solar_mass": 1.989e30,
        "M_sun": 1.989e30,
    },
    "time": {
        "s": 1.0,
        "second": 1.0,
        "min": 60.0,
        "minute": 60.0,
        "h": 3600.0,
        "hour": 3600.0,
        "day": 86400.0,
        "year": 31557600.0,
        "yr": 31557600.0,
        "ms": 0.001,
        "millisecond": 0.001,
        "us": 1e-6,
        "microsecond": 1e-6,
        "ns": 1e-9,
        "nanosecond": 1e-9,
    },
    "energy": {
        "J": 1.0,
        "joule": 1.0,
        "kJ": 1000.0,
        "eV": 1.602176634e-19,
        "electronvolt": 1.602176634e-19,
        "MeV": 1.602176634e-13,
        "GeV": 1.602176634e-10,
        "cal": 4.184,
        "calorie": 4.184,
        "kcal": 4184.0,
        "Wh": 3600.0,
        "kWh": 3.6e6,
        "erg": 1e-7,
        "hartree": 4.359744e-18,
        "Hartree": 4.359744e-18,
    },
    "pressure": {
        "Pa": 1.0,
        "pascal": 1.0,
        "kPa": 1000.0,
        "MPa": 1e6,
        "bar": 1e5,
        "atm": 101325.0,
        "atmosphere": 101325.0,
        "mmHg": 133.322,
        "torr": 133.322,
        "psi": 6894.76,
    },
    "temperature": {
        # 温度使用特殊转换公式 (K 为基准)
        "K": "K",
        "kelvin": "K",
        "C": "C",
        "celsius": "C",
        "F": "F",
        "fahrenheit": "F",
    },
    "force": {
        "N": 1.0,
        "newton": 1.0,
        "kN": 1000.0,
        "dyne": 1e-5,
        "lbf": 4.44822,
    },
    "power": {
        "W": 1.0,
        "watt": 1.0,
        "kW": 1000.0,
        "MW": 1e6,
        "GW": 1e9,
        "hp": 745.7,
        "horsepower": 745.7,
    },
}

# 别名映射
ALIASES: dict[str, str] = {
    "meters": "m",
    "grams": "g",
    "kilograms": "kg",
    "seconds": "s",
    "minutes": "min",
    "hours": "h",
    "joules": "J",
    "watts": "W",
    "pascals": "Pa",
    "newtons": "N",
    "volts": "V",
    "amperes": "A",
}


def get_unit_category(unit: str) -> str | None:
    """找到单位所属的类别。"""
    unit = unit.lower().strip()
    unit = ALIASES.get(unit, unit)

    for category, units in UNIT_CONVERSIONS.items():
        if unit in units:
            return category
    return None


def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """温度特殊转换。"""
    if from_unit in ("K", "kelvin") and to_unit in ("C", "celsius"):
        return value - 273.15
    if from_unit in ("C", "celsius") and to_unit in ("K", "kelvin"):
        return value + 273.15
    if from_unit in ("K", "kelvin") and to_unit in ("F", "fahrenheit"):
        return (value - 273.15) * 9 / 5 + 32
    if from_unit in ("F", "fahrenheit") and to_unit in ("K", "kelvin"):
        return (value - 32) * 5 / 9 + 273.15
    if from_unit in ("C", "celsius") and to_unit in ("F", "fahrenheit"):
        return value * 9 / 5 + 32
    if from_unit in ("F", "fahrenheit") and to_unit in ("C", "celsius"):
        return (value - 32) * 5 / 9
    if from_unit in ("K", "kelvin") and to_unit in ("K", "kelvin"):
        return value
    if from_unit in ("C", "celsius") and to_unit in ("C", "celsius"):
        return value
    if from_unit in ("F", "fahrenheit") and to_unit in ("F", "fahrenheit"):
        return value
    raise ValueError(
        f"Cannot convert {from_unit} to {to_unit}"
    )


@function_tool
def convert_units(
    value: float,
    from_unit: str,
    to_unit: str,
) -> dict:
    """在科学单位之间进行数值转换。

    支持的单位类别: length (长度), mass (质量), time (时间), energy (能量),
    pressure (压力), temperature (温度), force (力), power (功率).

    Args:
        value: 要转换的数值
        from_unit: 源单位，如 "m", "kg", "J", "atm"
        to_unit: 目标单位，如 "km", "g", "eV", "Pa"

    Returns:
        dict: {"result": float, "from": str, "to": str, "formula": str}
    """
    from_unit_norm = from_unit.lower().strip()
    to_unit_norm = to_unit.lower().strip()
    from_unit_norm = ALIASES.get(from_unit_norm, from_unit_norm)
    to_unit_norm = ALIASES.get(to_unit_norm, to_unit_norm)

    # 温度特殊处理
    cat = get_unit_category(from_unit_norm)
    if cat == "temperature":
        result = convert_temperature(value, from_unit_norm, to_unit_norm)
        return {
            "result": result,
            "from": from_unit,
            "to": to_unit,
            "formula": f"{value} {from_unit} = {result} {to_unit}",
        }

    if cat is None:
        return {
            "error": f"Unknown unit: {from_unit}",
            "result": value,
            "supported_categories": list(UNIT_CONVERSIONS.keys()),
        }

    to_cat = get_unit_category(to_unit_norm)
    if cat != to_cat:
        return {
            "error": f"Cannot convert {cat} ({from_unit}) to {to_cat} ({to_unit})",
            "result": value,
        }

    si_value = value * UNIT_CONVERSIONS[cat][from_unit_norm]
    result = si_value / UNIT_CONVERSIONS[cat][to_unit_norm]

    return {
        "result": result,
        "from": from_unit,
        "to": to_unit,
        "si_value": si_value,
        "formula": f"{value} {from_unit} = {result:.6g} {to_unit}",
    }


@function_tool
def list_unit_categories() -> dict:
    """列出所有支持的单位转换类别。

    Returns:
        dict: {"categories": dict[str, list[str]]}
    """
    categories = {}
    for cat, units in UNIT_CONVERSIONS.items():
        categories[cat] = sorted(units.keys())
    return {"categories": categories}
