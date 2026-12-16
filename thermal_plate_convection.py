"""
حساب معامل انتقال الحرارة بالحمل الخارجي (h_avg) ومعدل انتقال الحرارة (Q)
على صفيحة مستوية (Flat Plate Forced Convection).
"""

import math
from typing import Dict, Tuple

ABSOLUTE_ZERO_C = -273.15


def validate_inputs(
    length_m: float,
    width_m: float,
    velocity_ms: float,
    t_surface_c: float,
    t_ambient_c: float,
    kinematic_viscosity_m2s: float,
    thermal_conductivity_wmk: float,
    prandtl_number: float,
) -> None:
    """التحقق من صحة المدخلات الهندسية ورفض القيم السالبة أو الصفرية أو خارج الحدود."""
    positive_bounds = [
        ("طول الصفيحة (L)", length_m, 1e-6, 1000.0),
        ("عرض الصفيحة (W)", width_m, 1e-6, 1000.0),
        ("سرعة المائع (U)", velocity_ms, 1e-6, 500.0),
        ("اللزوجة الكينماتيكية (nu)", kinematic_viscosity_m2s, 1e-12, 1.0),
        ("الموصلية الحرارية (k)", thermal_conductivity_wmk, 1e-5, 1000.0),
        ("رقم براندتل (Pr)", prandtl_number, 1e-4, 10000.0),
    ]
    for label, val, min_val, max_val in positive_bounds:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"قيمة {label} يجب أن تكون رقماً حقيقياً صحيحاً.")
        if val <= 0:
            raise ValueError(f"قيمة {label} ({val}) غير صالحة: يجب أن تكون أكبر من الصفر.")
        if val < min_val or val > max_val:
            raise ValueError(f"قيمة {label} ({val}) خارج الحدود المسموحة [{min_val}, {max_val}].")

    for temp_label, temp_c in [("درجة حرارة السطح (Ts)", t_surface_c), ("درجة حرارة المائع (T_inf)", t_ambient_c)]:
        if isinstance(temp_c, bool) or not isinstance(temp_c, (int, float)) or not math.isfinite(temp_c):
            raise ValueError(f"قيمة {temp_label} يجب أن تكون رقماً حقيقياً صحيحاً.")
        if temp_c < ABSOLUTE_ZERO_C:
            raise ValueError(f"قيمة {temp_label} ({temp_c} C) أقل من الصفر المطلق (-273.15 C).")


def calculate_reynolds(velocity_ms: float, length_m: float, kinematic_viscosity_m2s: float) -> float:
    """حساب رقم رينولدز عند نهاية الصفيحة: Re_L = (U * L) / nu."""
    return (velocity_ms * length_m) / kinematic_viscosity_m2s


def calculate_nusselt(reynolds_l: float, prandtl_number: float) -> Tuple[float, str]:
    """
    حساب متوسط رقم نسلت (Nu_avg) وتحديد نوع الجريان:
    - Re_L < 500,000 -> Nu_avg = 0.664 * Re_L^0.5 * Pr^(1/3)
    - Re_L >= 500,000 -> Nu_avg = 0.037 * Re_L^0.8 * Pr^(1/3)
    """
    pr_factor = prandtl_number ** (1.0 / 3.0)
    if reynolds_l < 500_000.0:
        return 0.664 * (reynolds_l ** 0.5) * pr_factor, "صفائحي (Laminar)"
    return 0.037 * (reynolds_l ** 0.8) * pr_factor, "مضطرب (Turbulent)"


def solve_convection(
    length_m: float,
    width_m: float,
    velocity_ms: float,
    t_surface_c: float,
    t_ambient_c: float,
    kinematic_viscosity_m2s: float,
    thermal_conductivity_wmk: float,
    prandtl_number: float,
) -> Dict[str, object]:
    """حساب Re_L و Nu_avg و معامل الحمل h_avg ومعدل انتقال الحرارة Q مع الوحدات."""
    validate_inputs(
        length_m=length_m,
        width_m=width_m,
        velocity_ms=velocity_ms,
        t_surface_c=t_surface_c,
        t_ambient_c=t_ambient_c,
        kinematic_viscosity_m2s=kinematic_viscosity_m2s,
        thermal_conductivity_wmk=thermal_conductivity_wmk,
        prandtl_number=prandtl_number,
    )

    re_l = calculate_reynolds(velocity_ms, length_m, kinematic_viscosity_m2s)
    nu_avg, regime = calculate_nusselt(re_l, prandtl_number)
    h_avg = (nu_avg * thermal_conductivity_wmk) / length_m
    area_m2 = length_m * width_m
    heat_rate_w = h_avg * area_m2 * (t_surface_c - t_ambient_c)

    return {
        "regime": regime,
        "reynolds_l": re_l,
        "nusselt_avg": nu_avg,
        "h_avg_w_m2k": h_avg,
        "area_m2": area_m2,
        "heat_rate_w": heat_rate_w,
    }


def run_verification_cases() -> None:
    """تشغيل مثالين معروفَي الحل مع الناتج المتوقع، واختبار المدخلات الخاطئة."""
    case1 = solve_convection(
        length_m=1.0,
        width_m=1.0,
        velocity_ms=2.0,
        t_surface_c=80.0,
        t_ambient_c=20.0,
        kinematic_viscosity_m2s=1.5e-5,
        thermal_conductivity_wmk=0.026,
        prandtl_number=0.71,
    )
    print("=== مثال التحقق 1 (جريان صفائحي) ===")
    print(f"المدخلات: L=1.0 m, W=1.0 m, U=2.0 m/s, Ts=80.0 C, T_inf=20.0 C, nu=1.5e-5 m^2/s, k=0.026 W/(m*K), Pr=0.71")
    print(f"الجريان: {case1['regime']} | Re_L = {case1['reynolds_l']:.2f} (المتوقع: 133333.33)")
    print(f"Nu_avg = {case1['nusselt_avg']:.2f} (المتوقع: ~216.34)")
    print(f"h_avg = {case1['h_avg_w_m2k']:.2f} W/(m^2*K) (المتوقع: ~5.62 W/(m^2*K))")
    print(f"Q = {case1['heat_rate_w']:.2f} W (المتوقع: ~337.49 W)\n")

    case2 = solve_convection(
        length_m=2.0,
        width_m=1.5,
        velocity_ms=10.0,
        t_surface_c=100.0,
        t_ambient_c=25.0,
        kinematic_viscosity_m2s=1.5e-5,
        thermal_conductivity_wmk=0.026,
        prandtl_number=0.71,
    )
    print("=== مثال التحقق 2 (جريان مضطرب) ===")
    print(f"المدخلات: L=2.0 m, W=1.5 m, U=10.0 m/s, Ts=100.0 C, T_inf=25.0 C, nu=1.5e-5 m^2/s, k=0.026 W/(m*K), Pr=0.71")
    print(f"الجريان: {case2['regime']} | Re_L = {case2['reynolds_l']:.2f} (المتوقع: 1333333.33)")
    print(f"Nu_avg = {case2['nusselt_avg']:.2f} (المتوقع: ~2639.06)")
    print(f"h_avg = {case2['h_avg_w_m2k']:.2f} W/(m^2*K) (المتوقع: ~34.31 W/(m^2*K))")
    print(f"Q = {case2['heat_rate_w']:.2f} W (المتوقع: ~7719.25 W)\n")

    print("=== اختبار المدخلات غير الصالحة ===")
    invalid_inputs = [
        ("قيمة سالبة", dict(length_m=-1.0, width_m=1.0, velocity_ms=2.0, t_surface_c=80.0, t_ambient_c=20.0, kinematic_viscosity_m2s=1.5e-5, thermal_conductivity_wmk=0.026, prandtl_number=0.71)),
        ("قيمة صفر", dict(length_m=1.0, width_m=1.0, velocity_ms=0.0, t_surface_c=80.0, t_ambient_c=20.0, kinematic_viscosity_m2s=1.5e-5, thermal_conductivity_wmk=0.026, prandtl_number=0.71)),
        ("خارج الحدود", dict(length_m=2500.0, width_m=1.0, velocity_ms=2.0, t_surface_c=80.0, t_ambient_c=20.0, kinematic_viscosity_m2s=1.5e-5, thermal_conductivity_wmk=0.026, prandtl_number=0.71)),
    ]
    for label, params in invalid_inputs:
        try:
            solve_convection(**params)
        except ValueError as err:
            print(f"[{label}] -> {err}")


if __name__ == "__main__":
    run_verification_cases()
