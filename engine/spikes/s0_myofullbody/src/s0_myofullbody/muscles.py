"""Anatomical groups for every MyoFullBody muscle, and a generic mapping check.

The groups are plain anatomy (standard muscle names). Any product taxonomy is
mapped from them elsewhere; `check_mapping` verifies such a mapping is total:
every model muscle is either assigned or listed as unmapped with a reason.
"""

from __future__ import annotations

import re

import mujoco

# (regex on the side-less muscle name, anatomical group). First match wins.
_RULES: list[tuple[str, str]] = [
    # trunk (MyoBack, lumbar spine model)
    (r"rect_abd", "rectus_abdominis"),
    (r"(EO\d|extobl)", "external_oblique"),
    (r"(IO\d|intobl)", "internal_oblique"),
    (r"((IL_|LTpT_|LTpL_).+|ercspn)", "erector_spinae"),
    (r"MF_.+", "multifidus"),
    (r"QL_.+", "quadratus_lumborum"),
    (r"Ps_.+", "psoas_major_lumbar_fascicles"),
    # hip and thigh (Rajagopal 2016)
    (r"glmax\d", "gluteus_maximus"),
    (r"glmed\d", "gluteus_medius"),
    (r"glmin\d", "gluteus_minimus"),
    (r"tfl", "tensor_fasciae_latae"),
    (r"piri", "piriformis"),
    (r"(iliacus|psoas)", "iliopsoas"),
    (r"sart", "sartorius"),
    (r"(recfem|vasint|vaslat|vasmed)", "quadriceps"),
    (r"(bflh|bfsh|semimem|semiten)", "hamstrings"),
    (r"(addbrev|addlong|addmag\w+|grac)", "hip_adductors"),
    # leg
    (r"(gaslat|gasmed)", "gastrocnemius"),
    (r"soleus", "soleus"),
    (r"(tibpost|fdl|fhl)", "deep_posterior_leg"),
    (r"(perbrev|perlong)", "fibularis"),
    (r"(tibant|edl|ehl)", "anterior_leg"),
    # shoulder and arm (MoBL-ARMS)
    (r"PECM1", "pectoralis_major_clavicular"),
    (r"PECM[23]", "pectoralis_major_sternocostal"),
    (r"DELT1", "deltoid_anterior"),
    (r"DELT2", "deltoid_middle"),
    (r"DELT3", "deltoid_posterior"),
    (r"(SUPSP|INFSP|SUBSC|TMIN)", "rotator_cuff"),
    (r"TMAJ", "teres_major"),
    (r"LAT\d", "latissimus_dorsi"),
    (r"CORB", "coracobrachialis"),
    (r"BIC(long|short)", "biceps_brachii"),
    (r"BRA", "brachialis"),
    (r"BRD", "brachioradialis"),
    (r"TRI(long|lat|med)", "triceps_brachii"),
    (r"ANC", "anconeus"),
    (r"SUP", "supinator"),
    (r"(PT|PQ)", "forearm_pronators"),
    (r"(FCR|FCU|PL)", "wrist_flexors"),
    (r"(ECRL|ECRB|ECU)", "wrist_extensors"),
    (r"(FDS\d|FDP\d|FPL)", "extrinsic_finger_flexors"),
    (r"(EDC\d|EDM|EIP|EPL|EPB|APL)", "extrinsic_finger_extensors"),
    (r"(OP|RI\d|LU_RB\d|UI_UB\d)", "hand_intrinsics"),
]
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(g for _, g in _RULES))
_COMPILED = [(re.compile(rf"^(?:{p})$"), g) for p, g in _RULES]


def side_of(name: str) -> str:
    """'l' or 'r'. MoBL right-arm muscles carry no suffix and are right-side."""
    return "l" if name.endswith("_l") else "r"


def base_name(name: str) -> str:
    return re.sub(r"_[lr]$", "", name)


def group_of(name: str) -> str:
    base = base_name(name)
    for rx, group in _COMPILED:
        if rx.match(base):
            return group
    raise KeyError(f"no anatomical group for muscle {name!r}")


def model_muscles(m: mujoco.MjModel) -> list[str]:
    return [m.actuator(i).name for i in range(m.nu) if m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_MUSCLE]


def group_table(m: mujoco.MjModel) -> dict[str, str]:
    return {n: group_of(n) for n in model_muscles(m)}


def check_mapping(model_names: list[str], mapping: dict[str, dict], codes: list[str]) -> dict:
    """Totality and coverage of a muscle -> code mapping.

    ``mapping[muscle] = {"code": str | None, "unmapped_reason": str (when code is None)}``.
    """
    names = set(model_names)
    missing = sorted(names - set(mapping))
    unknown = sorted(set(mapping) - names)
    no_reason = sorted(k for k, v in mapping.items()
                       if v.get("code") is None and not str(v.get("unmapped_reason", "")).strip())
    invalid = sorted(k for k, v in mapping.items() if v.get("code") is not None and v["code"] not in codes)
    per_code = {c: sorted(k for k, v in mapping.items() if k in names and v.get("code") == c) for c in codes}
    covered = [c for c in codes if per_code[c]]
    return {
        "missing": missing,
        "unknown": unknown,
        "unmapped_without_reason": no_reason,
        "invalid_codes": invalid,
        "per_code": per_code,
        "covered_codes": covered,
        "uncovered_codes": [c for c in codes if not per_code[c]],
        "unmapped": sorted(k for k, v in mapping.items() if k in names and v.get("code") is None),
        "total": not (missing or unknown or no_reason or invalid),
    }
