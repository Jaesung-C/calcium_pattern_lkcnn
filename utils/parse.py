import numpy as np


def parse_V_set(V_set):
    """Convert V values to compact tag, e.g. [1e5,1e6,inf] -> 'V56inf'."""
    V_set_sorted = sorted(V_set, key=lambda x: float("inf") if x == float("inf") else x)
    exps = []
    has_inf = False
    for v in V_set_sorted:
        if v == float("inf"):
            has_inf = True
        else:
            exponent = int(np.log10(v))
            exps.append(str(exponent))
    exp_str = "".join(exps)
    if has_inf:
        exp_str += "inf"
    return f"V{exp_str}"


def parse_phase_diagrams(phase_diagrams):
    """Convert list like [1,2,3] -> 'Phase123'."""
    if not phase_diagrams:
        return "Phase"
    return "Phase" + "".join(str(x) for x in sorted(phase_diagrams))

