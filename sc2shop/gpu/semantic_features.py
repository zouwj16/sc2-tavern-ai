"""Public template descriptors; no rewards, remaining pool, RNG or future state."""
import numpy as np


def template_features():
    from .tables import compile_tables
    arrays = compile_tables().arrays
    templates = arrays['templates']
    # One-hot categories, unit attribute proportions, economic/life/shield sums,
    # base upgrade counts and card-specific visible custom parameters.
    result = np.zeros((301, 8+5+5+16+3+41+26), np.float32)
    for index, row in enumerate(templates):
        if not row[0]:
            continue
        result[index, min(int(row[1]), 7)] = 1
        result[index, 8+min(int(row[2]), 4)] = 1
        result[index, 13+min(int(row[3]), 4)] = 1
        units = arrays['template_units'][index, :row[7]]
        if len(units):
            flags = arrays['unit_flags'][units]
            result[index, 18:34] = ((flags[:, None] >> np.arange(16)) & 1).mean(0)
            # Column 1 is shaped reward: deliberately excluded.
            result[index, 34:37] = np.log1p(arrays['unit_values'][units][:, [0,2,3]].sum(0))*.2
        for upgrade in arrays['template_upgrades'][index, :row[8]]:
            if 0 < upgrade < 41:
                result[index, 37+upgrade] += 1
        custom = arrays['template_custom'][index]
        result[index, 78:] = np.sign(custom)*np.log1p(np.abs(custom))*.2
    return result
