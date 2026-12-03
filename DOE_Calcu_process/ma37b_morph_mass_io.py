"""阶段3A质量守恒写卡；保留冻结源Normal16 GRID的逐位坐标精度。"""

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.reference_material_mass import (
    NSM_ID, check_reference_mass, element_geometry,
    inertia_card_values, intrinsic_section_inertias,
)


def write_conserved_input(model, path, masses):
    # Double16科学计数法截短源GRID有效位；Normal16与冻结源卡的坐标格式一致。
    with preserve_identical_inputs([path]):
        model.write_bdf(path, size=16, is_double=False)
    checked = read_bdf(path, xref=False, debug=False)
    for card in checked.nsms[NSM_ID]:
        card.value = masses[card.id]/element_geometry(checked, checked.elements[card.id])[0]
    inertias = intrinsic_section_inertias(checked, masses)
    for card in checked.masses.values():
        card.I = np.array(inertia_card_values(inertias[card.nid]))
    with preserve_identical_inputs([path]):
        checked.write_bdf(path, size=16, is_double=False)
    checked = read_bdf(path, xref=False, debug=False)
    state = check_reference_mass(checked, masses)
    state['grid_write_format'] = 'LARGE_FIELD_16_NORMAL_MATCHING_FROZEN_SOURCE'
    return state
