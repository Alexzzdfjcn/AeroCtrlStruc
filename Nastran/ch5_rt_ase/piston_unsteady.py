"""Frequency extension of the exact Chapter 4 third-order piston operator."""
from __future__ import annotations

import numpy as np

from Nastran.ch5_rt_ase.config import chapter4_module, require

VTAIL_COMPONENTS = frozenset({"l_tail", "r_tail", "l_rudder", "r_rudder"})


def apply_fluent_piston_calibration(
    static: dict,
    components,
    areas,
    qbar_pa: float,
    fluent_moment_3x3,
) -> tuple[dict, dict]:
    """Scale wing and leeward V-tail piston pressure sensitivities to match Fluent rigid moments."""
    q_phys = np.asarray(static["Q_phys"], dtype=float)
    h_all = np.asarray(static["h_all"], dtype=float)
    alpha_all = np.asarray(static["alpha_all"], dtype=float)
    dcp_raw = np.asarray(static["dcp_net_da"], dtype=float)
    areas_arr = np.asarray(areas, dtype=float)
    m_flu = np.asarray(fluent_moment_3x3, dtype=float)
    require(m_flu.shape == (3, 3) and np.all(np.isfinite(m_flu)), "Expected finite 3x3 Fluent moment matrix.")
    require(q_phys.shape == (18, 21), f"Unexpected Q_phys shape: {q_phys.shape}")
    m_pis = float(qbar_pa) * q_phys[3:6, 18:21]
    require(abs(m_pis[1, 0]) > 1e-6 and abs(m_pis[0, 1]) > 1e-6 and abs(m_pis[2, 2]) > 1e-6,
            "Degenerate piston rigid control moment matrix.")

    k_wing = float(0.5 * (abs(m_flu[1, 0] / m_pis[1, 0]) + abs(m_flu[0, 1] / m_pis[0, 1])))
    k_vtail = float(abs(m_flu[2, 2] / m_pis[2, 2]))
    require(0.1 <= k_wing <= 1.5, f"Wing piston calibration out of range: {k_wing:.4f}")
    require(0.01 <= k_vtail <= 1.5, f"V-tail piston calibration out of range: {k_vtail:.4f}")

    comp_arr = np.asarray([str(c) for c in components])
    require(comp_arr.shape == areas_arr.shape, "Component/area shape mismatch.")
    require(dcp_raw.ndim == 0 or dcp_raw.shape == areas_arr.shape, "Unexpected dcp_net_da shape.")
    is_vtail = np.isin(comp_arr, list(VTAIL_COMPONENTS))
    scale = np.where(is_vtail, k_vtail, k_wing)
    dcp_cal = dcp_raw * scale
    require(np.all(np.isfinite(dcp_cal)) and np.all(dcp_cal > 0), "Calibrated dcp_net_da must be strictly positive.")

    weights = dcp_cal * areas_arr
    q_phys_cal = (h_all.T * weights[None, :]) @ alpha_all
    m_cal = float(qbar_pa) * q_phys_cal[3:6, 18:21]

    def _ratio_dict(m_num: np.ndarray) -> dict[str, float]:
        return {
            "de_My": float(m_num[1, 0] / m_flu[1, 0]),
            "da_Mx": float(m_num[0, 1] / m_flu[0, 1]),
            "dr_Mx": float(m_num[0, 2] / m_flu[0, 2]) if abs(m_flu[0, 2]) > 1e-6 else float("nan"),
            "dr_Mz": float(m_num[2, 2] / m_flu[2, 2]),
        }

    cal_static = dict(static)
    cal_static["dcp_net_da"] = dcp_cal
    cal_static["Q_phys"] = q_phys_cal
    info = {
        "k_wing": k_wing,
        "k_vtail": k_vtail,
        "vtail_panel_count": int(is_vtail.sum()),
        "wing_panel_count": int((~is_vtail).sum()),
        "raw_piston_over_fluent": _ratio_dict(m_pis),
        "calibrated_piston_over_fluent": _ratio_dict(m_cal),
    }
    return cal_static, info


def static_from_chapter4(config, centers, normals, areas, components, phi, skin_xyz, cg, controls,
                         *, mach, alpha_ref_rad):
    module = chapter4_module(config, 'ch4_aero_static')
    return module.compute_piston_theory_static_q(np.asarray(centers), np.asarray(normals),
                                                np.asarray(areas), components, np.asarray(phi),
                                                np.asarray(skin_xyz), np.asarray(cg), np.asarray(controls), mach=mach,
                                                alpha_ref_rad=alpha_ref_rad)


def unsteady_piston(static, centers, normals, areas, k, cref_m, x_ref_m=0.):
    """Q=[Qhh Qhdelta Qhg], p=ik, positive BASIC z up, harmonic exp(+i omega t).

    Normal body velocity reduces relative upward flow: alpha=-dh/dx-hdot/V.
    Therefore Im(Qhh) is negative semidefinite and aerodynamic work is dissipative.
    The shared static operator already includes thickness/trim pressure derivative.
    """
    h, alpha = np.asarray(static['h_all']), np.asarray(static['alpha_all'])
    centers, normals, areas = map(np.asarray, (centers, normals, areas))
    n = h.shape[1]
    require(alpha.shape == (len(h), n+3) and cref_m > 0, 'Invalid shared piston geometry.')
    require(centers.shape == normals.shape == (len(h), 3) and areas.shape == (len(h),), 'Panel geometry mismatch.')
    weights = static['dcp_net_da'] * areas
    require(np.all(weights >= 0), 'Piston pressure sensitivity must be nonnegative.')
    q_static = (h.T * weights) @ alpha
    require(np.allclose(q_static, static['Q_phys'], rtol=1e-12, atol=1e-12), 'Static piston source changed.')
    waves = np.atleast_1d(k)
    result = np.zeros((len(waves), n, n+4), dtype=complex)
    dissipation = (h.T * weights) @ h * (2 / cref_m)
    for i, wave in enumerate(waves):
        require(wave >= 0, 'Reduced frequency must be nonnegative.')
        result[i, :, :n+3] = q_static
        result[i, :, :n] -= 1j * wave * dissipation
        phase = np.exp(-1j * wave * 2 * (centers[:, 0] - x_ref_m) / cref_m)
        result[i, :, -1] = (h.T * weights) @ (normals[:, 2] * phase)
    return result
