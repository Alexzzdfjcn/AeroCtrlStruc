"""Frequency extension of the exact Chapter 4 third-order piston operator."""
from __future__ import annotations

import numpy as np

from Nastran.ch5_rt_ase.config import chapter4_module, require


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
