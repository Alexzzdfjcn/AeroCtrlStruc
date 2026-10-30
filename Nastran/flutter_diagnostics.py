"""PK flutter roots in SI units; solver success is not a mesh validation."""

from __future__ import annotations

from Nastran.output_layout import result_path

from Nastran.output_layout import open_result, plot_path, read_result_text

import csv
import math
import re
from pathlib import Path

import numpy as np


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with open_result(path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def read_flutter_points(path, density, machs, velocities):
    from cpylog import SimpleLogger
    from pyNastran.f06.parse_flutter import make_flutter_response
    responses = make_flutter_response(str(path), f06_units='si', out_units='si',
                                      log=SimpleLogger(level='warning'))
    rows = []
    for response in responses.values():
        if getattr(response, 'method', 'PK') != 'PK':
            raise ValueError('Expected PK flutter results.')
        for branch, values in zip(response.modes, response.results):
            for step,(k,inverse_k,v,g,f,real,imag) in enumerate(values[:, :7]):
                real_root=np.isfinite([real,imag]).all() and abs(imag)<1e-7
                source='F06'
                if real_root and not np.isfinite(v) and len(values)==len(velocities):
                    v=velocities[step]
                    source='FLFACT_position_for_nonoscillatory_root'
                if real_root and not np.isfinite(f):
                    f=0.
                if not np.isfinite([v,f,real,imag]).all() or (not real_root and not np.isfinite(g)):
                    raise ValueError(f'Incomplete flutter root at Mach {response.mach}, branch {branch}.')
                magnitude = math.hypot(real, imag)
                rows.append(dict(mach=float(response.mach), branch=int(branch),
                                 density_kg_m3=density*response.density_ratio,
                                 velocity_m_s=abs(float(v)),
                                 velocity_source=source,
                                 dynamic_pressure_pa=.5*density*response.density_ratio*v*v,
                                 reduced_frequency=float(k),
                                 nastran_damping_g=float(g) if not real_root and np.isfinite(g) else None,
                                 frequency_hz=float(f), eigenvalue_real=float(real),
                                 eigenvalue_imag=float(imag),
                                 damping_ratio=(-real/magnitude if magnitude else 0.) if not real_root else None,
                                 root_type='oscillatory' if abs(f) > .1 else 'low_frequency_or_real'))
    for mach in machs:
        found = [r for r in rows if abs(r['mach']-mach) < 1e-5]
        if not found:
            raise ValueError(f'Missing FLUTTER SUMMARY at Mach {mach}.')
        for branch in {r['branch'] for r in found}:
            speeds = [r['velocity_m_s'] for r in found if r['branch']==branch]
            if any(not any(abs(v-s) <= max(.001,1e-5*v) for s in speeds) for v in velocities):
                raise ValueError(f'Missing velocity results at Mach {mach}, branch {branch}.')
    return sorted(rows, key=lambda r:(r['mach'],r['branch'],r['velocity_m_s']))


def crossing_candidates(rows):
    candidates = []
    for mach, branch in sorted({(r['mach'],r['branch']) for r in rows}):
        values = sorted((r for r in rows if r['mach']==mach and r['branch']==branch),
                        key=lambda r:r['velocity_m_s'])
        for a,b in zip(values,values[1:]):
            if a['eigenvalue_real'] < -1e-8 and b['eigenvalue_real'] >= 0:
                fraction = -a['eigenvalue_real']/(b['eigenvalue_real']-a['eigenvalue_real'])
                frequency = a['frequency_hz']+fraction*(b['frequency_hz']-a['frequency_hz'])
                candidates.append(dict(mach=mach,branch=branch,
                    velocity_m_s=a['velocity_m_s']+fraction*(b['velocity_m_s']-a['velocity_m_s']),
                    frequency_hz=frequency, lower_velocity_m_s=a['velocity_m_s'],
                    upper_velocity_m_s=b['velocity_m_s'],
                    kind='oscillatory_instability' if min(a['frequency_hz'],b['frequency_hz'])>.1
                         else 'nonoscillatory_instability'))
    return candidates


def numerical_checks(f06, rows, velocities, mode_count):
    text = read_result_text(Path(f06), encoding='utf-8', errors='replace')
    warnings = []
    for match in re.finditer(r'(?m)^.*(?:USER|SYSTEM) WARNING MESSAGE[^\n]*',text):
        context = text[match.start():match.start()+1600].splitlines()[:12]
        raw = '\n'.join(context)
        upper = raw.upper()
        harmful = any(s in upper for s in ('FAILED TO CONVERGE','SINGULAR',
                      'ILL-CONDITION','EXCEEDING THE MAXIMUM RATIO','NEGATIVE TERMS ON THE FACTOR'))
        warnings.append(dict(header=match.group().strip(),context=raw,
                             classification='NUMERICAL_FAILURE' if harmful else 'REQUIRES_REVIEW'))
    checks = [dict(check='finite_complete_roots',status='PASS',detail=f'{len(rows)} root points'),
              dict(check='numerical_warnings',status='FAIL' if warnings else 'PASS',
                   detail=f'{len(warnings)} warnings; none silently ignored')]
    counts={mach:len({r['branch'] for r in rows if r['mach']==mach})
            for mach in {r['mach'] for r in rows}}
    checks.append(dict(check='requested_root_count',
                       status='PASS' if all(n==mode_count for n in counts.values()) else 'FAIL',
                       detail=f'branches by Mach: {counts}; requested {mode_count}'))
    unconverged=re.findall(r'(?im)^.*(?:NO CONVERGENCE|NOT CONVERGED|DID NOT CONVERGE|FAILED TO CONVERGE)[^\n]*',text)
    checks.append(dict(check='pk_convergence_messages',status='FAIL' if unconverged else 'PASS',
                       detail='; '.join(unconverged) if unconverged else 'No unconverged-root messages'))
    elastic_branches = {r['branch'] for r in rows if r['frequency_hz']>1.}
    checks.append(dict(check='elastic_roots_present',status='PASS' if elastic_branches else 'FAIL',
                       detail=f'{len(elastic_branches)} branches; modal basis {mode_count}'))
    return checks,warnings


def summaries(rows, density, mode_tracking=None):
    candidates = crossing_candidates(rows)
    classifications={(r['mach'],r['branch']):r['classification'] for r in mode_tracking or []
                     if 'classification' in r}
    result = []
    for mach in sorted({r['mach'] for r in rows}):
        crossings = [r for r in candidates if r['mach']==mach and r['kind']=='oscillatory_instability']
        rigid_crossings=[r for r in crossings if classifications.get((mach,r['branch']))=='rigid_body_aeroelastic_instability']
        elastic_crossings=[r for r in crossings if mode_tracking is None
                           or classifications.get((mach,r['branch']))=='elastic_flutter']
        first = min(elastic_crossings,key=lambda r:r['velocity_m_s']) if elastic_crossings else None
        lower = min(r['velocity_m_s'] for r in rows if r['mach']==mach)
        already = [r for r in rows if r['mach']==mach and r['velocity_m_s']==lower
                   and r['frequency_hz']>1. and r['eigenvalue_real']>1e-7]
        real_growth=[r for r in rows if r['mach']==mach and abs(r['eigenvalue_imag'])<1e-7
                     and r['eigenvalue_real']>1e-7]
        result.append(dict(mach=mach,status='UNSTABLE_AT_LOWER_BOUND' if already else
                           ('CANDIDATE_FLUTTER' if first else 'RIGID_BODY_CROSSING_IN_RANGE' if rigid_crossings
                            else 'UNCLASSIFIED_OSCILLATORY_CROSSING' if crossings else 'NO_CROSSING_IN_RANGE'),
                           velocity_m_s=first['velocity_m_s'] if first else '',
                           dynamic_pressure_pa=.5*density*first['velocity_m_s']**2 if first else '',
                           frequency_hz=first['frequency_hz'] if first else '',
                           branch=first['branch'] if first else '',
                           bracket_width_m_s=first['upper_velocity_m_s']-first['lower_velocity_m_s'] if first else '',
                           oscillatory_crossing_count=len(crossings),
                           rigid_body_crossing_count=len(rigid_crossings),
                           nonoscillatory_crossing_count=sum(r['mach']==mach and r['kind']=='nonoscillatory_instability'
                                                             for r in candidates),
                           real_root_growth_branches=len({r['branch'] for r in real_growth}),
                           max_positive_real_root_s_inv=max((r['eigenvalue_real'] for r in real_growth),default=0.),
                           aero_mesh_convergence='NOT_EVALUATED',
                           scope='Fixed-Mach constant-density exploratory sweep; not a certified flight envelope'))
    return result


def plot_flutter(rows, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = {}
    for key,label,name in [('nastran_damping_g','Nastran g','flutter_v_g.png'),
                           ('frequency_hz','Frequency (Hz)','flutter_v_f.png')]:
        machs = sorted({r['mach'] for r in rows})
        fig,axes=plt.subplots(1,len(machs),figsize=(6*len(machs),5),squeeze=False)
        for ax,mach in zip(axes[0],machs):
            for branch in sorted({r['branch'] for r in rows if r['mach']==mach}):
                values=[r for r in rows if r['mach']==mach and r['branch']==branch]
                if key=='nastran_damping_g' and max(r['frequency_hz'] for r in values)<1.:
                    continue
                ax.plot([r['velocity_m_s'] for r in values],[r[key] for r in values],lw=.8)
            ax.axhline(0,color='black',lw=.7)
            ax.set(title=f'Mach {mach:g}',xlabel='Velocity (m/s)',ylabel=label)
            ax.grid(True,alpha=.25)
        if key=='nastran_damping_g':
            fig.suptitle('Oscillatory roots above 1 Hz; low-frequency/real roots retained in CSV')
        fig.tight_layout()
        path=Path(root)/name
        fig.savefig(plot_path(path),dpi=150)
        plt.close(fig)
        paths[name.removesuffix('.png')]=path
    return paths


def complex_mac(a, b):
    denominator=float(np.vdot(a,a).real*np.vdot(b,b).real)
    return float(abs(np.vdot(a,b))**2/denominator) if denominator>0 else 0.


def track_critical_modes(flutter_op2, modal_op2, rows, machs, surface_ids):
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    options=dict(debug=False,build_dataframe=False,include_results=['eigenvectors'],
                 log=SimpleLogger(level='warning'))
    modal=read_op2(str(modal_op2),**options)
    dynamic=read_op2(str(flutter_op2),**options)
    basis=next(v for v in modal.eigenvectors.values() if not np.iscomplexobj(v.data))
    basis_ids={int(n):i for i,n in enumerate(basis.node_gridtype[:,0])}
    reports=[]
    for candidate in crossing_candidates(rows):
        if candidate['kind']!='oscillatory_instability':
            continue
        subcase=machs.index(candidate['mach'])+1
        vectors=[v for v in dynamic.eigenvectors.values()
                 if v.isubcase==subcase and np.iscomplexobj(v.data)]
        pair=[]
        for speed in (candidate['lower_velocity_m_s'],candidate['upper_velocity_m_s']):
            target=next(r for r in rows if r['mach']==candidate['mach'] and r['branch']==candidate['branch']
                        and abs(r['velocity_m_s']-speed)<1e-5)
            matches=[]
            for vector in vectors:
                for i,(real,imag) in enumerate(zip(vector.eigrs,vector.eigis)):
                    error=abs(complex(real,abs(imag))-complex(target['eigenvalue_real'],abs(target['eigenvalue_imag'])))
                    matches.append((error,vector,i))
            if not matches:
                raise ValueError('Critical flutter root has no physical complex eigenvector in its OP2.')
            error,vector,index=min(matches,key=lambda v:v[0])
            if error>max(.001,.001*abs(target['eigenvalue_imag'])):
                raise ValueError('Cannot associate a flutter root with its OP2 eigenvector reliably.')
            dynamic_ids={int(n):i for i,n in enumerate(vector.node_gridtype[:,0])}
            common=sorted(set(surface_ids)&basis_ids.keys()&dynamic_ids.keys())
            shape=vector.data[index,[dynamic_ids[n] for n in common],:3].reshape(-1)
            matrix=basis.data[:,[basis_ids[n] for n in common],:3].reshape(len(basis.data),-1).T
            coefficients,_,rank,_=np.linalg.lstsq(matrix,shape,rcond=1e-10)
            weights=abs(coefficients)**2
            fractions=weights/weights.sum() if weights.sum() else weights
            dominant=int(np.argmax(fractions))
            elastic_fraction=float(fractions[6:].sum())
            pair.append(shape)
            reports.append(dict(mach=candidate['mach'],branch=candidate['branch'],velocity_m_s=speed,
                dominant_sol103_mode=int(basis.modes[dominant]),
                dominant_modal_fraction=float(fractions[dominant]),elastic_modal_fraction=elastic_fraction,
                projection_residual_ratio=float(np.linalg.norm(matrix@coefficients-shape)/np.linalg.norm(shape)),
                projection_rank=int(rank),eigenvalue_match_error=error,
                classification='elastic_flutter' if elastic_fraction>=.5 else 'rigid_body_aeroelastic_instability',
                participation_method='mass-normalized modal coefficients fitted to common skin translations',
                bracket_complex_mac='',status='PASS'))
        mac=complex_mac(*pair)
        consistent=reports[-1]['classification']==reports[-2]['classification']
        for report in reports[-2:]:
            report['bracket_complex_mac']=mac
            report['status']='PASS' if mac>=.8 and consistent else 'FAIL'
    return reports
