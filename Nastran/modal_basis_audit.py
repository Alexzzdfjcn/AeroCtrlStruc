"""Symmetry labels and acceptance of a low-order elastic dynamics basis."""

import numpy as np


def reflected_parity(data, pairs, weights, axial=False):
    """Area-weighted mirror correlation in BASIC coordinates (reflection Y -> -Y)."""
    pairs, weights = np.asarray(pairs, dtype=int), np.asarray(weights, dtype=float)
    sign = np.array([-1., 1., -1.]) if axial else np.array([1., -1., 1.])
    a = np.asarray(data[:, pairs[:, 0], :], dtype=float)
    b = np.asarray(data[:, pairs[:, 1], :], dtype=float)*sign
    denominator = np.sum(weights[None, :, None]*(a*a+b*b), axis=(1, 2))
    numerator = 2*np.sum(weights[None, :, None]*a*b, axis=(1, 2))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def select_elastic_basis(rows):
    """Reject a local first-ten mode even if ten later global modes can be selected."""
    elastic = sorted((r for r in rows if r['classification'] == 'ELASTIC'), key=lambda r:r['frequency_hz'])
    first_ten = elastic[:10]
    local = [r['mode'] for r in first_ten if r['local_candidate']]
    symmetric = [r for r in elastic if not r['local_candidate'] and r['translation_parity'] >= .9][:5]
    antisymmetric = [r for r in elastic if not r['local_candidate'] and r['translation_parity'] <= -.9][:5]
    status = 'PASS'
    if len(first_ten) < 10 or local:
        status = 'FAIL_FIRST_TEN_LOCAL_OR_INCOMPLETE'
    elif len(symmetric) < 5 or len(antisymmetric) < 5:
        status = 'FAIL_INSUFFICIENT_SYMMETRY_MODES'
    return dict(status=status, first_ten_local_modes=local,
        symmetric_modes=[r['mode'] for r in symmetric], antisymmetric_modes=[r['mode'] for r in antisymmetric],
        all_selected_within_first_ten=all(r['mode'] in {p['mode'] for p in first_ten} for r in symmetric+antisymmetric),
        parity_limit=.9)


def mirror_skin_samples(model):
    from collections import defaultdict
    from scipy.spatial import cKDTree

    by_pid, areas = defaultdict(set), defaultdict(float)
    for e in model.elements.values():
        if e.type != 'CTRIA3' or e.pid > 10:
            continue
        by_pid[e.pid].update(e.node_ids)
        a, b, c = [model.nodes[n].xyz for n in e.node_ids]
        area = np.linalg.norm(np.cross(b-a, c-a))/2
        for n in e.node_ids:
            areas[n] += area/3
    pairs, weights, geometry = [], [], []
    for p, q in [(1, 1), (2, 2), (3, 7), (4, 8), (5, 9), (6, 10)]:
        left, right = sorted(by_pid[p]), sorted(by_pid[q])
        lp, rp = np.asarray([model.nodes[n].xyz for n in left]), np.asarray([model.nodes[n].xyz for n in right])
        distance, indices = cKDTree(rp).query(lp*np.array([1., -1., 1.]))
        _, reverse = cKDTree(lp).query(rp*np.array([1., -1., 1.]))
        valid = (distance < 1e-3) & (reverse[indices] == np.arange(len(left)))
        geometry.append(dict(pids=[p, q],matched_nodes=int(valid.sum()),source_nodes=len(left)))
        for i in np.flatnonzero(valid):
            pairs.append((left[i], right[indices[i]]))
            weights.append((areas[left[i]]+areas[right[indices[i]]])/2)
    matched = {n for pair in pairs for n in pair}
    return pairs, weights, dict(pair_count=len(pairs),matched_skin_area_fraction=sum(areas[n] for n in matched)/sum(areas.values()),
        matching_tolerance_m=.001,components=geometry)


def review_case(case, mirror_source):
    import json
    import re
    from collections import Counter,defaultdict
    from pathlib import Path

    from pyNastran.bdf.bdf import read_bdf
    from scipy.io import savemat
    from Nastran.beam_plate_concept import native_completion,write_csv
    from Nastran.flutter_search import read_modal_eigenvalues_f06
    from Nastran.modal_diagnostics import _modal_energy_records
    from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
    from Nastran.sol103_shell_wingbox import classify_modes,rigid_residuals,mass_checks
    from Nastran.structure_native import _op2,native_mass_properties_f06
    from Nastran.structure_sections import _model_mass

    case,mirror_source=Path(case),Path(mirror_source)
    analysis=case/'results_analysis'
    state_path=analysis/'analysis_summary.json'
    state=json.loads(state_path.read_text(encoding='utf-8'))
    print('BASIS_READ_MODEL '+str(case),flush=True)
    model=read_bdf(case/'main_sol103.bdf',xref=False,debug=False)
    original=read_bdf(mirror_source/'main_sol103.bdf',xref=False,debug=False)
    if model.properties.keys()!=original.properties.keys() or not all(p.raw_fields()==original.properties[k].raw_fields() for k,p in model.properties.items()):
        raise ValueError('The cap-support comparison changed material section cards.')
    if model.materials.keys()!=original.materials.keys() or not all(p.raw_fields()==original.materials[k].raw_fields() for k,p in model.materials.items()):
        raise ValueError('The cap-support comparison changed materials.')
    expected=_model_mass(model)
    checks=mass_checks(expected,native_mass_properties_f06(case/'main_sol103.f06'),case.name)
    if any(r['status']!='PASS' for r in checks):raise ValueError(checks)
    original_mass=_model_mass(original)['mass_kg']
    pairs,weights,geometry=mirror_skin_samples(original)
    results=_op2(case/'main_sol103.op2',['eigenvectors','strain_energy.*'])
    table=next(iter(results.eigenvectors.values()))
    rows,_=classify_modes(read_modal_eigenvalues_f06(case/'main_sol103.f06'),model,table,case.name,case/'main_sol103.f06')
    residual,vectors=rigid_residuals(model,table)
    physical=identify_physical_rigid_modes(rows,residual,vectors)
    if physical['status']!='PASS':raise ValueError(physical)
    warning=native_completion(case,physical)
    lookup={int(n):i for i,(n,kind) in enumerate(table.node_gridtype)}
    paired_indices=[[lookup[a],lookup[b]] for a,b in pairs]
    translation_parity=reflected_parity(table.data[:,:,:3],paired_indices,weights)
    rotation_parity=reflected_parity(table.data[:,:,3:],paired_indices,weights,axial=True)
    end=max(model.nodes[n].xyz[0] for e in model.elements.values() if e.pid==2 for n in e.node_ids)
    caps={e.eid for e in model.elements.values() if e.type=='CTRIA3' and e.pid==2 and all(abs(model.nodes[n].xyz[0]-end)<1e-5 for n in e.node_ids)}
    aft=max(np.mean([model.nodes[n].xyz[0] for n in e.node_ids]) for e in model.elements.values() if e.pid==13000024)
    assembly=caps | {e.eid for e in model.elements.values() if e.pid in (13000024,13000005) and all(abs(model.nodes[n].xyz[0]-aft)<1e-5 for n in e.node_ids)}
    energies=defaultdict(lambda:defaultdict(float));coverage=defaultdict(set)
    for tables in vars(results.op2_results.strain_energy).values():
        if not isinstance(tables,dict):continue
        for se in tables.values():
            for mode,eid,value in _modal_energy_records(se):
                if mode<7:continue
                if not np.isfinite(value) or value < -1e-7:raise ValueError('Nonfinite/negative elastic energy.')
                energies[mode]['total']+=value
                energies[mode]['cap']+=value if eid in caps else 0.
                energies[mode]['assembly']+=value if eid in assembly else 0.
                energies[mode]['tail_web']+=value if model.elements[eid].pid==13000022 else 0.
                coverage[mode].add(eid)
    zeros=defaultdict(Counter)
    for mode,count,kind in re.findall(r'IN SUBCASE\s+1\s+MODE (\d+)\s+THERE ARE (\d+) (BEAM|TRIA3) ELEMENTS HAVING STRAIN ENERGY THAT WERE NUMERICALLY ZERO',(case/'main_sol103.f06').read_text(errors='replace')):
        zeros[int(mode)]['CBEAM' if kind=='BEAM' else 'CTRIA3']+=int(count)
    energy_rows=[]
    for i,r in enumerate(rows):
        u=table.data[i,:,:3].astype(float);amp=np.linalg.norm(u,axis=1);peak=int(np.argmax(amp));n=int(table.node_gridtype[peak,0])
        r.update(peak_grid=n,peak_xyz_m=model.nodes[n].xyz.tolist(),active_grid_fraction=float(np.mean(amp>.2*amp.max())),
            translation_parity=float(translation_parity[i]),rotation_parity=float(rotation_parity[i]),local_candidate=False)
        if r['classification']!='ELASTIC':continue
        e=energies[r['mode']];total=e['total'];error=abs(total-r['eigenvalue']/2)/(r['eigenvalue']/2)
        missing=Counter(model.elements[eid].type for eid in set(model.elements)-coverage[r['mode']])
        if missing!=zeros[r['mode']] or error>=1e-3:raise ValueError((r['mode'],missing,zeros[r['mode']],error))
        r.update(cap_energy_fraction=e['cap']/total,aft_assembly_energy_fraction=e['assembly']/total,
            tail_web_energy_fraction=e['tail_web']/total,energy_relative_error=error,
            symmetry='SYMMETRIC' if r['translation_parity']>=.9 else 'ANTISYMMETRIC' if r['translation_parity']<=-.9 else 'MIXED')
        r['local_candidate']=r['active_grid_fraction']<.005 or r['aft_assembly_energy_fraction']>.5 or r['tail_web_energy_fraction']>.5
        energy_rows.append(dict(mode=r['mode'],frequency_hz=r['frequency_hz'],total_energy=total,
            cap_energy=e['cap'],assembly_energy=e['assembly'],cap_fraction=r['cap_energy_fraction'],
            assembly_fraction=r['aft_assembly_energy_fraction'],relative_error=error,coverage='COMPLETE_WITH_NATIVE_NUMERICAL_ZEROS'))
    selection=select_elastic_basis(rows)
    elastic=[r for r in rows if r['classification']=='ELASTIC']
    selected=[]
    for group,key in [('LONGITUDINAL_SYMMETRIC','symmetric_modes'),('LATERAL_DIRECTIONAL_ANTISYMMETRIC','antisymmetric_modes')]:
        for order,mode in enumerate(selection[key],1):
            row=next(r for r in elastic if r['mode']==mode)
            selected.append(dict(group=group,group_order=order,native_mode=mode,elastic_order=elastic.index(row)+1,
                frequency_hz=row['frequency_hz'],translation_parity=row['translation_parity'],rotation_parity=row['rotation_parity'],
                cap_energy_fraction=row['cap_energy_fraction'],aft_assembly_energy_fraction=row['aft_assembly_energy_fraction'],
                active_grid_fraction=row['active_grid_fraction'],normalization='MASS'))
    write_csv(analysis/'modal_frequencies.csv',rows);write_csv(analysis/'closure_strain_energy.csv',energy_rows)
    write_csv(analysis/'selected_elastic_basis.csv',selected);write_csv(analysis/'mass_moment_checks.csv',checks)
    if selection['status']=='PASS':
        indices=[list(map(int,table.modes)).index(r['native_mode']) for r in selected]
        eigenvalues=np.asarray(table.eigns)[indices]
        savemat(analysis/'modal_basis_5S5A.mat',dict(node_gridtype=table.node_gridtype,
            xyz_m=np.asarray([model.nodes[int(n)].xyz for n,kind in table.node_gridtype]),
            phi=np.moveaxis(table.data[indices].astype(float),0,-1),native_mode_ids=np.asarray([r['native_mode'] for r in selected]),
            frequency_hz=np.asarray(table.mode_cycles)[indices],M_modal=np.eye(10),K_modal=np.diag(eigenvalues),
            group=np.asarray([r['group'] for r in selected],dtype=object),normalization='MSC_MASS',
            source_bdf=str(case/'main_sol103.bdf'),source_op2=str(case/'main_sol103.op2'),basis_scope='STRUCTURAL_ELASTIC_ONLY',
            dof_labels=np.asarray(['TX','TY','TZ','RX','RY','RZ'],dtype=object),
            coordinate_system='BASIC: X aft, Y right, Z up',basis_order='S1..S5,A1..A5'),do_compression=True)
    state.update(status='BASIS_NUMERICAL_PASS_PENDING_SHAPE_REVIEW' if selection['status']=='PASS' else 'BASIS_REQUIREMENT_NOT_MET',
        physical_modes=physical,native_warning_review=warning,rigid_fit_max=max(r['rigid_fit_residual'] for r in rows if r['classification']=='RIGID_BODY'),
        mass_kg=expected['mass_kg'],source_mass_kg=original_mass,mass_checks=checks,
        materials_and_sections_unchanged=True,modal_basis_selection=selection,mirror_sampling=geometry,
        localization_screen=dict(active_grid_fraction_limit=.005,rear_assembly_energy_fraction_limit=.5,tail_web_energy_fraction_limit=.5,
            scope='SCREENING_PLUS_REQUIRED_FIRST_TEN_PHYSICAL_SHAPE_REVIEW'),
        maximum_strain_energy_relative_error=max(r['energy_relative_error'] for r in elastic),
        first_ten=[{k:r[k] for k in ('mode','frequency_hz','translation_parity','rotation_parity','local_candidate','cap_energy_fraction','aft_assembly_energy_fraction','active_grid_fraction','peak_grid')} for r in elastic[:10]])
    state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('BASIS_REVIEW '+json.dumps(dict(selection=selection,first_ten=state['first_ten'],mass=expected['mass_kg'],max_energy_error=state['maximum_strain_energy_relative_error'])),flush=True)
    return model,table,rows,state


def main():
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--mirror-source',type=Path,required=True)
    args=parser.parse_args()
    review_case(args.case,args.mirror_source)


if __name__=='__main__':main()
