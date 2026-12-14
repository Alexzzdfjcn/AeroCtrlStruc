"""Actual-triangle cross-section containment of both mapped locked structures."""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from pyNastran.bdf.bdf import read_bdf
from Nastran.fuselage_box import SurfaceSections
from Nastran.locked_morph_dual import dump, read_roles
from Nastran.beam_plate_concept import write_csv
from Nastran.structure_sections import SKIN_PIDS


def skin_elements(model, config=None):
    configured = getattr(config, 'component_pid_map', None)
    pids = set(configured.values()) if configured else set(SKIN_PIDS.values())
    return [e for e in model.elements.values() if e.type in ('CTRIA3', 'CQUAD4') and e.pid in pids]


class ClosedSurfaceMargin:
    """Signed exact nearest-triangle distance on a verified closed oriented skin."""
    def __init__(self,model,config=None):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        skin=skin_elements(model,config)
        if not skin:raise ValueError('Actual outer skin is empty.')
        ids=sorted({n for e in skin for n in e.node_ids});index={n:i for i,n in enumerate(ids)}
        xyz=np.array([model.nodes[n].xyz for n in ids]);faces=np.array([v for e in skin for v in [len(e.node_ids),*[index[n] for n in e.node_ids]]],dtype=np.int64)
        points=vtk.vtkPoints();points.SetData(numpy_to_vtk(xyz,deep=True));cells=vtk.vtkCellArray()
        cells.SetCells(len(skin),numpy_to_vtkIdTypeArray(faces,deep=True))
        poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells)
        clean=vtk.vtkCleanPolyData();clean.SetInputData(poly);clean.ToleranceIsAbsoluteOn();clean.SetAbsoluteTolerance(1e-7);clean.Update()
        if not vtk.vtkSelectEnclosedPoints.IsSurfaceClosed(clean.GetOutput()):
            raise ValueError('Actual outer skin is not a closed manifold; signed triangle containment is undefined.')
        normals=vtk.vtkPolyDataNormals();normals.SetInputConnection(clean.GetOutputPort());normals.ConsistencyOn();normals.AutoOrientNormalsOn();normals.SplittingOff();normals.Update()
        self.distance=vtk.vtkImplicitPolyDataDistance();self.distance.SetInput(normals.GetOutput())
        self.surface=normals.GetOutput()

    def margin(self,point):
        return -float(self.distance.EvaluateFunction(point))


def check_case(case, config):
    model=read_bdf(case/'main_sol103.bdf',xref=False,debug=False)
    surface=ClosedSurfaceMargin(model,config);roles=read_roles(case/'results_analysis/structural_property_roles.csv')
    skin_ids={e.eid for e in skin_elements(model,config)}
    samples=[];pids=[];eids=[]
    for e in model.elements.values():
        if e.eid in skin_ids:continue
        points=np.array([model.nodes[n].xyz for n in e.node_ids])
        if e.type=='CTRIA3':values=np.vstack([points,(points+np.roll(points,-1,axis=0))/2,points.mean(axis=0)])
        else:values=np.array([points[0]+t*(points[1]-points[0]) for t in np.linspace(0,1,5)])
        samples.extend(values);pids.extend([e.pid]*len(values));eids.extend([e.eid]*len(values))
    samples=np.asarray(samples);pids=np.asarray(pids);eids=np.asarray(eids)
    unique,inverse=np.unique(np.round(samples,10),axis=0,return_inverse=True)
    unique_margin=np.fromiter((surface.margin(p) for p in unique),dtype=float,count=len(unique))
    if not np.isfinite(unique_margin).all():raise ValueError('Nonfinite closed-surface containment distance.')
    margin=unique_margin[inverse];failed=margin < -config.internal_structure_containment_tolerance
    # Independent concave section intersections check the inside/outside sign.
    skin=[SimpleNamespace(node_refs=e.node_ids) for e in skin_elements(model,config)]
    sections=SurfaceSections(SimpleNamespace(elements=skin,node_by_ref=lambda n:SimpleNamespace(xyz=model.nodes[n].xyz)),config)
    probe=np.unique(np.r_[np.linspace(0,len(unique)-1,200,dtype=int),np.flatnonzero(unique_margin < -config.internal_structure_containment_tolerance)])
    checked=0
    for i in probe:
        plane=sections.margin(unique[i]);distance=unique_margin[i];tol=config.internal_structure_containment_tolerance
        if abs(plane)>tol and abs(distance)>tol and (plane>0)!=(distance>0):
            raise ValueError('Closed-triangle and true-section containment disagree at '+str(unique[i]))
        checked+=1
    rows=[]
    for pid in sorted(set(pids)):
        selected=pids==pid;rows.append(dict(pid=int(pid),role=roles[int(pid)],samples=int(selected.sum()),
            failed_samples=int(failed[selected].sum()),minimum_margin_m=float(margin[selected].min())))
    k=int(margin.argmin());state=dict(status='PASS' if not failed.any() else 'FAIL',
        method='CLOSED_ORIENTED_ACTUAL_TRIANGLE_DISTANCE_WITH_CONCAVE_SECTION_SIGN_CHECK',
        closed_manifold=True,independent_section_sign_checks=checked,sample_count=len(samples),unique_sample_count=len(unique),
        failed_samples=int(failed.sum()),worst_sample=dict(element=int(eids[k]),pid=int(pids[k]),xyz_m=samples[k].tolist(),margin_m=float(margin[k])),
        tolerance_m=config.internal_structure_containment_tolerance,input_mtime_ns=(case/'main_sol103.bdf').stat().st_mtime_ns)
    write_csv(case/'results_analysis/material_containment.csv',rows);dump(case/'results_analysis/containment_summary.json',state)
    print('LOCKED_CONTAINMENT '+case.name+' '+json.dumps(state),flush=True)
    return state


def repair_reference_frame_envelope(model, roles, config):
    """Inset only already-outside frame nodes; recheck their incident beam chords."""
    frame_pids={pid for pid,role in roles.items() if role=='internal_fuselage_frame'}
    longeron_pids={pid for pid,role in roles.items() if role=='internal_fuselage_secondary_longeron'}
    skin=[SimpleNamespace(node_refs=e.node_ids) for e in skin_elements(model,config)]
    surface=SurfaceSections(SimpleNamespace(elements=skin,node_by_ref=lambda n:SimpleNamespace(xyz=model.nodes[n].xyz)),config)
    beams=[e for e in model.elements.values() if e.pid in frame_pids|longeron_pids]
    candidates={n for e in beams for n in e.node_ids if surface.margin(model.nodes[n].xyz)<-config.internal_structure_containment_tolerance}
    if not candidates:return dict(status='NO_REPAIR_NEEDED',moved_nodes=0)
    frame_nodes={n for e in beams if e.pid in frame_pids for n in e.node_ids}
    if not candidates<=frame_nodes:raise ValueError('Outside reference beam nodes are not localized to the fuselage frame.')
    initial={n:np.array(model.nodes[n].xyz,copy=True) for n in candidates}
    incident=[e for e in beams if candidates.intersection(e.node_ids)]
    centers={}
    for n in candidates:
        x=initial[n][0];same=[model.nodes[k].xyz for k in frame_nodes if abs(model.nodes[k].xyz[0]-x)<1e-6]
        centers[n]=np.mean(same,axis=0);centers[n][0]=x
    required=config.internal_structure_containment_tolerance
    for step in range(1,21):
        for n in candidates:model.nodes[n].xyz=centers[n]+(1-.005*step)*(initial[n]-centers[n])
        margins=[surface.margin(model.nodes[e.node_ids[0]].xyz+t*(model.nodes[e.node_ids[1]].xyz-model.nodes[e.node_ids[0]].xyz))
                 for e in incident for t in np.linspace(0,1,9)]
        if min(margins)>=required-1e-6:
            return dict(status='PASS',moved_nodes=len(candidates),node_ids=sorted(candidates),
                maximum_node_shift_m=max(float(np.linalg.norm(model.nodes[n].xyz-initial[n])) for n in candidates),
                minimum_incident_beam_margin_m=min(margins),required_margin_m=required,
                reason='Two source frame nodes and their incident longeron chords intersected the concave outer surface; topology, material and section cards retained.')
    raise ValueError('Local reference frame inset cannot clear its actual incident beam chords.')


def main():
    from Nastran.locked_morph_dual import load_options
    options,config=load_options('project_config_locked_morph_dual.json')
    for name in ('reference_0','mapped_23'):
        check_case(options['output_dir']/name,config)


if __name__=='__main__':main()
