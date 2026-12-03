"""Body-design mapping from MA37B_Base_New's actual cubic Sculptor cage.

Material density, shell thickness and beam sections are retained; mass is
integrated again on each design, without reference-EID NSM mass freezing.
"""
import csv
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import BSpline

PROJECT=Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:sys.path.insert(0,str(PROJECT))
from Nastran.sculptor_material_map import transform_structure
from Nastran.generated_structure_validation import check_model
from pyNastran.bdf.bdf import read_bdf
from project_io.cbaero_fem_reader import read_native_msh


class SculptorBodyMap:
    def __init__(self, control_points, parameters):
        cp=np.asarray(control_points,float).reshape(2,2,6,3)
        self.lo=cp.min(axis=(0,1,2));self.hi=cp.max(axis=(0,1,2))
        if not (np.allclose(cp[:,:,:,0],cp[0,0,:,0]) and
                np.allclose(cp[:,:,:,1],np.asarray([self.lo[1],self.hi[1]])[None,:,None]) and
                np.allclose(cp[:,:,:,2],np.asarray([self.lo[2],self.hi[2]])[:,None,None])):
            raise ValueError('机身控制体不是本任务的6×2×2棱柱控制体')
        self.parameters=np.asarray(parameters,float)/1000.
        knots=np.r_[np.zeros(4),[1/3,2/3],np.ones(4)]
        self.longitudinal=BSpline(knots,cp[0,0,:,0],3)
        self.dx=self.longitudinal.derivative()
        self.head=BSpline(knots,np.r_[1.,np.zeros(5)],3)
        self.dhead=self.head.derivative()

    @classmethod
    def from_files(cls, volume, definition):
        text=Path(volume).read_text(encoding='utf-8-sig')
        block=next(b for b in re.findall(r'(?m)^NUB \d+\s*$(.*?)^ENDNUB',text,re.S|re.M)
                   if re.search(r'(?m)^NAME body\s*$',b))
        if not re.search(r'(?m)^NUBDEG 3 1 1\s*$',block) or not re.search(r'(?m)^NUBCPT 6 2 2\s*$',block):
            raise ValueError('本任务仅支持实际的三次/一次/一次机身控制体')
        rows=re.search(r'(?m)^CPT\s*$(.*?)^ENDCPT',block,re.S|re.M).group(1).strip().splitlines()
        data=np.asarray([list(map(float,row.split()[1:])) for row in rows])
        if data.shape!=(24,4) or not np.all(data[:,3]==1.):
            raise ValueError('控制体节点或权重与本任务不一致')
        values={k:float(v) for k,v in re.findall(r'(?m)^\s*deform_by_group\s+(\S+)\s+(\S+)',Path(definition).read_text(encoding='utf-8-sig'))}
        if any(v!=0. for k,v in values.items() if k not in ('Lhead','Hbody','Wbody')):
            raise ValueError('机身DOE结构映射要求其余变构/舵偏组为0')
        return cls(data[:,:3]/1000.,[values[k] for k in ('Lhead','Hbody','Wbody')])

    def apply(self, points, *, jacobian=False):
        points=np.asarray(points,float).reshape(-1,3)
        mapped=points.copy();gradient=np.broadcast_to(np.eye(3),(len(points),3,3)).copy()
        inside=np.all((points>=self.lo-1e-7)&(points<=self.hi+1e-7),axis=1)
        p=points[inside]
        if len(p):
            u=np.clip((p[:,0]-self.lo[0])/(self.hi[0]-self.lo[0]),0.,1.)
            for iteration in range(20):
                correction=(self.longitudinal(u)-p[:,0])/self.dx(u)
                u-=correction
                if np.max(np.abs(correction))<1e-13:break
            if np.max(np.abs(self.longitudinal(u)-p[:,0]))>1e-9:
                raise ValueError('机身控制体参考坐标反解未收敛')
            length,height,width=self.parameters
            mapped[inside,0]+=length*self.head(u)
            mapped[inside,1]+=width*(2*(p[:,1]-self.lo[1])/(self.hi[1]-self.lo[1])-1)
            mapped[inside,2]+=height*(p[:,2]-self.lo[2])/(self.hi[2]-self.lo[2])
            gradient[inside,0,0]+=length*self.dhead(u)/self.dx(u)
            gradient[inside,1,1]+=2*width/(self.hi[1]-self.lo[1])
            gradient[inside,2,2]+=height/(self.hi[2]-self.lo[2])
        if not np.isfinite(mapped).all() or np.any(np.linalg.det(gradient)<=0):
            raise ValueError('机身映射非有限或出现折叠')
        return (mapped,gradient) if jacobian else mapped


def mapped_mass(shape, config):
    root=Path(config['root']);reference=root/(root.name+'_0')
    source_bdf=reference/'structure/structure.bdf'
    source_mesh=reference/(reference.name+'.msh')
    volume=next(Path(config['source']).glob('*.vol'))
    field=SculptorBodyMap.from_files(volume,shape['folder']/(shape['name']+'.def'))
    native0=read_native_msh(source_mesh);native=read_native_msh(shape['msh'])
    if not (np.array_equal(native0.connectivity,native.connectivity) and np.array_equal(native0.region_ids,native.region_ids)):
        raise ValueError('源与目标原生表面拓扑不一致')
    surface_error=float(np.linalg.norm(field.apply(native0.xyz)-native.xyz,axis=1).max())
    if surface_error>1e-6:raise ValueError('结构控制体映射未复现实际Sculptor外形')
    roles_path=reference/'structure/results_analysis/structural_property_roles.csv'
    with roles_path.open(encoding='utf-8',newline='') as stream:
        roles={int(r['pid']):r['role'] for r in csv.DictReader(stream)}
    model=read_bdf(str(source_bdf),xref=False,validate=True,debug=False)
    original_ids=(set(model.nodes),set(model.elements),set(model.properties),set(model.rigid_elements))
    mapping=transform_structure(model,field)
    state=check_model(model,roles)
    if original_ids!=(set(model.nodes),set(model.elements),set(model.properties),set(model.rigid_elements)):
        raise ValueError('结构映射改变了构件或连接身份')
    folder=Path(shape['folder'])/'structure';results=folder/'results_analysis'
    results.mkdir(parents=True,exist_ok=True)
    output=folder/'structure.bdf'
    with TemporaryDirectory(dir=folder,prefix='.mapped_') as temporary:
        prepared=Path(temporary)/'structure.bdf'
        model.write_bdf(str(prepared),size=16,is_double=False)
        reread=read_bdf(str(prepared),xref=False,validate=True,debug=False)
        final=check_model(reread,roles)
        if not np.allclose([state['mass_kg'],*state['cg_m']],[final['mass_kg'],*final['cg_m']],rtol=1e-12,atol=1e-10):
            raise ValueError('映射结构写卡回读质量/质心不一致')
        prepared.replace(output)
    shutil.copy2(roles_path,results/'structural_property_roles.csv')
    state=final
    state.update(shape_id=shape['id'],shape=shape['name'],input_mesh=str(Path(shape['msh']).resolve()),
        source_config=str(Path(config['structure_config']).resolve()),source_bdf=str(source_bdf.resolve()),
        bdf=str(output.resolve()),structure_generation='sculptor_cubic_body_map',
        mass_definition='density_integrated_design_geometry; fixed thickness/sections; no NSM mass freezing',
        native_surface_mapping_max_error_m=surface_error,material_map=mapping,solver_calls=0,native_status='NOT_RUN')
    (results/'mass_properties.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (results/'文件说明.txt').write_text('mass_properties.json：本构型结构材料自重kg、BASIC质心m、质心惯量kg·m²；与新零号共用构件/属性/连接身份，按实际Sculptor三次机身场映射几何，再按原密度重积分质量。未冻结逐单元质量，未运行Nastran。structural_property_roles.csv为PID语义。\n',encoding='utf-8')
    return state


def prepare_body_mass(shape, config):
    if shape['id']==0:
        from ma37b_structure_mass import build_mass
        state=build_mass(shape,config['structure_config'])
        state['structure_generation']='reference_layout_current_generator'
        state['native_surface_mapping_max_error_m']=0.
        path=shape['folder']/'structure/results_analysis/mass_properties.json'
        path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return state
    folder=shape['folder']/'structure'
    output=folder/'structure.bdf';summary=folder/'results_analysis/mass_properties.json'
    reference=Path(config['root'])/(Path(config['root']).name+'_0')/'structure/structure.bdf'
    if list(folder.glob('*.op2')) or list(folder.glob('*.f06')):
        raise ValueError('本构型结构目录已有原生分析结果，未自动改写')
    if output.exists():
        if not summary.is_file():raise ValueError('已有结构缺少本任务质量来源记录，未覆盖')
        previous=json.loads(summary.read_text(encoding='utf-8'))
        if (previous.get('shape_id')!=shape['id'] or previous.get('native_status')!='NOT_RUN' or
                Path(previous.get('source_config','')).resolve()!=Path(config['structure_config']).resolve() or
                Path(previous.get('input_mesh','')).resolve()!=Path(shape['msh']).resolve() or
                output.stat().st_mtime_ns>summary.stat().st_mtime_ns):
            raise ValueError('已有结构不是本任务未求解输入或被另行修改，未覆盖')
        if (previous.get('structure_generation')=='sculptor_cubic_body_map' and
                previous.get('design_parameters_mm')==list(shape['parameters']) and
                output.stat().st_mtime_ns>=max(reference.stat().st_mtime_ns,Path(shape['msh']).stat().st_mtime_ns,
                                               Path(config['structure_config']).stat().st_mtime_ns)):
            roles_path=folder/'results_analysis/structural_property_roles.csv'
            with roles_path.open(encoding='utf-8',newline='') as stream:
                roles={int(r['pid']):r['role'] for r in csv.DictReader(stream)}
            check_model(read_bdf(str(output),xref=False,validate=True,debug=False),roles)
            return previous
    print(f"[结构映射] {shape['name']}：原生机身场与实际几何质量积分",flush=True)
    state=mapped_mass(shape,config)
    state['design_parameters_mm']=list(shape['parameters'])
    summary.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for name in ('main_sol103.bdf','material.bdf','connections.bdf'):
        path=folder/name
        if path.is_file():path.unlink()
    return state
