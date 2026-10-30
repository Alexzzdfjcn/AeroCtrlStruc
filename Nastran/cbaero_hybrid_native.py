"""MSC Rigid/Flexible Aerodynamics inputs, with one common structure."""

from pathlib import Path
import copy
import os
from contextlib import contextmanager

import numpy as np

from Nastran.case_control import write_main_sol144_caero
from Nastran.pynastran_adapter import format_bdf_card


@contextmanager
def preserve_identical_inputs(paths):
    previous={Path(p):(Path(p).read_bytes(),Path(p).stat()) for p in paths if Path(p).is_file()}
    try:
        yield
    finally:
        for p,(data,stat) in previous.items():
            if p.is_file() and p.read_bytes()==data:
                os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))


def write_input(path,text):
    path=Path(path)
    if not path.is_file() or path.read_text(encoding='ascii')!=text:
        path.write_text(text,encoding='ascii')


def run_job(config):
    from Nastran.runner import run_nastran
    directory = Path(config.output_dir).resolve()
    # scr=no preserves the rigid database for the flexible run. Only remove this
    # entry's previous database immediately before explicitly rerunning it.
    for path in [*directory.glob('main_sol144.DBALL*'), directory/'main_sol144.IFPDAT']:
        if path.is_file() and path.resolve().parent == directory:
            path.unlink()
    result=run_nastran(directory, config, bdf_filename='main_sol144.bdf')
    temporary=directory/'main_sol144.IFPDAT'
    if temporary.is_file() and temporary.resolve().parent==directory:
        temporary.unlink()
    return result


def card(fields):
    return ''.join(format_bdf_card(fields, size=16))


def matrix(name, aero_ids, forces_per_q):
    text = card(['DMIK', name, 0, 9, 1, 0, 0, None, 1])
    rows = [(int(n), component+1, float(value), None)
            for n, f in zip(aero_ids, forces_per_q) for component, value in enumerate(f) if value != 0.]
    for start in range(0, len(rows), 5000):
        text += card(['DMIK', name, 1, 1, None, *[x for r in rows[start:start+5000] for x in r]])
    return text


def write_external_mesh(path, mesh, structural_ids, regions, aero_reference, coordinates,
                        control_cid, f0, fdelta, q_pa, *, falpha=None):
    aero_ids = 1000001+np.arange(len(mesh.node_ids))
    ids = {int(n): int(a) for n, a in zip(mesh.node_ids, aero_ids)}
    text = '$ CBAERO full-surface external rigid aerodynamics; forces per q and per radian.\n'
    text += card(aero_reference)
    for fields in coordinates:
        text += card(fields)
    for aid, nid, xyz in zip(aero_ids, structural_ids, mesh.xyz):
        text += card(['AEGRID', int(aid), 0, *map(float, xyz)])
        alist = 31000001+int(aid)-1000001
        text += card(['AELIST', alist, int(aid)])
        text += card(['SPLINRB', 32000001+int(aid)-1000001, None, alist, 'BOTH', int(nid), '123456'])
    for i, (tri, region) in enumerate(zip(mesh.connectivity, regions)):
        text += card(['AETRIA3', 2000001+i, int(region), *[ids[int(n)] for n in tri]])
    elevator_nodes = sorted({ids[int(n)] for tri, region in zip(mesh.connectivity, regions)
                             if int(region) == 4 for n in tri})
    if not elevator_nodes:
        raise ValueError('Missing elevator nodes in the external aerodynamic mesh.')
    text += card(['AELIST', 33000001, *elevator_nodes])
    text += card(['AEPARM', 5001, 'ANGLEA', 'RADIANS'])
    for ident, label in ((5002, 'PITCH'), (5003, 'URDD3'), (5004, 'URDD5')):
        text += card(['AESTAT', ident, label])
    text += card(['AESURF', 6001, 'ELEV', control_cid, 33000001, None, None, 1., 'NOLDW',
                  1.7, 5.1, -np.pi/6., np.pi/6.])
    # AEFORCE specifies complete loads at each UXVEC state. The intercept is
    # present in every state; Nastran fits derivatives from their differences.
    for ident, label, name, values in ((101, 'INTERCPT', 'CBREF', f0),
                                      (102, 'ELEV', 'CBELEV', f0+fdelta),
                                      (103, 'ANGLEA', 'CBAOA', f0 if falpha is None else f0+falpha)):
        text += card(['UXVEC', ident, *([None]*7), label, 1.])
        text += card(['AEFORCE', 4., 'ASYMM', 'ASYMM', ident, 'AERO', None, name])
        # Nastran accepts an explicit zero row for a prescribed, unused state.
        if not np.any(values):
            text += card(['DMIK', name, 0, 9, 1, 0, 0, None, 1])
            text += card(['DMIK', name, 1, 1, None, int(aero_ids[0]), 3, 0., None])
        else:
            text += matrix(name, aero_ids, values/q_pa)
    write_input(path,text)


def write_trim(path, q_pa, *, alpha=0., delta=None, aeqr=1., free_pitch_acceleration=False,
               upward_load_factor=None):
    if upward_load_factor is not None:
        if alpha is not None or free_pitch_acceleration:
            raise ValueError('Fixed load factor requires free alpha and zero pitch acceleration.')
        fields = ['TRIM', 1, 4., float(q_pa), 'PITCH', 0., 'URDD3', -float(upward_load_factor), float(aeqr)]
    else:
        fields = ['TRIM', 1, 4., float(q_pa), 'ANGLEA', float(alpha), 'PITCH', 0., float(aeqr)]
    if not free_pitch_acceleration:
        fields += ['URDD5', 0.]
    if delta is not None:
        fields += ['ELEV', float(delta)]
    write_input(path,card(['PARAM', 'AUNITS', 1./9.80665])+card(fields))


def write_job(config, directory, structure, constraints, aero_file, trim_file, *, rigid=False, rigid_database=None,
              export_loads=True,export_panel_results=True):
    directory = Path(directory)
    local = copy.deepcopy(config)
    local.output_dir = str(directory.resolve())
    if rigid:
        local.sol144_iter_parameter_override = False
        local.sol144_aesmeth = 'ITER'
        local.nastran_command_args = [a for a in local.nastran_command_args if not a.lower().startswith('scr=')]+['scr=no']
    if export_loads:
        local.executive_lines_sol144 = list(local.executive_lines_sol144)+[
            'COMPILE AESTATRS SOUIN=MSCSOU NOLIST',
            "ALTER 'ADD5.*PRG,PERG,PIRG'",
            'OUTPUT4 PRG,PERG,PIRG,,//0/90/0//17 $', 'ENDALTER']
    path = directory/'main_sol144.bdf'
    previous=(path.read_bytes(),path.stat()) if path.is_file() else None
    empty = directory/'coupling_in_structure.bdf'
    write_input(empty,'$ Coupling is contained in the shared structural INCLUDE.\n')
    relative = lambda p: os.path.relpath(Path(p).resolve(), directory.resolve()).replace('\\', '/')
    write_main_sol144_caero(local, path, relative(structure), relative(empty),
        relative(constraints), relative(aero_file), relative(trim_file))
    text = path.read_text()
    if rigid or not export_panel_results:
        # Vector AEFORCE input has no scalar aerodynamic pressure result table.
        text = text.replace('    APRES = ALL\n', '')
    if not export_panel_results:
        # AEQR=0 external loads exist in the structural G-set, not as internal panel PAK.
        text = text.replace('    AEROF = ALL\n', '')
    text = text.replace('CEND\n', 'CEND\n'+('AECONFIG = RAERO\n' if rigid else
        'AERCONFIG = RAERO\n' if rigid_database else ''), 1)
    if rigid_database:
        text = (f"ASSIGN RAERO = '{relative(rigid_database)}'\n"
                'DBLOCATE DATABLK=(AEUSETS,GDAK,GPAK,GPGK,QKPRESS,ADBQKV0,\n'
                '                 MPJN2O,ADBFJV0,ADBINDX,ADBUXV,ADBWJV,\n'
                '                 SAEMPRK,GDKSK) LOGICAL=RAERO\n')+text
    if export_loads:
        text = "ASSIGN OUTPUT4='structural_airloads.op4',UNIT=90,FORM=FORMATTED\n"+text
    path.write_text(text, encoding='ascii')
    if previous and path.read_bytes()==previous[0]:
        os.utime(path,ns=(previous[1].st_atime_ns,previous[1].st_mtime_ns))
    from Nastran.output_layout import describe_task_directory
    describe_task_directory(directory, '原生外部刚性气动配置及数据库生成。' if rigid else (
        '读取外部刚性数据库，进行内部气动弹性反馈配平。' if rigid_database else '内部CAERO原生气动力／配平算例。'),
        parameters={'AESTOL': local.sol144_aestol}, inputs=[structure, constraints, aero_file, trim_file],
        depends_on=[rigid_database] if rigid_database else [])
    return local


def prepare_pilot(config, root):
    """A small free plate for validating the native external / flexible interface."""
    from pyNastran.bdf.bdf import BDF
    from project_io.cbaero_fem_reader import CbaeroSurface
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    model = BDF(debug=False)
    points = np.array([[x, y, 0.] for y in np.linspace(-2., 2., 5) for x in np.linspace(0., 1.5, 5)])
    for n, xyz in enumerate(points, 1):
        model.add_grid(n, xyz)
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    model.add_pshell(1, 1, .02, mid2=1, mid3=1)
    triangles = []
    mean_reference=config.sol144_cbaero_hybrid.get('trim_reference_method','point')=='fuselage_area_mean'
    for j in range(4):
        for i in range(4):
            n = j*5+i+1
            faces=((n,n+1,n+5),(n+1,n+6,n+5)) if mean_reference and j>=2 else ((n,n+1,n+6),(n,n+6,n+5))
            for tri in faces:
                triangles.append(tri)
                model.add_ctria3(len(triangles), 1, tri)
    if not mean_reference:
        model.add_suport([13], ['35'])
        model.add_spc1(1, '1246', [13])
        model.add_param('GRDPNT', [0])
    model.write_bdf(str(root/'structure.bdf'), size=16)
    if mean_reference:
        from Nastran.trim_mean_reference import write_mean_constraints
        write_mean_constraints(model,[.75,0.,0.],config,root/'constraints.bdf',[(13,3),(13,5)],skin_pid=1)
    else:
        (root/'constraints.bdf').write_text('$ Pilot constraints are in the common structure.\n')
    mesh = CbaeroSurface(np.arange(1, 26), points, np.arange(1, 33), np.array(triangles), np.full(32, 4))
    coord = [['CORD2R', 1, 0, .75, 0., 0., .75, 0., -1., -.25, 0., 0.],
             ['CORD2R', 2, 0, .75, 0., 0., .75, 0., 1., 1.75, 0., 0.]]
    reference = ['AEROS', 0, 1, 1.5, 4., 6.]
    f0 = np.zeros((25, 3)); fd = f0.copy()
    f0[np.isclose(points[:, 0], .375), 2] = -20.
    fd[np.isclose(points[:, 0], 1.125), 2] = 100.
    directory = root/'rigid_aero'; directory.mkdir(exist_ok=True)
    write_external_mesh(directory/'aero.bdf', mesh, mesh.node_ids, mesh.region_ids,
                        reference, coord, 2, f0, fd, 13406.99941)
    write_trim(directory/'trim.bdf', 13406.99941)
    local = copy.deepcopy(config)
    local.trim_control_surface = 'pilot'
    local.extra_case_control_lines_sol144 = []
    local.nastran_command_args = ['memory=2gb', 'smp=2']
    rigid = write_job(local, directory, root/'structure.bdf', root/'constraints.bdf',
                      directory/'aero.bdf', directory/'trim.bdf', rigid=True)
    internal = BDF(debug=False)
    internal.add_aeros(1.5, 4., 6., acsid=0, rcsid=1)
    for fields in coord:
        internal.add_card(fields, fields[0], is_list=True)
    internal.add_paero1(1)
    for eid, y in ((2001, -2.), (3001, 0.)):
        internal.add_caero1(eid, 1, 1, [0., y, 0.], 1.5, [0., y+2., 0.], 1.5, nspan=4, nchord=4)
        internal.add_set1(eid, list(mesh.node_ids))
        internal.add_spline1(eid, eid, eid, eid+15, eid)
    internal.add_aelist(1100, [eid+i for eid in (2001, 3001) for i in range(16) if i % 4 >= 2])
    internal.add_aesurf(6001, 'ELEV', 2, 1100)
    for ident, label in ((5001, 'ANGLEA'), (5002, 'PITCH'), (5003, 'URDD3'), (5004, 'URDD5')):
        internal.add_aestat(ident, label)
    internal.write_bdf(str(root/'caero.bdf'), size=16)
    return local, rigid, mesh, f0, fd
