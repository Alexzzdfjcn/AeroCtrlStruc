"""Frozen Chapter 5 configuration and write-boundary checks."""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'project_config_ch5_rt_ase.json'
OUTPUT = ROOT / 'output/MA37B_RT_Ch5_ASE/m1_modal_baseline'
STUDY_OUTPUT = OUTPUT.parent
V2_CONFIG = ROOT / 'project_config_ch5_rt_ase_v2.json'
V2_OUTPUT = ROOT / 'output/MA37B_RT_Ch5_ASE_v2'
_WRITE_ROOT = ContextVar('ch5_write_root', default=STUDY_OUTPUT)
T_FRD = np.diag([-1., 1., -1.])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output_path(path, config=None):
    path = Path(path).resolve()
    root = V2_OUTPUT if config is not None and config.get('schema') == 'ch5_rt_ase_v2' else _WRITE_ROOT.get()
    require(path == root or root in path.parents, f'Output must remain in {root.name}.')
    return path


@contextmanager
def output_scope(config):
    """Scope unchanged legacy helpers to one study; restore even after failure."""
    token = _WRITE_ROOT.set(V2_OUTPUT if config['schema'] == 'ch5_rt_ase_v2' else STUDY_OUTPUT)
    try:
        yield
    finally:
        _WRITE_ROOT.reset(token)


def load_config(path=CONFIG):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    require(data['schema'] in ('ch5_rt_ase_m1_v1', 'ch5_rt_ase_v2'), 'Unsupported Chapter 5 schema.')
    require(isinstance(data['solver_enabled'], bool), 'solver_enabled must be boolean.')
    require([c['mach'] for c in data['conditions']] == [.6, 1.4, 4., 8., 12.], 'Five Mach conditions required.')
    require(data['modal']['elastic_count'] == 12 and data['modal']['selection'] == 'lowest_global_elastic',
            'Require lowest 12 global lifting-surface/aircraft elastic modes.')
    require(data['remote']['password_environment'] == 'MA37B_SSH_PASSWORD', 'Password environment changed.')
    require(Path(data['local_scratch']).drive.upper() == 'D:', 'Scratch must be on D:.')
    for key in ('output_dir', 'm2_output_dir', 'm3_output_dir', 'm4_output_dir'):
        if key in data:
            data[key] = str(output_path(ROOT / data[key], data))
    if data['schema'] == 'ch5_rt_ase_v2':
        require(Path(data['output_dir']) == V2_OUTPUT / 'm1_modal_baseline', 'Unexpected v2 modal root.')
        for key in ('handoff', 'source_case', 'static_surrogate', 'piston_calibration'):
            data[key] = str((ROOT / data[key]).resolve())
        data['ch4_root'] = str(ROOT)
        data['_config_path'] = str(path)
    return data


def hardware_mass(config, scales):
    scales = np.asarray(scales, dtype=float)
    require(scales.shape == (4,) and np.all((scales >= .5) & (scales <= 1.5)), 'Invalid structure scales.')
    group = np.asarray(config['hardware']['group_baseline_mass_kg'])
    return float(config['hardware']['mass_struct_max_kg'] + group @ (scales - 1.))


def chapter4_module(config, name):
    """Import the named read-only upstream module without writing bytecode there."""
    require(name in ('ch4_config', 'ch4_structure', 'ch4_aero_static'), 'Unsupported upstream module.')
    key = 'Nastran.' + name
    if key in sys.modules:
        return sys.modules[key]
    if Path(config['ch4_root']).resolve() == ROOT:
        return importlib.import_module(key)
    if name != 'ch4_config':
        chapter4_module(config, 'ch4_config')
    if name == 'ch4_aero_static':
        chapter4_module(config, 'ch4_structure')
    path = Path(config['ch4_root']) / 'Nastran' / (name + '.py')
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.modules[key] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module
