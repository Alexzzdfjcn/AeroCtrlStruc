"""Apply nominal sections and flange-only skin connections to a generated wing box."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from mesh.mesh_data import Rbe3Connection
from Nastran.beam_shell_connections import configure_moment_connections
from Nastran.skin_flange_revision import SkinTriangles, interface_nodes, patch_check
from Nastran.sol103_shell_wingbox import REMOVED_ROLES
from Nastran.structure_sections import TARGET_PREFIXES, nominal_area, rectangle_section


def _nominal_sections(model, config):
    removed = {element.eid for element in model.beam_elements if element.component_name in REMOVED_ROLES}
    model.beam_elements[:] = [element for element in model.beam_elements if element.eid not in removed]
    for eid in removed:
        model.internal_element_owner_components.pop(eid, None)
    for name, ids in model.fuselage_support_element_ids_by_component.items():
        model.fuselage_support_element_ids_by_component[name] = [eid for eid in ids if eid not in removed]
    properties = {prop.pid: prop for prop in model.beam_properties}
    next_pid = max(prop.pid for prop in model.beam_properties+model.internal_shell_properties)+1
    clones = {}
    rebuilt = []
    for element in model.beam_elements:
        role = element.component_name
        if not role.startswith(TARGET_PREFIXES):
            rebuilt.append(element)
            continue
        key = (element.pid, role)
        if key not in clones:
            section = rectangle_section(nominal_area(role, config))
            prop = replace(properties[element.pid], pid=next_pid, area=section['area_m2'],
                           i1=section['i1_m4'], i2=section['i2_m4'], j=section['jt_m4'], component_name=role)
            model.beam_properties.append(prop)
            clones[key] = next_pid
            next_pid += 1
        rebuilt.append(replace(element, pid=clones[key]))
    model.beam_elements[:] = rebuilt
    used = {element.pid for element in rebuilt}
    model.beam_properties[:] = [prop for prop in model.beam_properties if prop.pid in used]
    return len(removed), len(clones)


def _material_view(mesh, model):
    nodes = {node.structural_nid: SimpleNamespace(xyz=np.asarray(node.xyz)) for node in mesh.nodes}
    nodes.update({node.nid: SimpleNamespace(xyz=np.asarray(node.xyz)) for node in model.beam_nodes})
    owners = {component.structural_pid: component.component_name for component in mesh.components}
    elements, roles = {}, {}
    for element in mesh.elements:
        ids = [mesh.node_by_ref(nid).structural_nid for nid in element.node_refs]
        elements[element.structural_eid] = SimpleNamespace(type=element.element_type, pid=element.structural_pid,
                                                          node_ids=ids)
        roles[element.structural_eid] = ('skin_shell', (owners[element.structural_pid],))
    for element in model.internal_shell_elements:
        elements[element.eid] = SimpleNamespace(type='CTRIA3' if len(element.node_ids) == 3 else 'CQUAD4',
                                                pid=element.pid, node_ids=list(element.node_ids))
        roles[element.eid] = (element.component_name, tuple(model.internal_element_owner_components[element.eid]))
    for element in model.beam_elements:
        elements[element.eid] = SimpleNamespace(type='CBEAM', pid=element.pid, node_ids=[element.ga, element.gb])
        roles[element.eid] = (element.component_name, tuple(model.internal_element_owner_components[element.eid]))
    return SimpleNamespace(nodes=nodes, elements=elements), roles


def finish_shell_wingbox(mesh, model, config):
    """Keep material topology while replacing skin interpolation at actual outer flanges."""
    if any(len(element.node_refs) != 3 for element in mesh.elements):
        raise ValueError('Nominal shell wing-box generation requires the original triangular skin.')
    removed, section_count = _nominal_sections(model, config)
    from Nastran.central_box import conform_tail_stiffeners
    tail_junctions = conform_tail_stiffeners(model)
    joint_nodes = {node.nid for node in model.beam_nodes
                   if node.component_name.startswith('internal_wing_chain_')}
    rib_nodes = {n for element in model.internal_shell_elements
                 if element.component_name == 'internal_wing_rib_panel' for n in element.node_ids}
    spar_nodes = {n for element in model.internal_shell_elements
                  if element.component_name == 'internal_wing_spar_web' for n in element.node_ids}
    missing = joint_nodes - (rib_nodes & spar_nodes)
    if missing:
        raise ValueError(f'Wing spar/rib intersection has unjoined GRID points: {sorted(missing)[:8]}.')
    configure_moment_connections(mesh, model, config)
    view, roles = _material_view(mesh, model)
    skin = SkinTriangles(view, roles)
    interfaces = interface_nodes(view, roles, model.wing_box_flange_nodes or None)
    references = {connection.refgrid: connection for connection in model.modal_rbe3_connections}
    if len(references) != len(model.modal_rbe3_connections):
        raise ValueError('Duplicate RBE3 reference in the generated wing box.')
    direct = {nid for nid, connection in references.items()
              if set(connection.independent_nids) <= skin.skin_nodes}
    next_id = max([element.eid for element in model.beam_elements+model.internal_shell_elements]
                  +[connection.eid for connection in model.modal_rbe3_connections+model.modal_rbe2_connections])+1
    retained = [connection for connection in model.modal_rbe3_connections if connection.refgrid not in direct]
    changed = added = dropped = 0
    for nid in sorted(set(interfaces) | direct):
        old = references.get(nid)
        if nid in skin.skin_nodes or (old is not None and nid not in direct):
            continue
        interface = interfaces.get(nid)
        face = skin.projected(view.nodes[nid].xyz, interface) if interface else None
        if face is None:
            if nid in model.wing_box_flange_nodes:
                raise ValueError(f'Wing flange GRID {nid} has no own-side skin triangle.')
            dropped += int(old is not None)
            continue
        _, supports, _, _ = face
        patch_check(view, nid, supports)
        if old is None:
            connection = Rbe3Connection(next_id, nid, list(supports), 'shell_wingbox_skin_flange',
                                        nid, False, '123456', '123')
            next_id += 1
            added += 1
        else:
            connection = replace(old, independent_nids=list(supports),
                                 reference_components='123456', independent_components='123')
            changed += 1
        retained.append(connection)
    attached = {connection.refgrid for connection in retained
                if set(connection.independent_nids) <= skin.skin_nodes}
    missing = model.wing_box_flange_nodes.keys() - attached
    if missing:
        raise ValueError(f'Generated wing flange connections are missing: {sorted(missing)[:8]}.')
    from Nastran.aft_cap_connections import aft_cap_support_patches
    cap_patches, cap_state = ([], {})
    if config.fuselage_aft_bulkhead_enabled:
        cap_patches, cap_state = aft_cap_support_patches(view, roles,
            {c.refgrid for c in retained}, config.internal_structure_min_clearance)
    for patch in cap_patches:
        retained.append(Rbe3Connection(next_id, patch['reference_grid'], patch['support_grids'],
            'fuselage_aft_cap_support', patch['reference_grid'], False, '123', '123'))
        next_id += 1
    model.modal_rbe3_connections[:] = retained
    used = {nid for element in model.internal_shell_elements for nid in element.node_ids}
    used.update(nid for element in model.beam_elements for nid in (element.ga, element.gb))
    for connection in model.modal_rbe3_connections:
        used.update([connection.refgrid, *connection.independent_nids])
    for connection in model.modal_rbe2_connections:
        used.update([connection.independent_nid, *connection.dependent_nids])
    used.update(mass.nid for mass in model.concentrated_masses)
    unused = {node.nid for node in model.beam_nodes if node.nid not in used}
    model.beam_nodes[:] = [node for node in model.beam_nodes if node.nid not in unused]
    for nid in unused:
        model.internal_node_owner_components.pop(nid, None)
    return dict(aft_cap_support_connections_added=len(cap_patches),
                aft_cap_support_points_outside_material=len(cap_state.get('outside_closing_skin_footprint', [])),
                tail_embedded_shell_grids=tail_junctions['embedded_shell_grids'],
                tail_merged_junction_grids=tail_junctions['merged_junction_grids'],
                tail_split_stiffeners=tail_junctions['split_stiffeners'],
                tail_split_shell_facets=tail_junctions['split_shell_facets'],
                tail_collapsed_micron_facets=tail_junctions.get('collapsed_micron_facets', 0),
                wing_spar_rib_joint_grids=len(joint_nodes), wing_flange_grids=len(model.wing_box_flange_nodes),
                removed_cap_elements=removed, nominal_rectangular_sections=section_count,
                flange_connections_replaced=changed, flange_connections_added=added,
                nonflange_skin_connections_removed=dropped, removed_unused_internal_grids=len(unused))
