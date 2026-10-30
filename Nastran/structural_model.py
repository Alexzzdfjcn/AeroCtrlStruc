from __future__ import annotations

from math import sqrt
from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import select_card_comments
from mesh.mesh_data import BeamNode, EquivalentBeamModel, PreparedNode, PreparedSurfaceMesh
from Nastran.mass_model import ModalMassDistribution, resolve_modal_mass_distribution
from Nastran.pynastran_adapter import new_bulk_model, resolve_bulk_field_size, write_bulk_include


def _distance_squared(point_a: tuple[float, float, float], point_b: tuple[float, float, float]) -> float:
    return sum((coord_a - coord_b) ** 2 for coord_a, coord_b in zip(point_a, point_b))


def _cross_norm(
    vector_a: tuple[float, float, float],
    vector_b: tuple[float, float, float],
) -> float:
    cross = (
        vector_a[1] * vector_b[2] - vector_a[2] * vector_b[1],
        vector_a[2] * vector_b[0] - vector_a[0] * vector_b[2],
        vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0],
    )
    return sqrt(sum(component * component for component in cross))


def select_free_trim_support_nodes(
    mesh: PreparedSurfaceMesh,
    reference_point: tuple[float, float, float],
) -> tuple[PreparedNode, PreparedNode, PreparedNode]:
    if len(mesh.nodes) < 3:
        raise ValueError("At least three structural nodes are required to build a free-trim SUPORT1 definition.")

    sorted_nodes = sorted(mesh.nodes, key=lambda node: _distance_squared(node.xyz, reference_point))
    node_a = sorted_nodes[0]

    node_b = next(
        (node for node in sorted_nodes[1:] if _distance_squared(node.xyz, node_a.xyz) > 0.0),
        None,
    )
    if node_b is None:
        raise ValueError("Failed to select a second distinct structural node for free-trim SUPORT1 generation.")

    vector_ab = tuple(coord_b - coord_a for coord_a, coord_b in zip(node_a.xyz, node_b.xyz))
    node_c = next(
        (
            node
            for node in sorted_nodes[1:]
            if node.structural_nid not in {node_a.structural_nid, node_b.structural_nid}
            and _cross_norm(
                vector_ab,
                tuple(coord_c - coord_a for coord_a, coord_c in zip(node_a.xyz, node.xyz)),
            )
            > 1.0e-12
        ),
        None,
    )
    if node_c is None:
        raise ValueError(
            "Failed to select a third non-collinear structural node for free-trim SUPORT1 generation."
        )
    return node_a, node_b, node_c


def _beam_node_by_id(beam_model: EquivalentBeamModel, grid_id: int) -> BeamNode:
    beam_node = next((node for node in beam_model.beam_nodes if node.nid == grid_id), None)
    if beam_node is None:
        raise ValueError(f"Equivalent beam model is missing reference GRID {grid_id}.")
    return beam_node


def _component_beam_nodes(beam_model: EquivalentBeamModel, component_name: str) -> list[BeamNode]:
    return [node for node in beam_model.beam_nodes if node.component_name == component_name]


def _beam_nodes_are_non_collinear(
    node_a: BeamNode,
    node_b: BeamNode,
    node_c: BeamNode,
) -> bool:
    vector_ab = tuple(coord_b - coord_a for coord_a, coord_b in zip(node_a.xyz, node_b.xyz))
    vector_ac = tuple(coord_c - coord_a for coord_a, coord_c in zip(node_a.xyz, node_c.xyz))
    return _cross_norm(vector_ab, vector_ac) > 1.0e-12


def _unique_structural_nodes_by_nid(mesh: PreparedSurfaceMesh) -> dict[int, PreparedNode]:
    unique_nodes: dict[int, PreparedNode] = {}
    for node in mesh.nodes:
        existing = unique_nodes.get(node.structural_nid)
        if existing is not None and existing.xyz != node.xyz:
            raise ValueError(
                f"Structural GRID {node.structural_nid} maps to inconsistent coordinates: {existing.xyz} vs {node.xyz}."
            )
        unique_nodes.setdefault(node.structural_nid, node)
    return unique_nodes


def _sorted_beam_nodes_for_component(
    beam_model: EquivalentBeamModel,
    component_name: str,
    reference_point: tuple[float, float, float],
) -> list[BeamNode]:
    return sorted(
        _component_beam_nodes(beam_model, component_name),
        key=lambda node: (node.station_index, _distance_squared(node.xyz, reference_point), node.nid),
    )


def _fallback_free_trim_support_beam_nodes(
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    reference_node: BeamNode,
) -> tuple[BeamNode, BeamNode, BeamNode]:
    candidate_nodes = sorted(
        (
            node
            for node in beam_model.beam_nodes
            if node.nid != reference_node.nid and not _is_fuselage_component(node.component_name, config)
        ),
        key=lambda node: (_distance_squared(node.xyz, config.reference_point), node.station_index, node.nid),
    )
    for index, node_b in enumerate(candidate_nodes):
        for node_c in candidate_nodes[index + 1:]:
            if node_b.component_name == node_c.component_name:
                continue
            if _beam_nodes_are_non_collinear(reference_node, node_b, node_c):
                return reference_node, node_b, node_c
    raise ValueError(
        "Failed to select three non-collinear beam GRID points for free-trim SUPORT1 generation."
    )


def select_free_trim_support_beam_nodes(
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
) -> tuple[BeamNode, BeamNode, BeamNode]:
    if beam_model is None or beam_model.reference_grid_id is None:
        raise ValueError(
            "support_mode='free_trim' requires an equivalent beam model with a reference GRID."
        )
    reference_node = _beam_node_by_id(beam_model, beam_model.reference_grid_id)
    shuiwei_left_nodes = _sorted_beam_nodes_for_component(beam_model, "shuiwei_left", config.reference_point)
    shuiwei_right_nodes = _sorted_beam_nodes_for_component(beam_model, "shuiwei_right", config.reference_point)
    if shuiwei_left_nodes and shuiwei_right_nodes:
        node_b = shuiwei_left_nodes[0]
        node_c = shuiwei_right_nodes[0]
        if _beam_nodes_are_non_collinear(reference_node, node_b, node_c):
            return reference_node, node_b, node_c
    return _fallback_free_trim_support_beam_nodes(beam_model, config, reference_node)


def select_free_trim_support_shell_nodes(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
) -> tuple[tuple[BeamNode, PreparedNode], tuple[BeamNode, PreparedNode], tuple[BeamNode, PreparedNode]]:
    if beam_model is None:
        raise ValueError("support_mode='free_trim' requires an equivalent beam model.")
    beam_nodes = select_free_trim_support_beam_nodes(beam_model, config)
    structural_nodes_by_nid = _unique_structural_nodes_by_nid(mesh)
    used_structural_nids: set[int] = set()
    resolved_pairs: list[tuple[BeamNode, PreparedNode]] = []

    for beam_node in beam_nodes:
        shell_ring_nids = beam_model.section_shell_ring_map.get(beam_node.nid, [])
        candidate_nodes = sorted(
            (
                structural_nodes_by_nid[structural_nid]
                for structural_nid in shell_ring_nids
                if structural_nid in structural_nodes_by_nid
            ),
            key=lambda node: (_distance_squared(node.xyz, beam_node.xyz), node.structural_nid),
        )
        if not candidate_nodes:
            raise ValueError(
                f"Beam GRID {beam_node.nid} does not map to any structural shell GRID points for free-trim support."
            )
        shell_node = next(
            (node for node in candidate_nodes if node.structural_nid not in used_structural_nids),
            candidate_nodes[0],
        )
        used_structural_nids.add(shell_node.structural_nid)
        resolved_pairs.append((beam_node, shell_node))

    return resolved_pairs[0], resolved_pairs[1], resolved_pairs[2]


def _is_fuselage_component(component_name: str, config: ProjectConfig) -> bool:
    role = config.beam_component_role_map.get(component_name, "").lower()
    return role == "fuselage" or component_name.lower() == "body"


def _body_cbar_grid_ids(beam_model: EquivalentBeamModel, config: ProjectConfig, reference_grid_id: int) -> list[int]:
    grid_ids: set[int] = set()
    for beam_element in beam_model.beam_elements:
        if _is_fuselage_component(beam_element.component_name, config):
            grid_ids.add(beam_element.ga)
            grid_ids.add(beam_element.gb)
    grid_ids.discard(reference_grid_id)
    return sorted(grid_ids)


def _cg_support_data(
    config: ProjectConfig,
    beam_model: EquivalentBeamModel | None,
) -> tuple[int, list[int], list[int], int, list[str], list[str]]:
    if beam_model is None or beam_model.reference_grid_id is None or beam_model.reference_point_xyz is None:
        raise ValueError(
            "support_mode='cg_spc_suport' requires an equivalent beam model with a reference GRID."
        )
    reference_grid_id = beam_model.reference_grid_id
    reference_shell_nids = sorted(set(beam_model.reference_section_shell_nids))
    body_shell_nids = sorted(set(beam_model.body_section_shell_nids))
    if not reference_shell_nids:
        raise ValueError("No reference-section shell GRID points were found for SPC generation.")
    if not body_shell_nids:
        raise ValueError("No fuselage section shell GRID points were found for SPC1 generation.")
    suport_grid_id = reference_grid_id
    shared_comment_lines = [
        "$ CG-based reference support generated from equivalent beam model\n",
        f"$ center_of_gravity_xyz = {beam_model.center_of_gravity_xyz}\n",
        f"$ reference_grid_id = {reference_grid_id}\n",
        f"$ reference_point = {beam_model.reference_point_xyz}\n",
        f"$ SPC1 {config.spc_id}: reference-section shell GRID count "
        f"{len(reference_shell_nids)} components {config.reference_spc_components}\n",
        f"$ SPC1 {config.spc_id}: fuselage-section shell GRID count "
        f"{len(body_shell_nids)} components {config.body_spc1_components}\n",
    ]
    trim_comment_lines = [
        *shared_comment_lines,
        f"$ trim representative beam GRID = {suport_grid_id}, "
        f"components {config.reference_suport_components}\n",
    ]
    return reference_grid_id, reference_shell_nids, body_shell_nids, suport_grid_id, shared_comment_lines, trim_comment_lines


def _write_structural_model_variant(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
    *,
    material_density: float,
    include_conm2: bool,
    density_comment_label: str,
    modal_mass_distribution: ModalMassDistribution | None = None,
) -> Path:
    model = new_bulk_model()
    model.add_mat1(
        config.material_id,
        config.material_properties.youngs_modulus,
        config.material_properties.shear_modulus,
        config.material_properties.poisson_ratio,
        rho=material_density,
    )

    for component in mesh.components:
        nsm = (
            modal_mass_distribution.component_nsm_kg_m2.get(component.component_name, 0.0)
            if modal_mass_distribution is not None
            else 0.0
        )
        model.add_pshell(
            component.structural_pid,
            mid1=config.material_id,
            t=component.thickness,
            mid2=config.material_id,
            twelveIt3=config.pshell_bending_inertia_ratio,
            mid3=config.material_id,
            tst=config.pshell_transverse_shear_ratio,
            nsm=nsm,
        )

    unique_structural_nodes: dict[int, PreparedNode] = {}
    for node in mesh.nodes:
        existing_node = unique_structural_nodes.get(node.structural_nid)
        if existing_node is not None and existing_node.xyz != node.xyz:
            raise ValueError(
                f"Structural GRID {node.structural_nid} maps to inconsistent coordinates: "
                f"{existing_node.xyz} vs {node.xyz}."
            )
        unique_structural_nodes.setdefault(node.structural_nid, node)

    for structural_nid in sorted(unique_structural_nodes):
        node = unique_structural_nodes[structural_nid]
        model.add_grid(
            structural_nid,
            node.xyz,
            cp=config.structural_cp,
            cd=config.structural_cd,
            ps=config.structural_ps,
            seid=config.structural_seid,
        )

    for element in mesh.elements:
        structural_nodes = [mesh.node_by_ref(node_ref).structural_nid for node_ref in element.node_refs]
        if element.element_type == "CTRIA3":
            model.add_ctria3(element.structural_eid, element.structural_pid, structural_nodes)
        elif element.element_type == "CQUAD4":
            model.add_cquad4(element.structural_eid, element.structural_pid, structural_nodes)
        else:
            raise ValueError(f"Unsupported structural element type: {element.element_type}")

    if beam_model is not None:
        for shell_property in beam_model.internal_shell_properties:
            model.add_pshell(
                shell_property.pid,
                mid1=shell_property.mid,
                t=shell_property.thickness,
                mid2=shell_property.mid,
                twelveIt3=1.0,
                mid3=shell_property.mid,
                tst=config.pshell_transverse_shear_ratio,
            )
        for beam_node in beam_model.beam_nodes:
            model.add_grid(
                beam_node.nid,
                beam_node.xyz,
                cp=config.structural_cp,
                cd=config.structural_cd,
                ps=config.structural_ps,
                seid=config.structural_seid,
            )
        for shell_element in beam_model.internal_shell_elements:
            if len(shell_element.node_ids) == 3:
                model.add_ctria3(shell_element.eid, shell_element.pid, shell_element.node_ids)
            elif len(shell_element.node_ids) == 4:
                model.add_cquad4(shell_element.eid, shell_element.pid, shell_element.node_ids)
            else:
                raise ValueError(
                    f"Unsupported internal shell node count: {len(shell_element.node_ids)}"
                )
        for beam_property in beam_model.beam_properties:
            if config.beam_element_type.upper() == "CBEAM":
                model.add_pbeam(
                    beam_property.pid,
                    beam_property.mid,
                    xxb=[0.0, 1.0],
                    so=["YES", "YES"],
                    area=[beam_property.area, beam_property.area],
                    i1=[beam_property.i1, beam_property.i1],
                    i2=[beam_property.i2, beam_property.i2],
                    i12=[0.0, 0.0],
                    j=[beam_property.j, beam_property.j],
                )
            else:
                model.add_pbar(
                    beam_property.pid,
                    beam_property.mid,
                    A=beam_property.area,
                    i1=beam_property.i1,
                    i2=beam_property.i2,
                    j=beam_property.j,
                )
        for beam_element in beam_model.beam_elements:
            if config.beam_element_type.upper() == "CBEAM":
                model.add_cbeam(
                    beam_element.eid,
                    beam_element.pid,
                    [beam_element.ga, beam_element.gb],
                    x=list(beam_element.orientation),
                    g0=None,
                )
            else:
                model.add_cbar(
                    beam_element.eid,
                    beam_element.pid,
                    [beam_element.ga, beam_element.gb],
                    x=list(beam_element.orientation),
                    g0=None,
                )
        if include_conm2:
            for concentrated_mass in beam_model.concentrated_masses:
                model.add_conm2(
                    concentrated_mass.eid,
                    concentrated_mass.nid,
                    concentrated_mass.mass,
                    cid=0,
                    I=list(concentrated_mass.inertia),
                )

    if modal_mass_distribution is not None:
        if modal_mass_distribution.element_nsm_kg_per_unit:
            element_ids = sorted(modal_mass_distribution.element_nsm_kg_per_unit)
            model.add_nsm(
                config.modal_nsm_set_id,
                "ELEMENT",
                element_ids,
                [modal_mass_distribution.element_nsm_kg_per_unit[eid] for eid in element_ids],
                comment="distributed fuselage non-structural mass",
            )
        for concentrated_mass in modal_mass_distribution.concentrated_masses:
            model.add_conm2(
                concentrated_mass.eid,
                concentrated_mass.attachment_nid,
                concentrated_mass.mass_kg,
                cid=0,
                X=list(concentrated_mass.offset_xyz),
                I=list(concentrated_mass.inertia_kg_m2),
                comment=f"mass_case_item={concentrated_mass.name}",
            )

    prefix_lines = [
        "$ Structural boundary mesh generated from Tecplot surface data\n",
        f"$ Unit system: {config.unit_system}\n",
        f"$ Surface material density written as {material_density:g} kg/m^3 for {density_comment_label}\n",
    ]
    if modal_mass_distribution is not None and modal_mass_distribution.target_total_mass_kg is not None:
        prefix_lines.extend(
            [
                f"$ Active mass case: {config.active_mass_case}\n",
                f"$ Structural mass: {modal_mass_distribution.structural_mass_kg:.9g} kg\n",
                f"$ Target total mass: {modal_mass_distribution.target_total_mass_kg:.9g} kg\n",
            ]
        )
    beam_card_name = "CBEAM" if config.beam_element_type.upper() == "CBEAM" else "CBAR"
    beam_property_card_name = "PBEAM" if config.beam_element_type.upper() == "CBEAM" else "PBAR"
    card_names = [
        "MAT1",
        "PSHELL",
        "GRID",
        "CTRIA3",
        "CQUAD4",
        beam_property_card_name,
        beam_card_name,
    ]
    if include_conm2 or (modal_mass_distribution is not None and modal_mass_distribution.concentrated_masses):
        card_names.append("CONM2")
    if modal_mass_distribution is not None and modal_mass_distribution.element_nsm_kg_per_unit:
        card_names.append("NSM")
    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments(*card_names),
    )


def write_structural_model(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    material_density = 0.0 if config.mass_model.lower() == "beam_conm2" else config.material_properties.density
    return _write_structural_model_variant(
        mesh,
        config,
        output_path,
        beam_model,
        material_density=material_density,
        include_conm2=True,
        density_comment_label=f"mass_model={config.mass_model}",
    )


def write_structural_model_modal(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    modal_mass_distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    return _write_structural_model_variant(
        mesh,
        config,
        output_path,
        beam_model,
        material_density=config.material_properties.density,
        include_conm2=False,
        density_comment_label="SOL103 modal shell-mass model",
        modal_mass_distribution=modal_mass_distribution,
    )


def write_structural_model_trim(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    """Write the SOL144 structure with the same calibrated mass model as SOL103."""
    modal_mass_distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    return _write_structural_model_variant(
        mesh,
        config,
        output_path,
        beam_model,
        material_density=config.material_properties.density,
        include_conm2=False,
        density_comment_label="SOL144 trim shell-mass model",
        modal_mass_distribution=modal_mass_distribution,
    )


def write_structural_model_gui(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    """Write result-display geometry without CONM2 follower objects."""

    material_density = 0.0 if config.mass_model.lower() == "beam_conm2" else config.material_properties.density
    return _write_structural_model_variant(
        mesh,
        config,
        output_path,
        beam_model,
        material_density=material_density,
        include_conm2=False,
        density_comment_label="pyNastranGUI result-display model without CONM2",
    )


def write_structure_constraints_spc(
    config: ProjectConfig,
    output_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    model = new_bulk_model()
    prefix_lines = ["$ Structural SPC-only constraints for SOL101/SOL103\n"]
    card_names: tuple[str, ...] = ()

    support_mode = config.support_mode.lower()
    if support_mode == "cg_spc_suport":
        _, reference_shell_nids, body_shell_nids, _, support_comment_lines, _ = _cg_support_data(config, beam_model)
        model.add_spc1(config.spc_id, config.reference_spc_components, reference_shell_nids)
        model.add_spc1(config.spc_id, config.body_spc1_components, body_shell_nids)
        prefix_lines.extend(support_comment_lines)
        card_names = ("SPC1",)
    elif support_mode == "none":
        prefix_lines.append("$ No structural SPC constraints requested by support_mode='none'.\n")
    elif support_mode == "free_trim":
        prefix_lines.append("$ No SPC constraints written for support_mode='free_trim'.\n")
    else:
        raise ValueError(f"Unsupported support_mode: {config.support_mode}")

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments(*card_names),
    )


def write_structure_constraints_modal(
    config: ProjectConfig,
    output_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    del mesh
    model = new_bulk_model()
    prefix_lines = ["$ Structural modal constraints for SOL103\n"]
    card_names: tuple[str, ...] = ()

    support_mode = config.support_mode.lower()
    if support_mode == "cg_spc_suport":
        if beam_model is None or beam_model.reference_grid_id is None:
            raise ValueError("SOL103 modal constraints require an equivalent beam model with a reference GRID.")
        reference_shell_nids = sorted(set(beam_model.modal_reference_section_shell_nids))
        body_shell_nids = sorted(set(beam_model.modal_body_section_shell_nids))
        if not reference_shell_nids:
            raise ValueError("SOL103 modal constraints require modal reference-section shell GRID points.")
        model.add_spc1(config.spc_id, config.reference_spc_components, reference_shell_nids)
        if body_shell_nids:
            model.add_spc1(config.spc_id, config.body_spc1_components, body_shell_nids)
        prefix_lines.extend(
            [
                "$ Shell-side modal constraints generated for SOL103 classic RBE3 coupling\n",
                f"$ reference_grid_id = {beam_model.reference_grid_id}\n",
                f"$ modal_reference_shell_grid_count = {len(reference_shell_nids)}, components {config.reference_spc_components}\n",
                f"$ modal_fuselage_shell_grid_count = {len(body_shell_nids)}, components {config.body_spc1_components}\n",
            ]
        )
        card_names = ("SPC1",)
    elif support_mode == "none":
        prefix_lines.append("$ No structural modal constraints requested by support_mode='none'.\n")
    elif support_mode == "free_trim":
        prefix_lines.append("$ No SOL103 modal SPC constraints written for support_mode='free_trim'.\n")
    else:
        raise ValueError(f"Unsupported support_mode: {config.support_mode}")

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments(*card_names),
    )


def write_structure_constraints_trim(
    config: ProjectConfig,
    output_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    if config.aerodynamic_source == 'caero_dlm' and config.trim_control_surface == 'single_component':
        from Nastran.trim_support import write_trim_constraints
        return write_trim_constraints(mesh, beam_model, config, output_path)
    model = new_bulk_model()
    prefix_lines = ["$ Structural trim constraints for SOL144\n"]
    card_names: tuple[str, ...] = ()

    support_mode = config.sol144_support_mode.lower()
    if support_mode == "cg_spc_suport":
        (
            reference_grid_id,
            reference_shell_nids,
            body_shell_nids,
            _suport_grid_id,
            _,
            support_comment_lines,
        ) = _cg_support_data(config, beam_model)
        model.add_param("GRDPNT", [reference_grid_id])
        model.add_spc1(config.spc_id, config.reference_spc_components, reference_shell_nids)
        vertical_stabilization_nid = reference_shell_nids[0]
        model.add_spc1(
            config.spc_id,
            config.sol144_stabilization_spc_components,
            [vertical_stabilization_nid],
        )
        model.add_spc1(config.spc_id, config.body_spc1_components, body_shell_nids)
        prefix_lines.extend(
            [
                *support_comment_lines,
                f"$ PARAM GRDPNT uses reference_grid_id={reference_grid_id}\n",
                f"$ SPC1 {config.spc_id}: single-point components "
                f"{config.sol144_stabilization_spc_components} stabilization at shell GRID "
                f"{vertical_stabilization_nid}\n",
                "$ cg_spc_suport uses SPC trim stabilization only to avoid UM/UR DOF overlap.\n",
            ]
        )
        card_names = ("PARAM", "SPC1")
    elif support_mode == "free_trim":
        if config.aerodynamic_source == "caero_dlm":
            mass_distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
            total_mass = mass_distribution.total_mass_kg
            if total_mass <= 0.0:
                raise ValueError("CAERO free trim requires a positive structural mass model.")
            mass_cg = tuple(
                sum(item.mass_kg * item.centroid_xyz[axis] for item in mass_distribution.contributions)
                / total_mass
                for axis in range(3)
            )
            config.reference_point = mass_cg
            if beam_model is None:
                raise ValueError("CAERO free trim requires the internal fuselage beam structure.")
            node_by_id = {node.nid: node for node in beam_model.beam_nodes}
            frame_rings = beam_model.fuselage_frame_nodes_by_component.get("fuselage", [])
            if len(frame_rings) < 3 or not all(frame_rings):
                raise ValueError("CAERO free trim requires at least three fuselage frame rings.")
            ring_centers = [
                tuple(
                    sum(node_by_id[nid].xyz[axis] for nid in ring) / len(ring)
                    for axis in range(3)
                )
                for ring in frame_rings
            ]
            x_min = min(center[0] for center in ring_centers)
            x_max = max(center[0] for center in ring_centers)
            target_a = x_min + 0.30 * (x_max - x_min)
            target_b = x_min + 0.70 * (x_max - x_min)
            index_a = min(range(len(frame_rings)), key=lambda index: abs(ring_centers[index][0] - target_a))
            index_b = min(range(len(frame_rings)), key=lambda index: abs(ring_centers[index][0] - target_b))
            support_a = min(
                frame_rings[index_a],
                key=lambda nid: abs(node_by_id[nid].xyz[1]) + abs(node_by_id[nid].xyz[2] - ring_centers[index_a][2]),
            )
            support_b = min(
                frame_rings[index_b],
                key=lambda nid: abs(node_by_id[nid].xyz[1]) + abs(node_by_id[nid].xyz[2] - ring_centers[index_b][2]),
            )
            middle_index = min(range(len(frame_rings)), key=lambda index: abs(ring_centers[index][0] - mass_cg[0]))
            setattr(config, "_caero_trim_excluded_rbe3_refgrids", {support_a, support_b})
            reference_grid_id = min(
                frame_rings[middle_index],
                key=lambda nid: _distance_squared(node_by_id[nid].xyz, mass_cg),
            )
            model.add_suport([support_a, support_b], ["3", "3"])
            model.add_spc1(config.spc_id, "1246", [support_a])
            model.add_spc1(config.spc_id, "2", [support_b])
            model.add_param("GRDPNT", [reference_grid_id])
            prefix_lines.extend(
                [
                    f"$ Mass-model CG = ({mass_cg[0]:.9g}, {mass_cg[1]:.9g}, {mass_cg[2]:.9g}) m\n",
                    f"$ SUPORT vertical GRID points {support_a}, {support_b} span heave and pitch\n",
                    "$ SPC components 1/2/4/6 remove the remaining rigid-body motions\n",
                ]
            )
            card_names = ("PARAM", "SPC1", "SUPORT")
            return write_bulk_include(
                model,
                output_path,
                prefix_lines=prefix_lines,
                size=resolve_bulk_field_size(config),
                card_comments=select_card_comments(*card_names),
            )
        (beam_a, node_a), (beam_b, node_b), (beam_c, node_c) = select_free_trim_support_shell_nodes(
            mesh,
            beam_model,
            config,
        )
        model.add_suport1(
            config.suport1_id,
            [node_a.structural_nid, node_b.structural_nid, node_c.structural_nid],
            ["123", "23", "3"],
        )
        prefix_lines.extend(
            [
                "$ Free-trim support generated from beam-selected structural shell GRID points\n",
                f"$ reference_point = {config.reference_point}\n",
                f"$ beam reference_grid_id = {beam_a.nid}, component = {beam_a.component_name}\n",
                "$ Beam-driven shell support mapping: "
                f"A={beam_a.nid}->{node_a.structural_nid}(123:{beam_a.component_name}), "
                f"B={beam_b.nid}->{node_b.structural_nid}(23:{beam_b.component_name}), "
                f"C={beam_c.nid}->{node_c.structural_nid}(3:{beam_c.component_name})\n",
            ]
        )
        card_names = ("SUPORT1",)
    elif support_mode == "none":
        prefix_lines.append("$ No structural trim constraints requested by support_mode='none'.\n")
    else:
        raise ValueError(f"Unsupported support_mode: {config.support_mode}")

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments(*card_names),
    )
