from __future__ import annotations

from math import sqrt
from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import select_card_comments
from mesh.mesh_data import EquivalentBeamModel, PreparedNode, PreparedSurfaceMesh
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


def write_structural_model(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    model = new_bulk_model()
    material_density = 0.0 if config.mass_model.lower() == "beam_conm2" else config.material_properties.density
    model.add_mat1(
        config.material_id,
        config.material_properties.youngs_modulus,
        config.material_properties.shear_modulus,
        config.material_properties.poisson_ratio,
        rho=material_density,
    )

    for component in mesh.components:
        model.add_pshell(
            component.structural_pid,
            mid1=config.material_id,
            t=component.thickness,
        )

    for node in mesh.nodes:
        model.add_grid(
            node.structural_nid,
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
        for beam_node in beam_model.beam_nodes:
            model.add_grid(
                beam_node.nid,
                beam_node.xyz,
                cp=config.structural_cp,
                cd=config.structural_cd,
                ps=config.structural_ps,
                seid=config.structural_seid,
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
        for concentrated_mass in beam_model.concentrated_masses:
            model.add_conm2(
                concentrated_mass.eid,
                concentrated_mass.nid,
                concentrated_mass.mass,
                cid=0,
                I=list(concentrated_mass.inertia),
            )

    support_comment_lines: list[str] = []
    if config.support_mode.lower() == "free_trim":
        node_a, node_b, node_c = select_free_trim_support_nodes(mesh, config.reference_point)
        model.add_suport1(
            config.suport1_id,
            [node_a.structural_nid, node_b.structural_nid, node_c.structural_nid],
            ["123", "23", "3"],
        )
        model.add_eigrl(
            config.eigrl_id,
            v1=config.eigrl_v1,
            nd=config.eigrl_nd,
        )
        support_comment_lines = [
            "$ Free-trim support generated from the configured reference point\n",
            f"$ reference_point = {config.reference_point}\n",
            "$ SUPORT1 support nodes: "
            f"A={node_a.structural_nid}(123), "
            f"B={node_b.structural_nid}(23), "
            f"C={node_c.structural_nid}(3)\n",
        ]

    prefix_lines = [
        "$ Structural boundary mesh generated from Tecplot surface data\n",
        f"$ Unit system: {config.unit_system}\n",
        f"$ Surface material density written as {material_density:g} kg/m^3 for mass_model={config.mass_model}\n",
        *support_comment_lines,
    ]
    beam_card_name = "CBEAM" if config.beam_element_type.upper() == "CBEAM" else "CBAR"
    beam_property_card_name = "PBEAM" if config.beam_element_type.upper() == "CBEAM" else "PBAR"
    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments(
            "MAT1",
            "PSHELL",
            "GRID",
            "CTRIA3",
            "CQUAD4",
            beam_property_card_name,
            beam_card_name,
            "CONM2",
            "SUPORT1",
            "EIGRL",
        ),
    )
