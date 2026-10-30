from __future__ import annotations

from Nastran.output_layout import open_result, read_result_text

import csv
import shutil
import unittest
from contextlib import contextmanager
from math import ceil, cos, pi, sin
from pathlib import Path
from uuid import uuid4

from config import ConcentratedMassItem, MassCase, MaterialProperties, ProjectConfig
from main import run_case_from_config
from mesh.mesh_data import (
    BeamNode,
    EquivalentBeamModel,
    ExternalAeroPressureModel,
    ExternalAeroPressureState,
    ForceMomentResult,
    NodalPressureRecord,
    PressureMappingResult,
    Rbe3Connection,
    TecplotDataset,
    TecplotZoneData,
    ValidationReport,
)
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.aero_rigid_mesh import estimate_aeros_reference_values, write_aero_rigid_mesh
from Nastran.aero_trim import write_aero_trim
from Nastran.case_control import write_main_gui, write_main_sol101, write_main_sol103, write_main_sol144
from Nastran.dmij_writer import write_pressure_dmij
from Nastran.equivalent_beam import build_equivalent_beam_model, format_mass_summary_lines
from Nastran.internal_structure import (
    augment_with_internal_structure,
    write_internal_structure_summary_csv,
    write_tail_root_carrythrough_summary_csv,
    write_tail_root_load_path_csv,
)
from Nastran.mass_model import resolve_modal_mass_distribution
from Nastran.modal_diagnostics import (
    modal_assurance_criterion,
    write_modal_mass_properties_csv,
    write_modal_mode_classification_csv,
)
from Nastran.pressure_mapping import map_element_pressure_to_nodal
from Nastran.pynastran_adapter import is_pynastran_available, read_bdf_no_xref
from Nastran.reference_check import write_bdf_reference_check_csv
from Nastran.spline_writer import (
    component_vsurface_aelist_id,
    write_spline_coupling,
    write_surface_beam_modal_coupling,
    write_surface_beam_rbe3,
    write_surface_beam_trim_coupling,
)
from Nastran.structural_model import (
    select_free_trim_support_beam_nodes,
    select_free_trim_support_nodes,
    write_structural_model,
    write_structural_model_gui,
    write_structural_model_modal,
    write_structure_constraints_modal,
    write_structure_constraints_spc,
    write_structure_constraints_trim,
)
from Nastran.validation import build_validation_report


PYNASTRAN_AVAILABLE = is_pynastran_available()
TEST_TMP_ROOT = Path("output/_tmp_tests")


@contextmanager
def _workspace_temp_dir(prefix: str):
    TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    temp_dir = TEST_TMP_ROOT / f"{prefix}{uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield str(temp_dir)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _config(output_dir: str) -> ProjectConfig:
    return ProjectConfig(
        input_dat="dummy.dat",
        output_dir=output_dir,
        unit_system="SI",
        reference_point=(0.0, 0.0, 0.0),
        p_inf=0.0,
        rho_inf=1.0,
        v_inf=1.0,
        q_inf=100.0,
        use_cp=False,
        structural_grid_id_offset=1,
        aero_grid_id_offset=1000,
        structural_element_id_offset=1,
        aero_element_id_offset=2000,
        component_pid_map={},
        component_cmpid_map={},
        component_thickness_map={},
        material_properties=MaterialProperties(),
        case_name="writer_test",
        bdf_field_format="small",
        coordinate_scale=1.0,
        component_name_map={"zone": "body"},
    )


def _assert_aligned_comment(test_case: unittest.TestCase, text: str, card_name: str, labels: list[str], width: int = 8) -> None:
    lines = text.splitlines()
    card_index = next(i for i, line in enumerate(lines) if line.lstrip().startswith(card_name))
    candidates = [
        line
        for line in lines[max(0, card_index - 6):card_index]
        if line.startswith("$") and labels[0] in line
    ]
    test_case.assertTrue(candidates, f"Missing aligned comment for {card_name}.")
    comment_line = next(
        (
            line
            for line in candidates
            if all(
                line[8 + index * width:8 + (index + 1) * width].strip() == label
                for index, label in enumerate(labels)
            )
        ),
        candidates[-1],
    )
    for index, label in enumerate(labels):
        start = 8 + index * width
        end = start + width
        padded_line = comment_line.ljust(end)
        clipped_label = label[:width]
        expected_segment = (" " * width) if not clipped_label.strip() else clipped_label.rjust(width)
        test_case.assertEqual(expected_segment, padded_line[start:end])


def _uxvec_block_text(lines: list[str], start_index: int) -> str:
    block_lines = [lines[start_index]]
    continuation_index = start_index + 1
    while continuation_index < len(lines):
        continuation_line = lines[continuation_index]
        if continuation_line.startswith("$"):
            break
        first_field = continuation_line[:8]
        if first_field.strip() and not continuation_line.startswith("*"):
            break
        block_lines.append(lines[continuation_index])
        continuation_index += 1
    return " ".join(block_lines)


def _dataset() -> TecplotDataset:
    return TecplotDataset(
        zones=[
            TecplotZoneData(
                zone_index=1,
                zone_name="zone",
                zone_type="FETriangle",
                element_type="CTRIA3",
                nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                pressures=[10.0],
                elements=[(1, 2, 3)],
                node_count=3,
                element_count=1,
                pressure_location="cell-centered",
            )
        ],
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file="dummy.dat",
    )


def _quad_zone(zone_index: int, zone_name: str, nodes: list[tuple[float, float, float]]) -> TecplotZoneData:
    return TecplotZoneData(
        zone_index=zone_index,
        zone_name=zone_name,
        zone_type="FETriangle",
        element_type="CTRIA3",
        nodes=nodes,
        pressures=[1.0, 1.0],
        elements=[(1, 2, 3), (2, 4, 3)],
        node_count=4,
        element_count=2,
        pressure_location="cell-centered",
    )


def _branched_beam_dataset() -> TecplotDataset:
    return TecplotDataset(
        zones=[
            _quad_zone(
                1,
                "body",
                [
                    (0.0, -0.5, 0.0),
                    (10.0, -0.5, 0.0),
                    (0.0, 0.5, 0.2),
                    (10.0, 0.5, 0.2),
                ],
            ),
            _quad_zone(
                2,
                "jiyi_left",
                [
                    (4.0, 1.0, 0.0),
                    (6.0, 1.0, 0.0),
                    (4.0, 4.0, 0.1),
                    (6.0, 4.0, 0.1),
                ],
            ),
            _quad_zone(
                3,
                "jiyi_ight",
                [
                    (4.2, -1.2, 0.2),
                    (6.2, -1.2, 0.2),
                    (4.2, -4.2, 0.3),
                    (6.2, -4.2, 0.3),
                ],
            ),
            _quad_zone(
                4,
                "shuiwei_left",
                [
                    (7.0, 0.8, 0.0),
                    (8.0, 0.8, 0.0),
                    (7.0, 2.0, 0.1),
                    (8.0, 2.0, 0.1),
                ],
            ),
            _quad_zone(
                5,
                "shuiwei_right",
                [
                    (7.2, -0.9, 0.2),
                    (8.2, -0.9, 0.2),
                    (7.2, -2.1, 0.3),
                    (8.2, -2.1, 0.3),
                ],
            ),
            _quad_zone(
                6,
                "chuiwei",
                [
                    (8.0, -0.1, 0.2),
                    (9.0, 0.1, 0.2),
                    (8.0, -0.1, 1.5),
                    (9.0, 0.1, 1.5),
                ],
            ),
        ],
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file="branched_dummy.dat",
    )


def _wing_surface_zone(
    zone_index: int,
    zone_name: str,
    span_root: float,
    span_tip: float,
    root_le: float,
    root_te: float,
    tip_le: float,
    tip_te: float,
) -> TecplotZoneData:
    chord_count = 9
    span_count = 5
    nodes: list[tuple[float, float, float]] = []
    for surface_z in (-0.12, 0.12):
        for span_index in range(span_count):
            span_fraction = span_index / (span_count - 1)
            lateral = span_root + span_fraction * (span_tip - span_root)
            leading = root_le + span_fraction * (tip_le - root_le)
            trailing = root_te + span_fraction * (tip_te - root_te)
            for chord_index in range(chord_count):
                chord_fraction = chord_index / (chord_count - 1)
                nodes.append((leading + chord_fraction * (trailing - leading), lateral, surface_z))
    elements: list[tuple[int, int, int]] = []
    surface_size = chord_count * span_count
    for surface_index in range(2):
        offset = surface_index * surface_size
        for span_index in range(span_count - 1):
            for chord_index in range(chord_count - 1):
                a = offset + span_index * chord_count + chord_index + 1
                b = a + 1
                c = a + chord_count
                d = c + 1
                elements.extend([(a, b, d), (a, d, c)])
    return TecplotZoneData(
        zone_index=zone_index,
        zone_name=zone_name,
        zone_type="FETriangle",
        element_type="CTRIA3",
        nodes=nodes,
        pressures=[1.0] * len(elements),
        elements=elements,
        node_count=len(nodes),
        element_count=len(elements),
        pressure_location="cell-centered",
    )


def _structural_branched_dataset() -> TecplotDataset:
    base = _branched_beam_dataset()
    return TecplotDataset(
        zones=[
            TecplotZoneData(
                zone_index=zone.zone_index,
                zone_name=zone.zone_name,
                zone_type=zone.zone_type,
                element_type=zone.element_type,
                nodes=list(zone.nodes),
                pressures=[],
                elements=list(zone.elements),
                node_count=zone.node_count,
                element_count=zone.element_count,
                pressure_location="none",
            )
            for zone in base.zones
        ],
        variable_names=["X", "Y", "Z"],
        source_file="structural_dummy.dat",
    )


def _refine_zone(zone: TecplotZoneData, pressure_value: float) -> TecplotZoneData:
    node_a, node_b, node_c, node_d = zone.nodes

    def midpoint(first: tuple[float, float, float], second: tuple[float, float, float]) -> tuple[float, float, float]:
        return tuple(0.5 * (first[index] + second[index]) for index in range(3))

    center = tuple(sum(node[index] for node in zone.nodes) / 4.0 for index in range(3))
    refined_nodes = [
        node_a,
        node_b,
        node_c,
        node_d,
        midpoint(node_a, node_b),
        midpoint(node_b, node_d),
        midpoint(node_d, node_c),
        midpoint(node_c, node_a),
        center,
    ]
    refined_elements = [
        (1, 5, 9),
        (5, 2, 9),
        (2, 6, 9),
        (6, 4, 9),
        (4, 7, 9),
        (7, 3, 9),
        (3, 8, 9),
        (8, 1, 9),
    ]
    return TecplotZoneData(
        zone_index=zone.zone_index,
        zone_name=zone.zone_name,
        zone_type=zone.zone_type,
        element_type=zone.element_type,
        nodes=refined_nodes,
        pressures=[pressure_value for _ in refined_elements],
        elements=refined_elements,
        node_count=len(refined_nodes),
        element_count=len(refined_elements),
        pressure_location="cell-centered",
    )


def _aero_branched_dataset(angle_deg: float) -> TecplotDataset:
    angle_rad = angle_deg * pi / 180.0
    base = _branched_beam_dataset()
    refined_zones = []
    for zone_index, zone in enumerate(base.zones, start=1):
        baseline_pressure = 10.0 + zone_index
        derivative = 2.5 * zone_index
        refined_zones.append(_refine_zone(zone, baseline_pressure + derivative * angle_rad))
    return TecplotDataset(
        zones=refined_zones,
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file=f"aero_{angle_deg:g}.dat",
    )


def _write_tecplot_dataset(path: Path, dataset: TecplotDataset) -> None:
    has_pressure = "Pressure" in dataset.variable_names
    lines = [
        'TITLE = "writer-test"\n',
        "VARIABLES = " + " ".join(f'"{name}"' for name in dataset.variable_names) + "\n",
    ]
    for zone in dataset.zones:
        header = (
            f'ZONE T="{zone.zone_name}", N={zone.node_count}, E={zone.element_count}, '
            f"ZONETYPE={zone.zone_type}, DATAPACKING=BLOCK"
        )
        if has_pressure:
            header += ", VARLOCATION=([4]=CELLCENTERED)"
        lines.append(header + "\n")
        for axis_index in range(3):
            lines.append(" ".join(f"{node[axis_index]:.9E}" for node in zone.nodes) + "\n")
        if has_pressure:
            lines.append(" ".join(f"{value:.9E}" for value in zone.pressures) + "\n")
        for connectivity in zone.elements:
            lines.append(" ".join(str(node_id) for node_id in connectivity) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def _shared_fuselage_wing_dataset() -> TecplotDataset:
    return TecplotDataset(
        zones=[
            TecplotZoneData(
                zone_index=1,
                zone_name="body",
                zone_type="FETriangle",
                element_type="CTRIA3",
                nodes=[
                    (0.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0),
                    (2.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (1.0, 1.0, 0.0),
                    (2.0, 1.0, 0.0),
                ],
                pressures=[1.0, 1.0, 1.0, 1.0],
                elements=[
                    (1, 2, 5),
                    (1, 5, 4),
                    (2, 3, 6),
                    (2, 6, 5),
                ],
                node_count=6,
                element_count=4,
                pressure_location="cell-centered",
            ),
            TecplotZoneData(
                zone_index=2,
                zone_name="jiyi_left",
                zone_type="FETriangle",
                element_type="CTRIA3",
                nodes=[
                    (0.0, 1.0, 0.0),
                    (1.0, 1.0, 0.0),
                    (2.0, 1.0, 0.0),
                    (0.0, 2.0, 0.0),
                    (1.0, 2.0, 0.0),
                    (2.0, 2.0, 0.0),
                    (0.0, 3.0, 0.0),
                    (1.0, 3.0, 0.0),
                    (2.0, 3.0, 0.0),
                ],
                pressures=[1.0] * 8,
                elements=[
                    (1, 2, 5),
                    (1, 5, 4),
                    (2, 3, 6),
                    (2, 6, 5),
                    (4, 5, 8),
                    (4, 8, 7),
                    (5, 6, 9),
                    (5, 9, 8),
                ],
                node_count=9,
                element_count=8,
                pressure_location="cell-centered",
            ),
        ],
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file="shared_fuselage_wing.dat",
    )


def _fuselage_surface_dataset() -> TecplotDataset:
    """Build a small closed cylindrical skin for frame-layout tests."""
    longitudinal_stations = 16
    circumferential_stations = 12
    nodes: list[tuple[float, float, float]] = []
    for station in range(longitudinal_stations):
        x = float(station)
        for sector in range(circumferential_stations):
            angle = 2.0 * pi * sector / circumferential_stations
            nodes.append((x, 2.0 * cos(angle), 1.5 * sin(angle)))
    elements: list[tuple[int, int, int]] = []
    for station in range(longitudinal_stations - 1):
        for sector in range(circumferential_stations):
            next_sector = (sector + 1) % circumferential_stations
            a = station * circumferential_stations + sector + 1
            b = station * circumferential_stations + next_sector + 1
            c = (station + 1) * circumferential_stations + next_sector + 1
            d = (station + 1) * circumferential_stations + sector + 1
            elements.extend([(a, b, c), (a, c, d)])
    return TecplotDataset(
        zones=[
            TecplotZoneData(
                zone_index=1,
                zone_name="body",
                zone_type="FETriangle",
                element_type="CTRIA3",
                nodes=nodes,
                pressures=[1.0] * len(elements),
                elements=elements,
                node_count=len(nodes),
                element_count=len(elements),
                pressure_location="cell-centered",
            )
        ],
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file="fuselage_surface.dat",
    )


def _custom_pressure_mapping(values: list[float]) -> PressureMappingResult:
    nodal_pressures = [
        NodalPressureRecord(
            node_ref=index + 1,
            structural_nid=index + 1,
            aerodynamic_nid=1000 + index,
            zone_name="zone",
            pressure=value,
            tributary_area=1.0,
            area_vector=(0.0, 0.0, 1.0),
        )
        for index, value in enumerate(values)
    ]
    zero_result = ForceMomentResult(
        reference_point=(0.0, 0.0, 0.0),
        force=(0.0, 0.0, 0.0),
        moment=(0.0, 0.0, 0.0),
    )
    return PressureMappingResult(
        nodal_pressures=nodal_pressures,
        direct_result=zero_result,
        mapped_result=zero_result,
        pressure_source="pressure",
    )


def _custom_validation() -> ValidationReport:
    zero_result = ForceMomentResult(
        reference_point=(0.0, 0.0, 0.0),
        force=(0.0, 0.0, 0.0),
        moment=(0.0, 0.0, 0.0),
    )
    return ValidationReport(
        mesh_rows=[],
        summary={"force_delta": (0.0, 0.0, 0.0), "moment_delta": (0.0, 0.0, 0.0)},
        direct_result=zero_result,
        mapped_result=zero_result,
    )


@unittest.skipUnless(PYNASTRAN_AVAILABLE, "pyNastran is not installed in the active interpreter.")
class BdfWriterTest(unittest.TestCase):
    def test_modal_assurance_criterion_identifies_equal_and_orthogonal_modes(self) -> None:
        import numpy as np

        mode_a = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        mode_b = 3.0 * mode_a
        mode_c = np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        self.assertAlmostEqual(1.0, modal_assurance_criterion(mode_a, mode_b))
        self.assertAlmostEqual(0.0, modal_assurance_criterion(mode_a, mode_c))

    def test_modal_mass_case_closes_target_with_pshell_nsm(self) -> None:
        with _workspace_temp_dir("bdf_modal_mass_case_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.internal_structure_enabled = False
            config.active_mass_case = "reference"
            config.mass_cases = {
                "reference": MassCase(
                    target_total_mass_kg=100.0,
                    component_nsm_fraction={"body": 1.0},
                )
            }
            config.validate()
            mesh = prepare_surface_mesh(_dataset(), config)
            distribution = resolve_modal_mass_distribution(mesh, None, config)
            self.assertAlmostEqual(100.0, distribution.total_mass_kg)
            self.assertGreater(distribution.component_nsm_kg_m2["body"], 0.0)

            structure_path = write_structural_model_modal(
                mesh,
                config,
                Path(temp_dir) / "structure_model_modal.bdf",
                None,
            )
            model = read_bdf_no_xref(structure_path, punch=True)
            pshell = next(prop for prop in model.properties.values() if prop.type == "PSHELL")
            self.assertAlmostEqual(distribution.component_nsm_kg_m2["body"], pshell.nsm)
            self.assertAlmostEqual(config.default_thickness, pshell.t)

            summary_path = write_modal_mass_properties_csv(
                mesh,
                None,
                config,
                Path(temp_dir) / "modal_mass_properties.csv",
            )
            summary_text = read_result_text(summary_path, encoding="utf-8")
            self.assertIn("nsm_mass_kg", summary_text)
            self.assertIn("conm2_mass_kg", summary_text)
            self.assertIn(",100.0,", summary_text)

    def test_modal_concentrated_mass_uses_connected_shell_grid_and_offset(self) -> None:
        with _workspace_temp_dir("bdf_modal_conm2_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.internal_structure_enabled = False
            config.active_mass_case = "reference"
            config.mass_cases = {
                "reference": MassCase(
                    target_total_mass_kg=100.0,
                    component_nsm_fraction={"body": 1.0},
                    concentrated_mass_items=[
                        ConcentratedMassItem(
                            name="engine",
                            mass_kg=10.0,
                            xyz=(0.9, 0.0, 0.0),
                            offset_xyz=(0.0, 0.0, 0.1),
                            inertia_kg_m2=(1.0, 0.0, 2.0, 0.0, 0.0, 3.0),
                        )
                    ],
                )
            }
            config.validate()
            mesh = prepare_surface_mesh(_dataset(), config)
            distribution = resolve_modal_mass_distribution(mesh, None, config)
            self.assertAlmostEqual(100.0, distribution.total_mass_kg)
            self.assertEqual(1, len(distribution.concentrated_masses))
            self.assertIn(
                distribution.concentrated_masses[0].attachment_nid,
                {node.structural_nid for node in mesh.nodes},
            )

            structure_path = write_structural_model_modal(
                mesh,
                config,
                Path(temp_dir) / "structure_model_modal.bdf",
                None,
            )
            model = read_bdf_no_xref(structure_path, punch=True)
            self.assertEqual(1, len(model.masses))
            conm2 = next(iter(model.masses.values()))
            self.assertEqual(distribution.concentrated_masses[0].attachment_nid, conm2.nid)
            self.assertAlmostEqual(10.0, conm2.mass)

    def test_mass_case_validation_rejects_non_unit_nsm_fraction_sum(self) -> None:
        config = _config("output/test_case")
        config.active_mass_case = "bad"
        config.mass_cases = {
            "bad": MassCase(target_total_mass_kg=100.0, component_nsm_fraction={"body": 0.9})
        }
        with self.assertRaisesRegex(ValueError, "must sum to 1.0"):
            config.validate()

    def test_internal_structure_adds_wing_and_fuselage_skeleton(self) -> None:
        with _workspace_temp_dir("bdf_internal_structure_") as temp_dir:
            config = _config(temp_dir)
            config.internal_structure_enabled = True
            config.beam_component_role_map = {"body": "fuselage", "jiyi_left": "wing"}
            config.wing_rib_span_fractions = [0.0, 0.5, 1.0]
            config.wing_rib_chord_fractions = [0.05, 0.2, 0.65, 0.95]
            config.wing_spar_chord_fractions = [0.2, 0.65]
            config.fuselage_frame_x_fractions = [0.1, 0.5, 0.9]
            config.fuselage_longeron_angles_deg = [0.0, 90.0, 180.0, 270.0]
            config.validate()
            mesh = prepare_surface_mesh(_shared_fuselage_wing_dataset(), config)
            beam_model = build_equivalent_beam_model(mesh, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None

            original_spline_connections = sum(connection.use_for_spline for connection in beam_model.rbe3_connections)
            augmented = augment_with_internal_structure(mesh, beam_model, config)
            self.assertIs(beam_model, augmented)
            self.assertEqual(24, beam_model.internal_structure_summary["nodes"])
            self.assertEqual(33, beam_model.internal_structure_summary["elements"])
            self.assertEqual(24, beam_model.internal_structure_summary["connections"])
            self.assertEqual(
                original_spline_connections,
                sum(connection.use_for_spline for connection in beam_model.rbe3_connections),
            )
            self.assertTrue(
                all(
                    not connection.use_for_spline
                    for connection in beam_model.rbe3_connections
                    if connection.eid >= config.internal_structure_rbe3_id_offset
                )
            )

            structure_path = write_structural_model(mesh, config, Path(temp_dir) / "structure_model.bdf", beam_model)
            coupling_path = write_surface_beam_trim_coupling(
                config,
                Path(temp_dir) / "surface_beam_trim_coupling.bdf",
                beam_model,
            )
            summary_path = write_internal_structure_summary_csv(
                beam_model,
                Path(temp_dir) / "internal_structure_summary.csv",
            )
            self.assertIn(str(config.internal_structure_grid_id_offset), read_result_text(structure_path, encoding="utf-8"))
            self.assertIn(str(config.internal_structure_rbe3_id_offset), read_result_text(coupling_path, encoding="utf-8"))
            self.assertIn("elements,33", read_result_text(summary_path, encoding="utf-8"))

    def test_refined_fuselage_has_sixteen_frames_twelve_longerons_and_five_bulkheads(self) -> None:
        with _workspace_temp_dir("bdf_refined_fuselage_structure_") as temp_dir:
            config = _config(temp_dir)
            config.component_name_map = {"body": "fuselage"}
            config.beam_component_role_map = {"fuselage": "fuselage"}
            config.internal_structure_enabled = True
            config.wing_box_enabled = False
            config.fuselage_structure_refinement_enabled = True
            config.fuselage_frame_x_fractions = [
                0.05, 0.11, 0.17, 0.23, 0.29, 0.35, 0.41, 0.47,
                0.53, 0.59, 0.65, 0.71, 0.77, 0.83, 0.89, 0.95,
            ]
            config.fuselage_longeron_angles_deg = [
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0,
                180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
            ]
            config.fuselage_bulkhead_x_fractions = [0.17, 0.29, 0.47, 0.71, 0.89]
            config.validate()

            mesh = prepare_surface_mesh(_fuselage_surface_dataset(), config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None

            frame_rows = beam_model.fuselage_frame_nodes_by_component["fuselage"]
            self.assertEqual(16, len(frame_rows))
            self.assertTrue(all(len(row) == 12 for row in frame_rows))
            self.assertEqual(192, len({node_id for row in frame_rows for node_id in row}))
            self.assertEqual(192, sum(
                element.component_name == "internal_fuselage_frame"
                for element in beam_model.beam_elements
            ))
            self.assertEqual(180, sum(
                element.component_name == "internal_fuselage_longeron"
                for element in beam_model.beam_elements
            ))
            self.assertEqual(60, sum(
                element.component_name == "internal_fuselage_bulkhead"
                for element in beam_model.internal_shell_elements
            ))
            self.assertEqual(5, beam_model.internal_structure_summary["fuselage_bulkhead_count"])
            self.assertTrue(all(
                sum((right - left) ** 2 for left, right in zip(
                    next(node for node in beam_model.beam_nodes if node.nid == element.ga).xyz,
                    next(node for node in beam_model.beam_nodes if node.nid == element.gb).xyz,
                )) > config.beam_attach_tolerance ** 2
                for element in beam_model.beam_elements
            ))
            self.assertEqual(192, len(beam_model.modal_rbe3_connections))

            config.active_mass_case = "reference"
            config.mass_cases = {
                "reference": MassCase(
                    target_total_mass_kg=100000.0,
                    component_nsm_fraction={"fuselage": 1.0},
                )
            }
            config.validate()
            distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
            expected_frame_mass = (
                100000.0 - distribution.structural_mass_kg
            ) * config.fuselage_frame_mass_fraction
            self.assertAlmostEqual(100000.0, distribution.total_mass_kg)
            self.assertGreater(len(distribution.concentrated_masses), 0)
            self.assertLessEqual(len(distribution.concentrated_masses), 192)
            self.assertAlmostEqual(
                expected_frame_mass,
                sum(item.mass_kg for item in distribution.concentrated_masses),
            )

    def test_five_station_wing_chain_uses_shell_and_internal_skeleton_only(self) -> None:
        with _workspace_temp_dir("bdf_five_station_wing_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.beam_element_type = "CBEAM"
            config.modal_structural_strategy = "shell_internal_skeleton"
            config.sol103_extract_elastic_only = False
            config.internal_structure_enabled = True
            config.beam_component_role_map = {
                "fixed": "wing",
                "morph": "wing",
            }
            config.wing_skeleton_chains = [["fixed", "morph"]]
            config.wing_chain_station_fractions = {
                "fixed": [0.0, 0.5, 1.0],
                "morph": [0.5, 1.0],
            }
            config.wing_spar_chord_fractions = [0.2, 0.65]
            config.validate()
            dataset = TecplotDataset(
                zones=[
                    _quad_zone(
                        1,
                        "fixed",
                        [(0.0, -1.0, 0.0), (2.0, -1.0, 0.0), (0.5, -4.0, 0.0), (1.8, -4.0, 0.0)],
                    ),
                    _quad_zone(
                        2,
                        "morph",
                        [(0.5, -4.0, 0.0), (1.8, -4.0, 0.0), (1.0, -7.0, 0.0), (1.6, -7.0, 0.0)],
                    ),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="five_station_wing.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None

            chain_nodes = [
                node
                for node in beam_model.beam_nodes
                if node.component_name == "internal_wing_chain_fixed_morph"
            ]
            self.assertEqual(10, len(chain_nodes))
            self.assertEqual(5, len(beam_model.internal_structure_station_rows))
            self.assertEqual(
                ["fixed_root", "fixed_mid", "interface", "morph_mid", "morph_tip"],
                [row["station_name"] for row in beam_model.internal_structure_station_rows],
            )
            self.assertEqual(
                8,
                sum(element.component_name == "internal_wing_spar" for element in beam_model.beam_elements),
            )
            self.assertEqual(
                5,
                sum(element.component_name == "internal_wing_rib" for element in beam_model.beam_elements),
            )
            self.assertEqual(10, len(beam_model.modal_rbe3_connections))
            self.assertFalse(beam_model.concentrated_masses)
            self.assertTrue(all(node.nid >= config.internal_structure_grid_id_offset for node in beam_model.beam_nodes))

            structure_path = write_structural_model_modal(
                mesh,
                config,
                Path(temp_dir) / "structure_model_modal.bdf",
                beam_model,
            )
            coupling_path = write_surface_beam_modal_coupling(
                config,
                Path(temp_dir) / "surface_beam_modal_coupling.bdf",
                beam_model,
            )
            structure_text = read_result_text(structure_path, encoding="utf-8")
            coupling_text = read_result_text(coupling_path, encoding="utf-8")
            self.assertIn("CBEAM", structure_text)
            self.assertIn("PBEAM", structure_text)
            self.assertNotIn("CONM2", structure_text)
            self.assertEqual(10, sum(line.startswith("RBE3") for line in coupling_text.splitlines()))

            sol103_path = write_main_sol103(
                config,
                Path(temp_dir) / "main_sol103.bdf",
                structure_path.name,
                coupling_path.name,
                "structure_constraints_modal.bdf",
            )
            sol103_text = read_result_text(sol103_path, encoding="utf-8")
            self.assertIn("EIGRL,1,,,30,,,,MASS", sol103_text)
            self.assertNotIn("AERO", sol103_text)
            self.assertNotIn("SPLINE6", sol103_text)

    def test_wing_box_generates_shell_webs_caps_and_unique_rbe2_connections(self) -> None:
        with _workspace_temp_dir("bdf_wing_box_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.beam_element_type = "CBEAM"
            config.modal_structural_strategy = "shell_internal_skeleton"
            config.sol103_extract_elastic_only = False
            config.internal_structure_enabled = True
            config.beam_component_role_map = {"fixed": "wing", "morph": "wing"}
            config.wing_skeleton_chains = [["fixed", "morph"]]
            config.wing_box_enabled = True
            config.wing_box_components = [["fixed", "morph"]]
            config.wing_box_skin_patch_node_count = 3
            config.wing_box_spar_chord_fractions = [0.20, 0.65, 0.85]
            config.wing_box_rib_chord_divisions = 8
            config.wing_box_rib_height_divisions = 4
            config.wing_box_web_span_divisions = 3
            config.internal_panel_element_type = "CTRIA3"
            config.validate()
            dataset = TecplotDataset(
                zones=[
                    _wing_surface_zone(1, "fixed", -1.0, -4.0, 0.0, 2.0, 0.5, 1.8),
                    _wing_surface_zone(2, "morph", -4.0, -7.0, 0.5, 1.8, 1.0, 1.6),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="wing_box.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None

            chain_nodes = [
                node
                for node in beam_model.beam_nodes
                if node.component_name == "internal_wing_chain_fixed_morph"
            ]
            self.assertEqual(75, len(chain_nodes))
            self.assertEqual(72, sum(
                element.component_name == "internal_wing_spar_cap"
                for element in beam_model.beam_elements
            ))
            self.assertEqual(288, sum(
                element.component_name == "internal_wing_spar_web"
                for element in beam_model.internal_shell_elements
            ))
            self.assertEqual(320, sum(
                element.component_name == "internal_wing_rib_panel"
                for element in beam_model.internal_shell_elements
            ))
            self.assertEqual(80, sum(
                element.component_name == "internal_wing_rib_cap"
                for element in beam_model.beam_elements
            ))
            self.assertEqual(0, sum(
                element.component_name == "internal_wing_rib_stiffener"
                for element in beam_model.beam_elements
            ))
            self.assertEqual(
                0,
                beam_model.internal_structure_summary["elements_internal_wing_rib_stiffener"],
            )
            self.assertEqual(0, len(beam_model.modal_rbe2_connections))
            self.assertTrue(any(
                connection.component_name == "internal_wing_chain_fixed_morph"
                for connection in beam_model.modal_rbe3_connections
            ))
            dependent_nids = [
                nid
                for connection in beam_model.modal_rbe2_connections
                for nid in connection.dependent_nids
            ]
            self.assertEqual(len(dependent_nids), len(set(dependent_nids)))

            structure_path = write_structural_model_modal(
                mesh,
                config,
                Path(temp_dir) / "structure_model_modal.bdf",
                beam_model,
            )
            coupling_path = write_surface_beam_modal_coupling(
                config,
                Path(temp_dir) / "surface_beam_modal_coupling.bdf",
                beam_model,
            )
            structure_model = read_bdf_no_xref(structure_path, punch=True)
            internal_pshells = [
                prop
                for prop in structure_model.properties.values()
                if prop.pid >= config.internal_structure_property_id_offset and prop.type == "PSHELL"
            ]
            self.assertEqual(2, len(internal_pshells))
            self.assertTrue(all(abs(prop.t - 0.004) < 1.0e-12 for prop in internal_pshells))
            coupling_model = read_bdf_no_xref(coupling_path, punch=True)
            self.assertEqual(0, sum(card.type == "RBE2" for card in coupling_model.rigid_elements.values()))
            self.assertGreater(
                sum(card.type == "RBE3" for card in coupling_model.rigid_elements.values()),
                30,
            )

    def test_control_surface_box_generates_independent_webs_ribs_and_caps(self) -> None:
        with _workspace_temp_dir("bdf_control_box_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.modal_structural_strategy = "shell_internal_skeleton"
            config.internal_structure_enabled = True
            config.beam_component_role_map = {"fixed": "wing", "control": "control_surface"}
            config.beam_component_parent_map = {"control": "fixed"}
            config.wing_box_skin_patch_node_count = 1
            config.internal_box_layouts = {
                "control_surface": {
                    "enabled": True,
                    "spar_chord_fractions": [0.25, 0.70],
                    "rib_span_fractions": [0.03, 0.50, 0.97],
                    "rib_chord_divisions": 4,
                    "rib_height_divisions": 3,
                    "web_span_divisions": 2,
                    "web_thickness": 0.004,
                    "rib_thickness": 0.004,
                }
            }
            config.validate()
            dataset = TecplotDataset(
                zones=[
                    _wing_surface_zone(1, "fixed", -1.0, -4.0, 0.0, 2.0, 0.5, 1.8),
                    _wing_surface_zone(2, "control", -1.2, -3.8, 1.7, 2.5, 1.9, 2.4),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="control_box.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None
            self.assertEqual(
                72,
                sum(
                    element.component_name == "internal_control_surface_rib_panel"
                    for element in beam_model.internal_shell_elements
                ),
            )
            self.assertEqual(
                48,
                sum(
                    element.component_name == "internal_control_surface_spar_web"
                    for element in beam_model.internal_shell_elements
                ),
            )
            self.assertEqual(
                16,
                sum(
                    element.component_name == "internal_control_surface_spar_cap"
                    for element in beam_model.beam_elements
                ),
            )
            self.assertEqual(0, len(beam_model.modal_rbe2_connections))
            self.assertGreater(len(beam_model.modal_rbe3_connections), 38)
            self.assertEqual(
                3,
                sum(
                    row.get("structure_kind") == "control_surface_box"
                    for row in beam_model.internal_structure_station_rows
                ),
            )
            self.assertTrue(
                all(
                    beam_model.internal_element_owner_components[element.eid] == ["control"]
                    for element in beam_model.internal_shell_elements
                    if element.component_name.startswith("internal_control_surface")
                )
            )

    def test_horizontal_tail_box_replaces_sparse_tail_skeleton(self) -> None:
        with _workspace_temp_dir("bdf_tail_box_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.modal_structural_strategy = "shell_internal_skeleton"
            config.internal_structure_enabled = True
            config.beam_component_role_map = {"tail": "horizontal_tail"}
            config.internal_box_layouts = {
                "horizontal_tail": {
                    "enabled": True,
                    "chordwise_definition": "surface_edge_offset",
                    "geometry_method": "projected_triangle_intersection",
                    "front_edge_inset_ratio": 0.08,
                    "rear_edge_inset_ratio": 0.08,
                    "middle_spar_enabled": False,
                    "rib_span_fractions": [0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95],
                    "preserve_boundary_corners": True,
                    "rib_chord_divisions_min": 6,
                    "rib_height_divisions": 3,
                    "web_span_divisions_min": 3,
                    "web_thickness": 0.004,
                    "rib_thickness": 0.004,
                    "web_midheight_stringer_enabled": True,
                    "web_midheight_stringer_height_fractions": [0.50],
                    "web_midheight_stringer_scale": 0.10,
                    "web_midheight_stringer_scale_candidates": [0.10, 0.15, 0.20, 0.25],
                    "web_thickness_candidates": [0.004, 0.005, 0.006],
                }
            }
            config.validate()
            dataset = TecplotDataset(
                zones=[
                    _wing_surface_zone(1, "tail", -1.0, -4.0, 0.0, 2.0, 0.4, 1.5),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="tail_box.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None
            self.assertGreaterEqual(
                sum(
                    element.component_name == "internal_horizontal_tail_rib_panel"
                    for element in beam_model.internal_shell_elements
                ),
                144,
            )
            self.assertGreaterEqual(
                sum(
                    element.component_name == "internal_horizontal_tail_spar_web"
                    for element in beam_model.internal_shell_elements
                ),
                108,
            )
            self.assertGreaterEqual(
                sum(
                    element.component_name == "internal_horizontal_tail_spar_cap"
                    for element in beam_model.beam_elements
                ),
                36,
            )
            web_stringers = [
                element
                for element in beam_model.beam_elements
                if element.component_name == "internal_horizontal_tail_web_stringer"
            ]
            self.assertGreater(len(web_stringers), 0)
            spar_web_node_ids = {
                node_id
                for element in beam_model.internal_shell_elements
                if element.component_name == "internal_horizontal_tail_spar_web"
                for node_id in element.node_ids
            }
            self.assertTrue(all(
                element.ga in spar_web_node_ids and element.gb in spar_web_node_ids
                for element in web_stringers
            ))
            self.assertFalse(any(
                element.component_name in {"internal_wing_spar", "internal_wing_rib"}
                for element in beam_model.beam_elements
            ))
            tail_rows = [
                row for row in beam_model.internal_structure_station_rows
                if row.get("structure_kind") == "horizontal_tail_box"
            ]
            self.assertEqual(7, len(tail_rows))
            self.assertTrue(all(row["geometry_method"] == "projected_triangle_intersection" for row in tail_rows))
            self.assertTrue(all(row["interval_count"] == 1 for row in tail_rows))

    def test_horizontal_tail_root_carrythrough_connects_both_tails_to_frames(self) -> None:
        with _workspace_temp_dir("bdf_tail_carrythrough_") as temp_dir:
            config = _config(temp_dir)
            config.mass_model = "shell"
            config.modal_structural_strategy = "shell_internal_skeleton"
            config.internal_structure_enabled = True
            config.beam_component_role_map = {
                "body": "fuselage",
                "l_tail": "horizontal_tail",
                "r_tail": "horizontal_tail",
            }
            config.internal_box_layouts = {
                "horizontal_tail": {
                    "enabled": True,
                    "chordwise_definition": "surface_edge_offset",
                    "geometry_method": "projected_triangle_intersection",
                    "front_edge_inset_ratio": 0.08,
                    "rear_edge_inset_ratio": 0.08,
                    "middle_spar_enabled": False,
                    "rib_span_fractions": [0.05, 0.35, 0.65, 0.95],
                    "preserve_boundary_corners": True,
                    "rib_chord_divisions_min": 4,
                    "rib_height_divisions": 2,
                    "web_span_divisions_min": 2,
                    "web_thickness": 0.004,
                    "rib_thickness": 0.004,
                    "web_midheight_stringer_enabled": True,
                    "web_midheight_stringer_height_fractions": [0.50],
                    "web_midheight_stringer_scale": 0.10,
                    "web_midheight_stringer_scale_candidates": [0.10],
                    "web_thickness_candidates": [0.004],
                }
            }
            config.tail_root_carrythrough_enabled = True
            config.tail_root_carrythrough_transverse_divisions = 5
            config.tail_root_carrythrough_frame_connection_count = 4
            config.fuselage_frame_x_fractions = [0.0, 0.5, 0.7, 0.9, 1.0]
            config.fuselage_longeron_angles_deg = [0.0, 90.0, 180.0, 270.0]
            config.validate()

            body = _fuselage_surface_dataset().zones[0]
            dataset = TecplotDataset(
                zones=[
                    body,
                    _wing_surface_zone(2, "l_tail", -1.8, -4.0, 10.0, 14.0, 11.0, 13.0),
                    _wing_surface_zone(3, "r_tail", 1.8, 4.0, 10.0, 14.0, 11.0, 13.0),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="tail_carrythrough.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = augment_with_internal_structure(mesh, None, config)
            self.assertIsNotNone(beam_model)
            assert beam_model is not None

            caps = [
                element for element in beam_model.beam_elements
                if element.component_name == "internal_horizontal_tail_root_carrythrough_cap"
            ]
            webs = [
                element for element in beam_model.internal_shell_elements
                if element.component_name == "internal_horizontal_tail_root_carrythrough_web"
            ]
            frame_ties = [
                element for element in beam_model.beam_elements
                if element.component_name == "internal_horizontal_tail_root_carrythrough_frame_tie"
            ]
            supports = [
                connection for connection in beam_model.modal_rbe3_connections
                if connection.component_name.startswith("internal_horizontal_tail_root_carrythrough_")
            ]
            self.assertEqual(24, len(caps))
            self.assertEqual(48, len(webs))
            self.assertEqual(4, len(frame_ties))
            self.assertEqual(6, len(supports))
            self.assertTrue(all(len(connection.independent_nids) == 4 for connection in supports))

            summary_path = write_tail_root_carrythrough_summary_csv(
                beam_model, Path(temp_dir) / "tail_root_carrythrough_summary.csv"
            )
            load_path = write_tail_root_load_path_csv(
                beam_model, Path(temp_dir) / "tail_root_load_path.csv"
            )
            with open_result(summary_path, "r", encoding="utf-8", newline="") as file:
                summary_rows = list(csv.DictReader(file))
            with open_result(load_path, "r", encoding="utf-8", newline="") as file:
                load_rows = list(csv.DictReader(file))
            self.assertEqual(7, len(summary_rows))
            self.assertTrue(all(row["status"] == "PASS" for row in summary_rows))
            self.assertEqual(6, len(load_rows))
            self.assertTrue(all(row["status"] == "PASS" for row in load_rows))

    def test_tail_internal_localization_is_classified_before_tail_mode(self) -> None:
        with _workspace_temp_dir("tail_mode_classification_") as temp_dir:
            config = _config(temp_dir)
            diagnostics_dir = config.diagnostics_dir_path
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            with (diagnostics_dir / "modal_summary.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["mode", "frequency_hz", "classification"])
                writer.writeheader()
                writer.writerow({"mode": 11, "frequency_hz": 14.15, "classification": "elastic"})
            with (diagnostics_dir / "modal_component_displacement.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["mode", "component", "max_translation", "max_to_p95_ratio"],
                )
                writer.writeheader()
                writer.writerow({
                    "mode": 11,
                    "component": "internal_horizontal_tail_spar_web_grid",
                    "max_translation": 1.0,
                    "max_to_p95_ratio": 16.71,
                })
            with (diagnostics_dir / "modal_localization_summary.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.DictWriter(file, fieldnames=["mode", "max_to_p95_ratio"])
                writer.writeheader()
                writer.writerow({"mode": 11, "max_to_p95_ratio": 16.71})

            output_path = write_modal_mode_classification_csv(
                config,
                diagnostics_dir / "modal_mode_classification.csv",
            )
            with open_result(output_path, "r", encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual("local_internal_structure", row["classification"])
            self.assertEqual("FAIL", row["status"])

    def test_sol144_filters_aero_outputs_until_enabled(self) -> None:
        with _workspace_temp_dir("bdf_sol144_aero_output_filter_") as temp_dir:
            config = _config(temp_dir)
            config.extra_case_control_lines_sol144 = [
                "AEROF  = ALL",
                "APRES  = ALL",
                "STRESS = ALL",
            ]

            filtered_path = write_main_sol144(
                config,
                Path(temp_dir) / "main_sol144_filtered.bdf",
                "structure_model.bdf",
                "surface_beam_trim_coupling.bdf",
                "structure_constraints_trim.bdf",
                "aero_rigid_mesh.bdf",
                "aero_trim.bdf",
                "aero_pressure_dmij.bdf",
                "spline_coupling.bdf",
            )
            filtered_text = read_result_text(filtered_path, encoding="utf-8")
            self.assertNotIn("AEROF", filtered_text)
            self.assertNotIn("APRES", filtered_text)
            self.assertIn("STRESS = ALL", filtered_text)

            config.sol144_include_aero_outputs = True
            enabled_path = write_main_sol144(
                config,
                Path(temp_dir) / "main_sol144_enabled.bdf",
                "structure_model.bdf",
                "surface_beam_trim_coupling.bdf",
                "structure_constraints_trim.bdf",
                "aero_rigid_mesh.bdf",
                "aero_trim.bdf",
                "aero_pressure_dmij.bdf",
                "spline_coupling.bdf",
            )
            enabled_text = read_result_text(enabled_path, encoding="utf-8")
            self.assertIn("AEROF = ALL", enabled_text)
            self.assertIn("APRES = ALL", enabled_text)

    def test_reference_check_uses_structural_vsurface_ids_for_struc_spline6(self) -> None:
        with _workspace_temp_dir("bdf_reference_check_struc_vsurface_") as temp_dir:
            config = _config(temp_dir)
            config.spline_vstype = "STRUC"
            structural_mesh = prepare_surface_mesh(_dataset(), config)
            aerodynamic_mesh = prepare_surface_mesh(_dataset(), config)
            beam_model = EquivalentBeamModel(
                mass_estimates=[],
                beam_properties=[],
                beam_nodes=[
                    BeamNode(
                        nid=config.beam_grid_id_offset,
                        xyz=(0.0, 0.0, 0.0),
                        component_name="body",
                        station_index=0,
                    )
                ],
                beam_elements=[],
                concentrated_masses=[],
                rbe3_connections=[
                    Rbe3Connection(
                        eid=config.rbe3_id_offset,
                        refgrid=config.beam_grid_id_offset,
                        independent_nids=[1, 2, 3],
                        component_name="body",
                        section_beam_nid=config.beam_grid_id_offset,
                    )
                ],
            )
            pressure_mapping = map_element_pressure_to_nodal(aerodynamic_mesh, config)

            csv_path = write_bdf_reference_check_csv(
                structural_mesh=structural_mesh,
                aerodynamic_mesh=aerodynamic_mesh,
                pressure_mapping=pressure_mapping,
                beam_model=beam_model,
                config=config,
                diagnostics_dir=Path(temp_dir) / "diagnostics",
            )

            csv_text = read_result_text(csv_path, encoding="utf-8")
            self.assertIn("section VSLIST structural elements -> CTRIA3/CQUAD4", csv_text)
            self.assertNotIn("section VSLIST aerodynamic elements -> AETRIA3/AEQUAD4", csv_text)
            self.assertNotIn(",FAIL,", csv_text)

    def test_output_files_contain_expected_cards(self) -> None:
        with _workspace_temp_dir("bdf_writer_") as temp_dir:
            config = _config(temp_dir)
            config.param_post = -1
            mesh = prepare_surface_mesh(_dataset(), config)
            beam_model = build_equivalent_beam_model(mesh, config)
            pressure_mapping = map_element_pressure_to_nodal(mesh, config)
            validation = build_validation_report(mesh, pressure_mapping, config)

            structure_path = write_structural_model(mesh, config, Path(temp_dir) / "structure_model.bdf", beam_model)
            structure_modal_path = write_structural_model_modal(
                mesh,
                config,
                Path(temp_dir) / "structure_model_modal.bdf",
                beam_model,
            )
            structure_gui_path = write_structural_model_gui(
                mesh,
                config,
                Path(temp_dir) / "structure_model_gui.bdf",
                beam_model,
            )
            constraints_spc_path = write_structure_constraints_spc(
                config,
                Path(temp_dir) / "structure_constraints_spc.bdf",
                mesh,
                beam_model,
            )
            constraints_trim_path = write_structure_constraints_trim(
                config,
                Path(temp_dir) / "structure_constraints_trim.bdf",
                mesh,
                beam_model,
            )
            constraints_modal_path = write_structure_constraints_modal(
                config,
                Path(temp_dir) / "structure_constraints_modal.bdf",
                mesh,
                beam_model,
            )
            aero_path = write_aero_rigid_mesh(mesh, config, Path(temp_dir) / "aero_rigid_mesh.bdf")
            trim_path = write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")
            pressure_path = write_pressure_dmij(
                pressure_mapping,
                validation,
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            spline_path = write_spline_coupling(mesh, config, Path(temp_dir) / "spline_coupling.bdf", beam_model)
            surface_beam_rbe3_path = write_surface_beam_rbe3(
                config,
                Path(temp_dir) / "surface_beam_rbe3.bdf",
                beam_model,
            )
            surface_beam_trim_path = write_surface_beam_trim_coupling(
                config,
                Path(temp_dir) / "surface_beam_trim_coupling.bdf",
                beam_model,
            )
            surface_beam_modal_path = write_surface_beam_modal_coupling(
                config,
                Path(temp_dir) / "surface_beam_modal_coupling.bdf",
                beam_model,
            )
            sol101_path = write_main_sol101(
                config,
                Path(temp_dir) / "main_sol101.bdf",
                structure_path.name,
                surface_beam_rbe3_path.name,
                constraints_spc_path.name,
                pressure_path.name,
            )
            sol103_path = write_main_sol103(
                config,
                Path(temp_dir) / "main_sol103.bdf",
                structure_modal_path.name,
                surface_beam_modal_path.name,
                constraints_modal_path.name,
            )
            sol144_path = write_main_sol144(
                config,
                Path(temp_dir) / "main_sol144.bdf",
                structure_path.name,
                surface_beam_trim_path.name,
                constraints_trim_path.name,
                aero_path.name,
                trim_path.name,
                pressure_path.name,
                spline_path.name,
            )
            gui_path = write_main_gui(
                config,
                Path(temp_dir) / "main_sol144_gui.bdf",
                structure_gui_path.name,
            )

            structure_model = read_bdf_no_xref(structure_path, punch=True)
            self.assertGreaterEqual(len(structure_model.nodes), 3)
            self.assertGreaterEqual(len(structure_model.elements), 1)
            self.assertEqual(1, len(structure_model.materials))
            self.assertGreaterEqual(len(structure_model.properties), 1)
            for shell_property in structure_model.properties.values():
                if shell_property.type != "PSHELL":
                    continue
                self.assertEqual(config.material_id, shell_property.mid1)
                self.assertEqual(config.material_id, shell_property.mid2)
                self.assertEqual(config.material_id, shell_property.mid3)
                self.assertEqual(config.pshell_bending_inertia_ratio, shell_property.twelveIt3)
                self.assertAlmostEqual(config.pshell_transverse_shear_ratio, shell_property.tst)

            structure_modal_model = read_bdf_no_xref(structure_modal_path, punch=True)
            self.assertGreaterEqual(len(structure_modal_model.nodes), 3)
            self.assertGreaterEqual(len(structure_modal_model.elements), 1)
            self.assertEqual(1, len(structure_modal_model.materials))
            self.assertGreaterEqual(len(structure_modal_model.properties), 1)

            structure_gui_model = read_bdf_no_xref(structure_gui_path, punch=True)
            self.assertEqual(len(structure_model.nodes), len(structure_gui_model.nodes))
            self.assertEqual(len(structure_model.elements), len(structure_gui_model.elements))
            self.assertEqual(0, len(structure_gui_model.masses))
            self.assertFalse(
                any(line.startswith("CONM2") for line in read_result_text(structure_gui_path, encoding="utf-8").splitlines())
            )
            self.assertIn("structure_model_gui.bdf", read_result_text(gui_path, encoding="utf-8"))

            structure_text = read_result_text(structure_path, encoding="utf-8")
            self.assertIn("GRID", structure_text)
            self.assertNotIn("GRID*", structure_text)
            self.assertNotIn("PARAM", structure_text)
            self.assertNotIn("GRDPNT", structure_text)
            self.assertNotIn("SPC1", structure_text)
            self.assertNotIn("SUPORT", structure_text)
            self.assertNotIn("SUPORT1", structure_text)
            self.assertNotIn("EIGRL", structure_text)
            self.assertIn("PBAR", structure_text)
            self.assertIn("CBAR", structure_text)
            self.assertIn("CONM2", structure_text)
            self.assertNotIn("$REJECT_CARDS", structure_text)
            self.assertNotIn("$REJECT_LINES", structure_text)
            _assert_aligned_comment(self, structure_text, "MAT1", ["MID", "E", "G", "NU", "RHO"])
            _assert_aligned_comment(self, structure_text, "GRID", ["NID", "CP", "X1", "X2", "X3"])
            _assert_aligned_comment(self, structure_text, "PBAR", ["PID", "MID", "A", "I1"])
            _assert_aligned_comment(self, structure_text, "CONM2", ["EID", "G", "CID", "M"])

            structure_modal_text = read_result_text(structure_modal_path, encoding="utf-8")
            self.assertIn("GRID", structure_modal_text)
            self.assertNotIn("PARAM", structure_modal_text)
            self.assertNotIn("GRDPNT", structure_modal_text)
            self.assertNotIn("SPC1", structure_modal_text)
            self.assertNotIn("SUPORT", structure_modal_text)
            self.assertNotIn("SUPORT1", structure_modal_text)
            self.assertNotIn("EIGRL", structure_modal_text)
            self.assertIn("PBAR", structure_modal_text)
            self.assertIn("CBAR", structure_modal_text)
            self.assertNotIn("CONM2", structure_modal_text)
            self.assertIn("SOL103 modal shell-mass model", structure_modal_text)
            self.assertNotIn("$REJECT_CARDS", structure_modal_text)
            self.assertNotIn("$REJECT_LINES", structure_modal_text)
            self.assertRegex(structure_modal_text, r"MAT1\s+\d+\s+[^\n]*\s2700\.?")
            _assert_aligned_comment(self, structure_modal_text, "MAT1", ["MID", "E", "G", "NU", "RHO"])
            _assert_aligned_comment(self, structure_modal_text, "GRID", ["NID", "CP", "X1", "X2", "X3"])
            _assert_aligned_comment(self, structure_modal_text, "PBAR", ["PID", "MID", "A", "I1"])

            constraints_spc_text = read_result_text(constraints_spc_path, encoding="utf-8")
            self.assertIn("SPC1", constraints_spc_text)
            self.assertNotIn("SUPORT", constraints_spc_text)
            self.assertNotIn("PARAM", constraints_spc_text)
            self.assertFalse(any(line.startswith("SPC ") for line in constraints_spc_text.splitlines()))
            self.assertTrue(any(line.startswith("SPC1") and "1246" in line for line in constraints_spc_text.splitlines()))
            self.assertTrue(any(line.startswith("SPC1") and "246" in line for line in constraints_spc_text.splitlines()))
            _assert_aligned_comment(self, constraints_spc_text, "SPC1", ["SID", "C", "G1"])

            constraints_trim_text = read_result_text(constraints_trim_path, encoding="utf-8")
            self.assertIn("PARAM", constraints_trim_text)
            self.assertIn("GRDPNT", constraints_trim_text)
            self.assertIn("SPC1", constraints_trim_text)
            self.assertIn("single-point components 3 stabilization", constraints_trim_text)
            self.assertTrue(any(line.startswith("SPC1") and line.split()[2] == "3" for line in constraints_trim_text.splitlines()))
            self.assertNotIn("SUPORT", constraints_trim_text)
            self.assertNotIn("SUPORT1", constraints_trim_text)
            _assert_aligned_comment(self, constraints_trim_text, "PARAM", ["N", "V1"])
            _assert_aligned_comment(self, constraints_trim_text, "SPC1", ["SID", "C", "G1"])

            constraints_modal_text = read_result_text(constraints_modal_path, encoding="utf-8")
            self.assertIn("SPC1", constraints_modal_text)
            self.assertNotIn("SUPORT", constraints_modal_text)
            self.assertNotIn("PARAM", constraints_modal_text)
            self.assertNotIn("20", constraints_modal_text)
            _assert_aligned_comment(self, constraints_modal_text, "SPC1", ["SID", "C", "G1"])

            aero_text = read_result_text(aero_path, encoding="utf-8")
            self.assertIn("AEROS", aero_text)
            self.assertIn("AEGRID", aero_text)
            self.assertIn("AETRIA3", aero_text)
            self.assertNotIn("$REJECT_CARDS", aero_text)
            self.assertNotIn("$REJECT_LINES", aero_text)
            _assert_aligned_comment(self, aero_text, "AEROS", ["ACSID", "RCSID", "CREF", "BREF"])
            _assert_aligned_comment(self, aero_text, "AEGRID", ["ID", "CP", "X", "Y", "Z"])

            trim_text = read_result_text(trim_path, encoding="utf-8")
            self.assertNotIn("AEPARM", trim_text)
            self.assertIn("AESTAT", trim_text)
            self.assertIn("UXVEC", trim_text)
            self.assertIn("AEPRESS", trim_text)
            self.assertIn("TRIM", trim_text)
            self.assertNotIn("$REJECT_CARDS", trim_text)
            self.assertNotIn("$REJECT_LINES", trim_text)
            _assert_aligned_comment(self, trim_text, "AESTAT", ["ID", "LABEL"])
            _assert_aligned_comment(self, trim_text, "UXVEC", ["ID"])
            _assert_aligned_comment(self, trim_text, "AEPRESS", ["MACH", "SYMXZ", "SYMXY", "UXID"])
            _assert_aligned_comment(self, trim_text, "TRIM", ["ID", "MACH", "Q", "LABEL1", "UX1", "LABEL2", "UX2", "AEQR"])
            trim_lines = trim_text.splitlines()
            first_aestat_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AESTAT"))
            first_uxvec_line = next(i for i, line in enumerate(trim_lines) if line.startswith("UXVEC"))
            first_aepress_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AEPRESS"))
            first_trim_line = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            self.assertLess(first_aestat_line, first_uxvec_line)
            self.assertLess(first_uxvec_line, first_aepress_line)
            self.assertLess(first_aepress_line, first_trim_line)
            self.assertIn("INTERCPT", trim_text)
            self.assertFalse(any(line.startswith("AEPARM") and "INTERCPT" in line for line in trim_lines))
            uxvec_line_index = next(i for i, line in enumerate(trim_lines) if line.startswith("UXVEC"))
            self.assertRegex(trim_lines[uxvec_line_index], r"^UXVEC\s+\d+\s*$")
            self.assertIn("INTERCPT", _uxvec_block_text(trim_lines, uxvec_line_index))
            trim_line_index = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            trim_line_fields = trim_lines[trim_line_index].split()
            self.assertEqual("1.", trim_line_fields[-1])
            self.assertIn("ANGLEA", trim_lines[trim_line_index])
            self.assertNotIn("INTERCPT", trim_lines[trim_line_index])
            self.assertNotIn("URDD", trim_text)

            pressure_text = read_result_text(pressure_path, encoding="utf-8")
            self.assertIn("DMIJ", pressure_text)
            self.assertNotIn("AEPARM", pressure_text)
            self.assertNotIn("UXVEC", pressure_text)
            self.assertNotIn("AEPRESS", pressure_text)
            self.assertNotIn("TRIM,", pressure_text)
            self.assertNotIn("NODAL_PRESSURE_TABLE", pressure_text)
            self.assertIn("CFDPRS", pressure_text)
            self.assertRegex(pressure_text, r"DMIJ.*CFDPRS")
            self.assertNotIn("$REJECT_CARDS", pressure_text)
            self.assertNotIn("$REJECT_LINES", pressure_text)
            _assert_aligned_comment(self, pressure_text, "DMIJ", ["NAME", "0", "IFO", "TIN"])

            spline_text = read_result_text(spline_path, encoding="utf-8")
            self.assertIn("AELIST", spline_text)
            self.assertIn("SET1", spline_text)
            self.assertIn("SPLINE6", spline_text)
            self.assertNotIn("RBE3", spline_text)
            self.assertIn("THRU", spline_text)
            self.assertNotIn("$REJECT_CARDS", spline_text)
            self.assertNotIn("$REJECT_LINES", spline_text)
            self.assertNotIn("123456", spline_text)
            _assert_aligned_comment(self, spline_text, "AELIST", ["SID", "ID1", "ID2"])
            _assert_aligned_comment(self, spline_text, "SET1", ["SID", "ID1", "ID2"])
            _assert_aligned_comment(self, spline_text, "SPLINE6", ["EID", "CAERO", "AELIST"])

            surface_beam_rbe3_text = read_result_text(surface_beam_rbe3_path, encoding="utf-8")
            self.assertIn("RBE3", surface_beam_rbe3_text)
            self.assertNotIn("AELIST", surface_beam_rbe3_text)
            self.assertNotIn("SPLINE6", surface_beam_rbe3_text)
            self.assertNotIn("$REJECT_CARDS", surface_beam_rbe3_text)
            self.assertNotIn("$REJECT_LINES", surface_beam_rbe3_text)
            self.assertNotIn("123456", surface_beam_rbe3_text)
            _assert_aligned_comment(self, surface_beam_rbe3_text, "RBE3", ["EID", "", "REFG", "REFC"])
            assert beam_model is not None
            beam_grid_ids = {node.nid for node in beam_model.beam_nodes}
            surface_grid_ids = {node.structural_nid for node in mesh.nodes}
            self.assertTrue(beam_model.rbe3_connections)
            for connection in beam_model.rbe3_connections:
                self.assertIn(connection.refgrid, beam_grid_ids)
                self.assertEqual(connection.section_beam_nid, connection.refgrid)
                self.assertGreaterEqual(len(connection.independent_nids), 3)
                self.assertTrue(set(connection.independent_nids) <= surface_grid_ids)
            for connection in beam_model.rbe3_connections:
                self.assertFalse(
                    any(
                        str(connection.refgrid) in line
                        for line in constraints_spc_text.splitlines()
                        if line.startswith("SPC1")
                    )
                )

            surface_beam_trim_text = read_result_text(surface_beam_trim_path, encoding="utf-8")
            self.assertIn("RBE3", surface_beam_trim_text)
            self.assertIn("123456", surface_beam_trim_text)
            self.assertNotIn("$REJECT_CARDS", surface_beam_trim_text)
            self.assertNotIn("$REJECT_LINES", surface_beam_trim_text)
            _assert_aligned_comment(self, surface_beam_trim_text, "RBE3", ["EID", "", "REFG", "REFC"])

            surface_beam_modal_text = read_result_text(surface_beam_modal_path, encoding="utf-8")
            self.assertIn("RBE3", surface_beam_modal_text)
            self.assertNotIn("RBE2", surface_beam_modal_text)
            self.assertNotIn("$REJECT_CARDS", surface_beam_modal_text)
            self.assertNotIn("$REJECT_LINES", surface_beam_modal_text)
            self.assertIn("123", surface_beam_modal_text)
            self.assertNotIn("123456", surface_beam_modal_text)
            self.assertIn("shared shell nodes reserved by fuselage sections", surface_beam_modal_text)
            _assert_aligned_comment(self, surface_beam_modal_text, "RBE3", ["EID", "", "REFG", "REFC"])
            self.assertTrue(beam_model.modal_section_shell_ring_map)
            self.assertTrue(beam_model.modal_rbe3_connections)
            modal_shell_usage: dict[int, int] = {}
            self.assertEqual(len(beam_model.modal_section_shell_ring_map), len(beam_model.modal_rbe3_connections))
            for section_beam_nid, shell_ring_nids in beam_model.modal_section_shell_ring_map.items():
                self.assertGreaterEqual(len(shell_ring_nids), 3)
                self.assertIn(str(section_beam_nid), surface_beam_modal_text)
                for nid in shell_ring_nids:
                    modal_shell_usage[nid] = modal_shell_usage.get(nid, 0) + 1
            self.assertFalse([nid for nid, count in modal_shell_usage.items() if count > 1])
            shell_spc_lines = [
                line
                for line in constraints_modal_text.splitlines()
                if line.startswith("SPC1")
            ]
            constrained_modal_shell_nids = {
                int(token)
                for line in shell_spc_lines
                for token in line.split()[3:]
                if token.isdigit() and int(token) < config.beam_grid_id_offset
            }
            self.assertEqual(
                constrained_modal_shell_nids,
                set(beam_model.modal_reference_section_shell_nids) | set(beam_model.modal_body_section_shell_nids),
            )
            for connection in beam_model.modal_rbe3_connections:
                self.assertIn(connection.refgrid, beam_grid_ids)
                self.assertEqual(connection.section_beam_nid, connection.refgrid)
                self.assertTrue(set(connection.independent_nids) <= surface_grid_ids)
                self.assertGreaterEqual(len(connection.independent_nids), 3)
                self.assertNotIn(connection.refgrid, constrained_modal_shell_nids)
                if connection.component_name == "body":
                    self.assertTrue(set(connection.independent_nids) <= constrained_modal_shell_nids)

            sol101_text = read_result_text(sol101_path, encoding="utf-8")
            self.assertIn("SOL 101", sol101_text)
            self.assertIn("SPC = 1", sol101_text)
            self.assertRegex(sol101_text, r"PARAM\s+POST\s+-1")
            self.assertIn("INCLUDE 'structure_model.bdf'", sol101_text)
            self.assertIn("INCLUDE 'surface_beam_rbe3.bdf'", sol101_text)
            self.assertIn("INCLUDE 'structure_constraints_spc.bdf'", sol101_text)
            self.assertNotIn("structure_constraints_trim.bdf", sol101_text)
            self.assertEqual(1, sol101_text.count("BEGIN BULK"))
            sol101_lines = sol101_text.splitlines()
            self.assertEqual(["PARAM", "POST", "-1"], sol101_lines[sol101_lines.index("BEGIN BULK") + 1].split())
            self.assertTrue(sol101_lines[sol101_lines.index("BEGIN BULK") + 2].startswith("INCLUDE"))

            sol103_text = read_result_text(sol103_path, encoding="utf-8")
            self.assertIn("SOL 103", sol103_text)
            self.assertNotIn("SPC = 1", sol103_text)
            self.assertIn(f"METHOD = {config.eigrl_id}", sol103_text)
            self.assertIn("DISPLACEMENT(PLOT) = ALL", sol103_text)
            self.assertRegex(sol103_text, r"PARAM\s+POST\s+-1")
            self.assertIn("INCLUDE 'structure_model_modal.bdf'", sol103_text)
            self.assertIn("INCLUDE 'surface_beam_modal_coupling.bdf'", sol103_text)
            self.assertNotIn("INCLUDE 'structure_constraints_modal.bdf'", sol103_text)
            self.assertNotIn("INCLUDE 'structure_model.bdf'", sol103_text)
            self.assertNotIn("surface_beam_rbe3.bdf", sol103_text)
            self.assertNotIn("structure_constraints_spc.bdf", sol103_text)
            self.assertNotIn("structure_constraints_trim.bdf", sol103_text)
            self.assertIn(f"EIGRL,{config.eigrl_id},{config.sol103_eigrl_v1},,{config.eigrl_nd}", sol103_text)
            self.assertNotIn("aero_rigid_mesh.bdf", sol103_text)
            self.assertNotIn("aero_trim.bdf", sol103_text)
            self.assertNotIn("aero_pressure_dmij.bdf", sol103_text)
            self.assertNotIn("spline_coupling.bdf", sol103_text)
            self.assertEqual(1, sol103_text.count("BEGIN BULK"))
            sol103_lines = sol103_text.splitlines()
            self.assertEqual(["PARAM", "POST", "-1"], sol103_lines[sol103_lines.index("BEGIN BULK") + 1].split())
            self.assertTrue(sol103_lines[sol103_lines.index("BEGIN BULK") + 2].startswith("INCLUDE"))

            sol144_text = read_result_text(sol144_path, encoding="utf-8")
            self.assertIn("SOL 144", sol144_text)
            self.assertIn(f"AECONFIG = {config.aeconfig_name}", sol144_text)
            self.assertIn("TRIM = 1", sol144_text)
            self.assertIn("SPC = 1", sol144_text)
            self.assertIn(f"METHOD = {config.eigrl_id}", sol144_text)
            self.assertRegex(sol144_text, r"PARAM\s+POST\s+-1")
            self.assertNotIn("PARAM,POST", sol144_text)
            self.assertNotIn("SUPORT1 =", sol144_text)
            self.assertIn("PARAM   K6ROT", sol144_text)
            self.assertIn("PARAM   BAILOUT", sol144_text)
            self.assertIn("INCLUDE 'surface_beam_trim_coupling.bdf'", sol144_text)
            self.assertNotIn("surface_beam_rbe3.bdf", sol144_text)
            self.assertNotIn("surface_beam_modal_coupling.bdf", sol144_text)
            self.assertIn("INCLUDE 'structure_constraints_trim.bdf'", sol144_text)
            self.assertNotIn("structure_constraints_spc.bdf", sol144_text)
            self.assertIn("INCLUDE 'aero_rigid_mesh.bdf'", sol144_text)
            self.assertIn("INCLUDE 'aero_trim.bdf'", sol144_text)
            self.assertIn("INCLUDE 'aero_pressure_dmij.bdf'", sol144_text)
            self.assertIn(
                f"EIGRL,{config.eigrl_id},{config.eigrl_v1},,{config.eigrl_nd}",
                sol144_text,
            )
            self.assertEqual(1, sol144_text.count("BEGIN BULK"))
            sol144_lines = sol144_text.splitlines()
            self.assertEqual(["PARAM", "POST", "-1"], sol144_lines[sol144_lines.index("BEGIN BULK") + 1].split())
            self.assertIn("INCLUDE 'structure_model.bdf'", sol144_text)

    def test_main_decks_support_custom_param_post_value(self) -> None:
        with _workspace_temp_dir("bdf_param_post_") as temp_dir:
            config = _config(temp_dir)
            config.param_post = 0

            sol101_path = write_main_sol101(
                config,
                Path(temp_dir) / "main_sol101.bdf",
                "structure_model.bdf",
                "surface_beam_rbe3.bdf",
                "structure_constraints_spc.bdf",
                "aero_pressure_dmij.bdf",
            )
            sol103_path = write_main_sol103(
                config,
                Path(temp_dir) / "main_sol103.bdf",
                "structure_model_modal.bdf",
                "surface_beam_modal_coupling.bdf",
                "structure_constraints_modal.bdf",
            )
            sol144_path = write_main_sol144(
                config,
                Path(temp_dir) / "main_sol144.bdf",
                "structure_model.bdf",
                "surface_beam_trim_coupling.bdf",
                "structure_constraints_trim.bdf",
                "aero_rigid_mesh.bdf",
                "aero_trim.bdf",
                "aero_pressure_dmij.bdf",
                "spline_coupling.bdf",
            )

            for path in (sol101_path, sol103_path, sol144_path):
                text = read_result_text(path, encoding="utf-8")
                lines = text.splitlines()
                self.assertEqual(["PARAM", "POST", "0"], lines[lines.index("BEGIN BULK") + 1].split())

    def test_run_case_from_config_dual_grid_anglea_free_trim_generates_expected_outputs(self) -> None:
        with _workspace_temp_dir("bdf_dual_grid_main_") as temp_dir:
            structural_input = Path(temp_dir) / "structural.dat"
            _write_tecplot_dataset(structural_input, _structural_branched_dataset())
            aero_case_paths: list[tuple[float, Path]] = []
            for angle_deg in (0.0, 5.0, 10.0, 15.0):
                aero_path = Path(temp_dir) / f"aero_{int(angle_deg)}.dat"
                _write_tecplot_dataset(aero_path, _aero_branched_dataset(angle_deg))
                aero_case_paths.append((angle_deg, aero_path))

            config = _config(str(Path(temp_dir) / "case_output"))
            config.input_dat = str(structural_input)
            config.structure_input_dat = str(structural_input)
            config.aero_aoa_cases = [
                {"angle_deg": angle_deg, "path": str(path)}
                for angle_deg, path in aero_case_paths
            ]
            config.output_dir = str(Path(temp_dir) / "case_output")
            config.sol101_enabled = False
            config.sol103_enabled = False
            config.sol144_enabled = True
            config.sol144_support_mode = "free_trim"
            config.aeparm_variables = []
            config.aestat_variables = [{"id": 5001, "label": "ANGLEA"}]
            config.aesurf_variables = []
            config.uxvec_use_structured_fields = True
            config.uxvec_extra_fields = [{"label": "ANGLEA", "value": 1.0}]
            config.trim_variables = [{"label": "ANGLEA", "value": 0.0}]
            config.validate()

            result = run_case_from_config(config)

            self.assertIsNotNone(result.structural_dataset)
            self.assertIsNotNone(result.structural_mesh)
            self.assertIsNotNone(result.aerodynamic_dataset)
            self.assertIsNotNone(result.aerodynamic_mesh)
            self.assertIsNotNone(result.external_aero_pressure_model)
            self.assertNotIn("parsed_structure_dataset", result.generated_files)
            self.assertNotIn("parsed_aero_reference_dataset", result.generated_files)
            self.assertIn("main_sol144", result.generated_files)
            self.assertNotIn("main_sol144_gui", result.generated_files)
            self.assertNotIn("structure_model_gui", result.generated_files)
            self.assertNotIn("main_sol101", result.generated_files)
            self.assertNotIn("main_sol103", result.generated_files)
            self.assertFalse((Path(config.output_dir) / "main_sol101.bdf").exists())
            self.assertFalse((Path(config.output_dir) / "main_sol103.bdf").exists())

            trim_text = read_result_text(Path(config.output_dir) / "aero_trim.bdf", encoding="utf-8")
            trim_lines = trim_text.splitlines()
            self.assertIn("AESTAT", trim_text)
            self.assertIn("ANGLEA", trim_text)
            self.assertIn("AEPARM", trim_text)
            self.assertIn("AOA_EXT", trim_text)
            self.assertIn("AELINK", trim_text)
            self.assertIn("AEPRESS", trim_text)
            self.assertNotIn("AESURF", trim_text)
            self.assertNotIn("HTAIL_SYM", trim_text)
            self.assertEqual(2, sum(1 for line in trim_lines if line.startswith("UXVEC")))
            self.assertEqual(2, sum(1 for line in trim_lines if line.startswith("AEPRESS")))
            uxvec_blocks: list[str] = []
            for index, line in enumerate(trim_lines):
                if not line.startswith("UXVEC"):
                    continue
                block_lines = [line]
                continuation_index = index + 1
                while continuation_index < len(trim_lines) and trim_lines[continuation_index].startswith("*"):
                    block_lines.append(trim_lines[continuation_index])
                    continuation_index += 1
                uxvec_blocks.append(" ".join(block_lines))
            self.assertTrue(all("AOA_EXT" in block for block in uxvec_blocks))
            self.assertTrue(all("INTERCPT" not in block for block in uxvec_blocks))
            self.assertIn("087266462599716", trim_text)
            trim_line_index = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            self.assertIn("ANGLEA", trim_lines[trim_line_index])
            self.assertNotIn("AOA_EXT", trim_lines[trim_line_index])

            pressure_text = read_result_text(Path(config.output_dir) / "aero_pressure_dmij.bdf", encoding="utf-8")
            self.assertIn("DMIJ", pressure_text)
            self.assertIn("CFD0000", pressure_text)
            self.assertIn("CFD0005", pressure_text)
            self.assertNotIn("label=INTERCPT", pressure_text)
            self.assertNotIn("label=ANGLEA", pressure_text)

            diagnostics_dir = Path(config.output_dir) / "results_analysis"
            anglea_summary_path = diagnostics_dir / "anglea_linearization_summary.csv"
            self.assertTrue(anglea_summary_path.exists())
            anglea_summary_text = read_result_text(anglea_summary_path, encoding="utf-8")
            self.assertIn("10.0", anglea_summary_text)
            self.assertIn("15.0", anglea_summary_text)

            spline_text = read_result_text(Path(config.output_dir) / "spline_coupling.bdf", encoding="utf-8")
            self.assertEqual(
                len(result.equivalent_beam_model.rbe3_connections) if result.equivalent_beam_model is not None else 0,
                sum(1 for line in spline_text.splitlines() if line.startswith("SPLINE6")),
            )

    def test_sol144_requires_nonpositive_eigrl_v1_when_method_support_is_enabled(self) -> None:
        config = _config("output/test_case")
        config.sol144_support_mode = "cg_spc_suport"
        config.sol144_enabled = True
        config.eigrl_v1 = 0.1

        with self.assertRaisesRegex(
            ValueError,
            "eigrl_v1 must be <= 0.0 for SOL144 when METHOD/EIGRL support is enabled.",
        ):
            config.validate()

    def test_sol144_free_trim_writes_trim_specific_support_and_coupling(self) -> None:
        with _workspace_temp_dir("bdf_sol144_free_trim_") as temp_dir:
            config = _config(temp_dir)
            config.sol144_support_mode = "free_trim"
            mesh = prepare_surface_mesh(_branched_beam_dataset(), config)
            beam_model = build_equivalent_beam_model(mesh, config)
            assert beam_model is not None
            if beam_model.reference_point_xyz is not None:
                config.reference_point = beam_model.reference_point_xyz

            constraints_trim_path = write_structure_constraints_trim(
                config,
                Path(temp_dir) / "structure_constraints_trim.bdf",
                mesh,
                beam_model,
            )
            trim_coupling_path = write_surface_beam_trim_coupling(
                config,
                Path(temp_dir) / "surface_beam_trim_coupling.bdf",
                beam_model,
            )
            sol144_path = write_main_sol144(
                config,
                Path(temp_dir) / "main_sol144.bdf",
                "structure_model.bdf",
                trim_coupling_path.name,
                constraints_trim_path.name,
                "aero_rigid_mesh.bdf",
                "aero_trim.bdf",
                "aero_pressure_dmij.bdf",
                "spline_coupling.bdf",
            )

            constraints_trim_text = read_result_text(constraints_trim_path, encoding="utf-8")
            self.assertIn("SUPORT1", constraints_trim_text)
            self.assertNotIn("SPC1", constraints_trim_text)
            self.assertNotIn("GRDPNT", constraints_trim_text)
            self.assertNotIn("EIGRL", constraints_trim_text)
            self.assertIn("Beam-driven shell support mapping", constraints_trim_text)
            suport1_line = next(line for line in constraints_trim_text.splitlines() if line.startswith("SUPORT1"))
            suport1_fields = suport1_line.split()
            suport_grid_ids = [int(suport1_fields[2]), int(suport1_fields[4]), int(suport1_fields[6])]
            self.assertTrue(all(grid_id < config.beam_grid_id_offset for grid_id in suport_grid_ids))
            self.assertNotIn(str(beam_model.reference_grid_id), f"SUPORT1 {' '.join(suport1_fields[1:])}")
            _assert_aligned_comment(self, constraints_trim_text, "SUPORT1", ["SID", "ID1", "C1"])

            trim_coupling_text = read_result_text(trim_coupling_path, encoding="utf-8")
            self.assertIn("RBE3", trim_coupling_text)
            self.assertIn("123456", trim_coupling_text)
            _assert_aligned_comment(self, trim_coupling_text, "RBE3", ["EID", "", "REFG", "REFC"])

            sol144_text = read_result_text(sol144_path, encoding="utf-8")
            self.assertIn("SUPORT1 = 1", sol144_text)
            self.assertNotIn("SPC = 1", sol144_text)
            self.assertEqual(1, sol144_text.count(f"EIGRL,{config.eigrl_id},{config.eigrl_v1},,{config.eigrl_nd}"))

    def test_sol101_is_unchanged_when_only_sol144_support_mode_is_free_trim(self) -> None:
        with _workspace_temp_dir("bdf_sol101_sol144_split_") as temp_dir:
            config = _config(temp_dir)
            config.sol144_support_mode = "free_trim"

            sol101_path = write_main_sol101(
                config,
                Path(temp_dir) / "main_sol101.bdf",
                "structure_model.bdf",
                "surface_beam_rbe3.bdf",
                "structure_constraints_spc.bdf",
                "aero_pressure_dmij.bdf",
            )

            sol101_text = read_result_text(sol101_path, encoding="utf-8")
            self.assertIn("SPC = 1", sol101_text)
            self.assertNotIn("SUPORT1 =", sol101_text)

    def test_sol103_free_free_elastic_only_requires_positive_sol103_eigrl_v1(self) -> None:
        config = _config("output/test_case")
        config.sol103_boundary_mode = "free_free"
        config.sol103_extract_elastic_only = True
        config.sol103_eigrl_v1 = 0.0

        with self.assertRaisesRegex(
            ValueError,
            "sol103_eigrl_v1 must be > 0.0 when sol103_boundary_mode='free_free' and sol103_extract_elastic_only=true.",
        ):
            config.validate()

    def test_structure_and_spline_use_shared_structural_grids_for_exactly_coincident_zone_nodes(self) -> None:
        with _workspace_temp_dir("bdf_shared_nodes_") as temp_dir:
            config = _config(temp_dir)
            dataset = TecplotDataset(
                zones=[
                    TecplotZoneData(
                        zone_index=1,
                        zone_name="zoneA",
                        zone_type="FETriangle",
                        element_type="CTRIA3",
                        nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                        pressures=[1.0],
                        elements=[(1, 2, 3)],
                        node_count=3,
                        element_count=1,
                        pressure_location="cell-centered",
                    ),
                    TecplotZoneData(
                        zone_index=2,
                        zone_name="zoneB",
                        zone_type="FETriangle",
                        element_type="CTRIA3",
                        nodes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
                        pressures=[2.0],
                        elements=[(1, 2, 3)],
                        node_count=3,
                        element_count=1,
                        pressure_location="cell-centered",
                    ),
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="shared_edge.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            beam_model = build_equivalent_beam_model(mesh, config)

            structure_path = write_structural_model(mesh, config, Path(temp_dir) / "structure_model.bdf", beam_model)
            spline_path = write_spline_coupling(mesh, config, Path(temp_dir) / "spline_coupling.bdf", beam_model)

            unique_surface_structural_grid_count = len({node.structural_nid for node in mesh.nodes})
            self.assertEqual(4, unique_surface_structural_grid_count)
            beam_grid_count = len(beam_model.beam_nodes) if beam_model is not None else 0

            structure_text = read_result_text(structure_path, encoding="utf-8")
            grid_lines = [line for line in structure_text.splitlines() if line.startswith("GRID")]
            self.assertEqual(unique_surface_structural_grid_count + beam_grid_count, len(grid_lines))
            ctria3_lines = [line for line in structure_text.splitlines() if line.startswith("CTRIA3")]
            self.assertEqual(2, len(ctria3_lines))
            self.assertIn("       1       2       3", ctria3_lines[0])
            self.assertIn("       2       3       4", ctria3_lines[1])

            spline_text = read_result_text(spline_path, encoding="utf-8")
            self.assertIn("SET1", spline_text)
            self.assertIn("       1    THRU       3", spline_text)
            self.assertIn("       2    THRU       4", spline_text)

    def test_aeros_reference_estimation_uses_mesh_extents_and_projected_area(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_dataset(), config)
        cref, bref, sref = estimate_aeros_reference_values(mesh, config)
        self.assertAlmostEqual(1.0, cref)
        self.assertAlmostEqual(1.0, bref)
        self.assertAlmostEqual(0.5, sref)

    def test_coordinate_scale_updates_mesh_and_aeros_reference_values(self) -> None:
        config = _config("output/test_case")
        config.coordinate_scale = 100.0
        mesh = prepare_surface_mesh(_dataset(), config)
        self.assertEqual((100.0, 0.0, 0.0), mesh.nodes[1].xyz)
        cref, bref, sref = estimate_aeros_reference_values(mesh, config)
        self.assertAlmostEqual(100.0, cref)
        self.assertAlmostEqual(100.0, bref)
        self.assertAlmostEqual(5000.0, sref)

    def test_equivalent_beam_model_preserves_component_mass_in_conm2(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_dataset(), config)
        beam_model = build_equivalent_beam_model(mesh, config)
        self.assertIsNotNone(beam_model)
        assert beam_model is not None
        expected_mass = 0.5 * config.default_thickness * config.material_properties.density
        self.assertAlmostEqual(expected_mass, beam_model.total_mass)
        self.assertAlmostEqual(
            beam_model.total_mass,
            sum(item.mass for item in beam_model.concentrated_masses),
        )
        self.assertEqual(config.beam_default_segments + 1, len(beam_model.beam_nodes))
        self.assertEqual(config.beam_default_segments, len(beam_model.beam_elements))
        self.assertIn("total_shell_mass_kg", "\n".join(format_mass_summary_lines(beam_model)))
        self.assertIsNotNone(beam_model.center_of_gravity_xyz)
        self.assertIsNotNone(beam_model.reference_grid_id)
        self.assertIsNotNone(beam_model.reference_point_xyz)

    def test_branched_equivalent_beam_connects_and_symmetrizes_lifting_surfaces(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_branched_beam_dataset(), config)
        beam_model = build_equivalent_beam_model(mesh, config)
        self.assertIsNotNone(beam_model)
        assert beam_model is not None

        elements_by_component: dict[str, list] = {}
        for element in beam_model.beam_elements:
            elements_by_component.setdefault(element.component_name, []).append(element)

        nodes_by_component: dict[str, list] = {}
        for node in beam_model.beam_nodes:
            nodes_by_component.setdefault(node.component_name, []).append(node)

        branch_component_names = ["jiyi_left", "jiyi_ight", "shuiwei_left", "shuiwei_right", "chuiwei"]
        expected_branch_station_count = max(
            2,
            ceil((config.beam_min_total_nodes - len(nodes_by_component["body"])) / len(branch_component_names)),
        )
        self.assertGreaterEqual(len(beam_model.beam_nodes), config.beam_min_total_nodes)
        for component_name in branch_component_names:
            self.assertEqual(expected_branch_station_count, len(nodes_by_component[component_name]))
            self.assertEqual(expected_branch_station_count, len(elements_by_component[component_name]))

        for left_name, right_name in [("jiyi_left", "jiyi_ight"), ("shuiwei_left", "shuiwei_right")]:
            left_nodes = sorted(nodes_by_component[left_name], key=lambda node: node.station_index)
            right_nodes = sorted(nodes_by_component[right_name], key=lambda node: node.station_index)
            self.assertGreater(len(left_nodes), 2)
            self.assertEqual(len(left_nodes), len(right_nodes))
            for left_node, right_node in zip(left_nodes, right_nodes):
                self.assertAlmostEqual(left_node.xyz[0], right_node.xyz[0])
                self.assertAlmostEqual(left_node.xyz[2], right_node.xyz[2])
                self.assertAlmostEqual(left_node.xyz[1], -right_node.xyz[1])

        chuiwei_nodes = sorted(nodes_by_component["chuiwei"], key=lambda node: node.station_index)
        self.assertGreater(len(chuiwei_nodes), 2)
        self.assertLess(abs(chuiwei_nodes[0].xyz[1]), 0.1)
        self.assertLess(chuiwei_nodes[0].xyz[2], chuiwei_nodes[-1].xyz[2])

        shuiwei_left_nodes = sorted(nodes_by_component["shuiwei_left"], key=lambda node: node.station_index)
        shuiwei_right_nodes = sorted(nodes_by_component["shuiwei_right"], key=lambda node: node.station_index)
        self.assertGreater(len(shuiwei_left_nodes), 2)
        self.assertGreater(len(shuiwei_right_nodes), 2)
        self.assertLess(abs(shuiwei_left_nodes[0].xyz[1]), abs(shuiwei_left_nodes[-1].xyz[1]))
        self.assertLess(abs(shuiwei_right_nodes[0].xyz[1]), abs(shuiwei_right_nodes[-1].xyz[1]))

        body_nids = {node.nid for node in nodes_by_component["body"]}
        beam_grid_ids = {node.nid for node in beam_model.beam_nodes}
        surface_grid_ids = {node.structural_nid for node in mesh.nodes}
        component_map = {component.component_name: component for component in mesh.components}
        for component_name in branch_component_names:
            first_element = sorted(elements_by_component[component_name], key=lambda element: element.eid)[0]
            self.assertIn(first_element.ga, body_nids)
            component = component_map[component_name]
            component_node_ids = set(component.structural_node_ids)
            component_nodes = [
                node
                for node in mesh.nodes
                if node.zone_name == component.zone_name and node.structural_nid in component_node_ids
            ]
            x_values = [node.xyz[0] for node in component_nodes]
            y_values = [node.xyz[1] for node in component_nodes]
            for beam_node in nodes_by_component[component_name]:
                self.assertGreaterEqual(beam_node.xyz[0], min(x_values))
                self.assertLessEqual(beam_node.xyz[0], max(x_values))
                self.assertGreaterEqual(beam_node.xyz[1], min(y_values))
                self.assertLessEqual(beam_node.xyz[1], max(y_values))

        masses = {item.component_name: item.mass for item in beam_model.mass_estimates}
        self.assertAlmostEqual(masses["jiyi_left"], masses["jiyi_ight"])
        self.assertAlmostEqual(masses["shuiwei_left"], masses["shuiwei_right"])
        self.assertAlmostEqual(
            beam_model.total_mass,
            sum(item.mass for item in beam_model.concentrated_masses),
        )
        self.assertIsNotNone(beam_model.center_of_gravity_xyz)
        self.assertIsNotNone(beam_model.reference_grid_id)
        self.assertIn(beam_model.reference_grid_id, body_nids)
        section_nodes_by_component = {
            "body": nodes_by_component["body"],
            "jiyi_left": nodes_by_component["jiyi_left"],
            "jiyi_ight": nodes_by_component["jiyi_ight"],
            "shuiwei_left": nodes_by_component["shuiwei_left"],
            "shuiwei_right": nodes_by_component["shuiwei_right"],
            "chuiwei": nodes_by_component["chuiwei"],
        }
        axis_by_component = {
            "body": 0,
            "jiyi_left": 1,
            "jiyi_ight": 1,
            "shuiwei_left": 1,
            "shuiwei_right": 1,
            "chuiwei": 2,
        }
        expected_rbe3_count = sum(len(nodes) for nodes in section_nodes_by_component.values())
        self.assertEqual(expected_rbe3_count, len(beam_model.rbe3_connections))
        self.assertTrue(beam_model.reference_section_shell_nids)
        self.assertTrue(beam_model.body_section_shell_nids)
        self.assertTrue(beam_model.modal_reference_section_shell_nids)
        self.assertTrue(beam_model.section_shell_ring_map)
        self.assertTrue(beam_model.modal_section_shell_ring_map)
        self.assertTrue(set(beam_model.reference_section_shell_nids) <= surface_grid_ids)
        self.assertTrue(set(beam_model.body_section_shell_nids) <= surface_grid_ids)
        self.assertTrue(set(beam_model.modal_reference_section_shell_nids) <= surface_grid_ids)
        self.assertTrue(set(beam_model.modal_body_section_shell_nids) <= surface_grid_ids)
        independent_shell_union: set[int] = set()
        for connection in beam_model.rbe3_connections:
            self.assertIn(connection.refgrid, beam_grid_ids)
            self.assertEqual(connection.section_beam_nid, connection.refgrid)
            self.assertGreaterEqual(len(connection.independent_nids), 3)
            self.assertTrue(set(connection.independent_nids) <= surface_grid_ids)
            independent_shell_union.update(connection.independent_nids)
            section_nodes = section_nodes_by_component[connection.component_name]
            self.assertIn(connection.refgrid, {node.nid for node in section_nodes})
            self.assertIn(connection.refgrid, beam_model.rbe3_section_map)
            self.assertEqual(
                sorted(set(connection.independent_nids)),
                beam_model.rbe3_section_map[connection.refgrid],
            )
            self.assertEqual(
                beam_model.section_shell_ring_map[connection.refgrid],
                beam_model.rbe3_section_map[connection.refgrid],
            )
        self.assertTrue(surface_grid_ids <= independent_shell_union)

        modal_shell_usage: dict[int, int] = {}
        fuselage_section_nids = {node.nid for node in section_nodes_by_component["body"]}
        shared_modal_shell_nids: set[int] = set()
        for section_nid, shell_nids in beam_model.modal_section_shell_ring_map.items():
            self.assertGreaterEqual(len(shell_nids), 3)
            for structural_nid in shell_nids:
                modal_shell_usage[structural_nid] = modal_shell_usage.get(structural_nid, 0) + 1
            if section_nid in fuselage_section_nids:
                shared_modal_shell_nids.update(set(shell_nids) & set(beam_model.reference_section_shell_nids + beam_model.body_section_shell_nids))
        self.assertFalse([nid for nid, count in modal_shell_usage.items() if count > 1])
        self.assertGreaterEqual(beam_model.modal_reserved_shared_shell_node_count, 0)

        graph: dict[int, set[int]] = {node.nid: set() for node in beam_model.beam_nodes}
        for element in beam_model.beam_elements:
            graph[element.ga].add(element.gb)
            graph[element.gb].add(element.ga)
        start = beam_model.beam_nodes[0].nid
        visited = {start}
        frontier = [start]
        while frontier:
            node_id = frontier.pop()
            for neighbor in graph[node_id]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        self.assertEqual(set(graph), visited)

    def test_modal_section_shell_ring_map_assigns_shared_nodes_to_fuselage_only(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_shared_fuselage_wing_dataset(), config)
        beam_model = build_equivalent_beam_model(mesh, config)
        self.assertIsNotNone(beam_model)
        assert beam_model is not None

        body_component = next(component for component in mesh.components if component.component_name == "body")
        wing_component = next(component for component in mesh.components if component.component_name == "jiyi_left")
        shared_structural_nids = sorted(set(body_component.structural_node_ids) & set(wing_component.structural_node_ids))
        self.assertTrue(shared_structural_nids)

        body_section_nids = {
            node.nid for node in beam_model.beam_nodes if node.component_name == "body"
        }
        wing_section_nids = {
            node.nid for node in beam_model.beam_nodes if node.component_name == "jiyi_left"
        }

        shared_in_modal_body = set()
        shared_in_modal_wing = set()
        for section_nid, shell_nids in beam_model.modal_section_shell_ring_map.items():
            overlap = set(shell_nids) & set(shared_structural_nids)
            if section_nid in body_section_nids:
                shared_in_modal_body.update(overlap)
            if section_nid in wing_section_nids:
                shared_in_modal_wing.update(overlap)

        self.assertEqual(set(shared_structural_nids), shared_in_modal_body)
        self.assertFalse(shared_in_modal_wing)
        self.assertEqual(len(shared_structural_nids), beam_model.modal_reserved_shared_shell_node_count)

    def test_branched_wing_interface_station_uses_shared_body_section_center(self) -> None:
        config = _config("output/test_case")
        config.beam_min_total_nodes = 10
        mesh = prepare_surface_mesh(_shared_fuselage_wing_dataset(), config)
        beam_model = build_equivalent_beam_model(mesh, config)
        self.assertIsNotNone(beam_model)
        assert beam_model is not None

        body_component = next(component for component in mesh.components if component.component_name == "body")
        wing_component = next(component for component in mesh.components if component.component_name == "jiyi_left")
        shared_structural_nids = set(body_component.structural_node_ids) & set(wing_component.structural_node_ids)
        self.assertTrue(shared_structural_nids)

        wing_nodes = sorted(
            (node for node in beam_model.beam_nodes if node.component_name == "jiyi_left"),
            key=lambda node: node.station_index,
        )
        self.assertGreater(len(wing_nodes), 2)

        shared_points = {
            node.structural_nid: node.xyz
            for node in mesh.nodes
            if node.zone_name == wing_component.zone_name and node.structural_nid in shared_structural_nids
        }
        x_values = [xyz[0] for xyz in shared_points.values()]
        y_values = [xyz[1] for xyz in shared_points.values()]
        z_values = [xyz[2] for xyz in shared_points.values()]
        first_wing_station = wing_nodes[0].xyz
        self.assertGreaterEqual(first_wing_station[0], min(x_values))
        self.assertLessEqual(first_wing_station[0], max(x_values))
        self.assertGreaterEqual(first_wing_station[1], min(y_values))
        self.assertLessEqual(first_wing_station[1], max(y_values))
        self.assertGreaterEqual(first_wing_station[2], min(z_values))
        self.assertLessEqual(first_wing_station[2], max(z_values))

    def test_select_free_trim_support_nodes_uses_reference_point_and_rejects_collinear_mesh(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_dataset(), config)
        node_a, node_b, node_c = select_free_trim_support_nodes(mesh, config.reference_point)
        self.assertEqual((1, 2, 3), (node_a.structural_nid, node_b.structural_nid, node_c.structural_nid))

        collinear_dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="line",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                    pressures=[10.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                )
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="dummy.dat",
        )
        collinear_mesh = prepare_surface_mesh(collinear_dataset, config)
        with self.assertRaisesRegex(ValueError, "third non-collinear structural node"):
            select_free_trim_support_nodes(collinear_mesh, config.reference_point)

    def test_select_free_trim_support_beam_nodes_prefers_tails_and_falls_back_when_collinear(self) -> None:
        config = _config("output/test_case")
        mesh = prepare_surface_mesh(_branched_beam_dataset(), config)
        beam_model = build_equivalent_beam_model(mesh, config)
        self.assertIsNotNone(beam_model)
        assert beam_model is not None
        if beam_model.reference_point_xyz is not None:
            config.reference_point = beam_model.reference_point_xyz

        node_a, node_b, node_c = select_free_trim_support_beam_nodes(beam_model, config)
        self.assertEqual(beam_model.reference_grid_id, node_a.nid)
        self.assertEqual("shuiwei_left", node_b.component_name)
        self.assertEqual("shuiwei_right", node_c.component_name)

        reference_node = next(node for node in beam_model.beam_nodes if node.nid == beam_model.reference_grid_id)
        for offset, node in enumerate(
            sorted(
                (node for node in beam_model.beam_nodes if node.component_name in {"shuiwei_left", "shuiwei_right"}),
                key=lambda node: (node.component_name, node.station_index, node.nid),
            ),
            start=1,
        ):
            node.xyz = (reference_node.xyz[0] + float(offset), reference_node.xyz[1], reference_node.xyz[2])

        fallback_a, fallback_b, fallback_c = select_free_trim_support_beam_nodes(beam_model, config)
        self.assertEqual(reference_node.nid, fallback_a.nid)
        self.assertNotEqual({"shuiwei_left", "shuiwei_right"}, {fallback_b.component_name, fallback_c.component_name})
        self.assertNotEqual(fallback_b.component_name, fallback_c.component_name)

    def test_aero_trim_supports_active_symmetric_aesurf(self) -> None:
        with _workspace_temp_dir("bdf_trim_aesurf_") as temp_dir:
            config = _config(temp_dir)
            mesh = prepare_surface_mesh(_branched_beam_dataset(), config)
            config.aesurf_variables = [
                {
                    "id": 6001,
                    "label": "HTAIL_SYM",
                    "cid1": 0,
                    "component_name_1": "shuiwei_left",
                    "cid2": 0,
                    "component_name_2": "shuiwei_right",
                    "eff": 1.0,
                    "ldw": "LDW",
                    "crefc": 1.0,
                    "crefs": 1.0,
                    "pllim": -0.5235987756,
                    "pulim": 0.5235987756,
                    "hmllim": None,
                    "hmulim": None,
                    "tqllim": None,
                    "tqulim": None,
                }
            ]
            config.uxvec_use_structured_fields = True
            config.uxvec_intercpt_value = 1.0
            config.uxvec_extra_fields = [
                {"label": "ANGLEA", "value": 1.0},
                {"label": "HTAIL_SYM", "value": 1.0},
            ]
            config.trim_variables = [
                {"label": "ANGLEA", "value": 0.0},
                {"label": "HTAIL_SYM", "value": 0.0},
            ]
            config.validate()

            trim_path = write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")
            trim_text = read_result_text(trim_path, encoding="utf-8")
            trim_lines = trim_text.splitlines()

            self.assertIn("AESURF", trim_text)
            self.assertIn("HTAIL_SYM", trim_text)
            self.assertNotIn("CFDLOAD", trim_text)
            _assert_aligned_comment(self, trim_text, "AESURF*", ["ID", "LABEL", "CID1", "ALID1"], width=16)

            aesurf_line_index = next(i for i, line in enumerate(trim_lines) if line.startswith("AESURF*"))
            aesurf_fields = trim_lines[aesurf_line_index].split()
            aesurf_continuation_fields = trim_lines[aesurf_line_index + 1].split()
            component_indices = {
                component.component_name: component_index
                for component_index, component in enumerate(mesh.components)
            }
            self.assertEqual(
                str(component_vsurface_aelist_id(config, component_indices["shuiwei_left"])),
                aesurf_fields[4],
            )
            self.assertEqual(
                str(component_vsurface_aelist_id(config, component_indices["shuiwei_right"])),
                aesurf_continuation_fields[2],
            )

            first_aestat_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AESTAT"))
            first_aesurf_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AESURF"))
            first_uxvec_line = next(i for i, line in enumerate(trim_lines) if line.startswith("UXVEC"))
            first_trim_line = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            self.assertLess(first_aestat_line, first_aesurf_line)
            self.assertLess(first_aesurf_line, first_uxvec_line)
            self.assertLess(first_uxvec_line, first_trim_line)
            uxvec_block = _uxvec_block_text(trim_lines, first_uxvec_line)
            self.assertIn("INTERCPT", uxvec_block)
            self.assertIn("ANGLEA", uxvec_block)
            self.assertIn("HTAIL_SYM", uxvec_block)
            self.assertEqual(["TRIM*", "1", ".6", "100.", "ANGLEA"], trim_lines[first_trim_line].split())
            self.assertEqual(["*", "0.", "HTAIL_SYM", "0.", "1."], trim_lines[first_trim_line + 1].split())

    def test_aero_trim_supports_custom_aeparm_and_multiple_uxvec_fields(self) -> None:
        with _workspace_temp_dir("bdf_trim_custom_") as temp_dir:
            config = _config(temp_dir)
            mesh = prepare_surface_mesh(_dataset(), config)
            config.aeparm_variables = [
                {"id": 11, "label": "THRUST", "units": "LBS"},
                {"id": 12, "label": "SIDESLP", "units": "DEG"},
            ]
            config.aestat_variables = [
                {"id": 5001, "label": "ANGLEA"},
                {"id": 5002, "label": "ROLL"},
                {"id": 5003, "label": "PITCH"},
            ]
            config.uxvec_use_structured_fields = True
            config.uxvec_intercpt_value = 1.0
            config.uxvec_extra_fields = [
                {"label": "THRUST", "value": 2.5},
                {"label": "SIDESLP", "value": 0.0},
            ]
            config.trim_variables = [
                {"label": "ANGLEA", "value": 2.0},
                {"label": "ROLL", "value": 0.5},
                {"label": "PITCH", "value": 0.0},
            ]
            config.validate()

            trim_path = write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")
            trim_text = read_result_text(trim_path, encoding="utf-8")

            self.assertIn("AEPARM", trim_text)
            self.assertIn("AESTAT", trim_text)
            self.assertIn("INTERCPT", trim_text)
            self.assertIn("SIDESLP", trim_text)
            self.assertIn("THRUST", trim_text)
            self.assertIn("ANGLEA", trim_text)
            self.assertIn("ROLL", trim_text)
            self.assertIn("PITCH", trim_text)
            self.assertIn("UXVEC", trim_text)
            self.assertRegex(trim_text, r"INTERCPT")
            self.assertRegex(trim_text, r"ANGLEA")
            self.assertRegex(trim_text, r"SIDESLP")
            self.assertNotIn("$REJECT_CARDS", trim_text)
            self.assertNotIn("$REJECT_LINES", trim_text)
            _assert_aligned_comment(self, trim_text, "AEPARM", ["ID", "LABEL", "UNITS"])
            _assert_aligned_comment(self, trim_text, "AESTAT", ["ID", "LABEL"])
            _assert_aligned_comment(self, trim_text, "UXVEC", ["ID"])
            trim_lines = trim_text.splitlines()
            first_aeparm_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AEPARM"))
            first_aestat_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AESTAT"))
            first_uxvec_line = next(i for i, line in enumerate(trim_lines) if line.startswith("UXVEC"))
            first_aepress_line = next(i for i, line in enumerate(trim_lines) if line.startswith("AEPRESS"))
            first_trim_line = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            self.assertLess(first_aeparm_line, first_aestat_line)
            self.assertLess(first_aestat_line, first_uxvec_line)
            self.assertLess(first_uxvec_line, first_aepress_line)
            self.assertLess(first_aepress_line, first_trim_line)
            self.assertRegex(trim_lines[first_uxvec_line], r"^UXVEC\s+\d+\s*$")
            self.assertIn("INTERCPT", _uxvec_block_text(trim_lines, first_uxvec_line))
            trim_first_fields = trim_lines[first_trim_line].split()
            self.assertEqual("1.", trim_first_fields[-1])
            self.assertIn("PITCH", trim_lines[first_trim_line + 1])

    def test_trim_aeqr_stays_in_ninth_field_and_third_variable_moves_to_continuation(self) -> None:
        with _workspace_temp_dir("bdf_trim_aeqr_") as temp_dir:
            config = _config(temp_dir)
            mesh = prepare_surface_mesh(_dataset(), config)
            config.aeparm_variables = []
            config.aestat_variables = [
                {"id": 5001, "label": "ANGLEA"},
                {"id": 5002, "label": "PITCH"},
                {"id": 5003, "label": "URDD3"},
            ]
            config.uxvec_extra_fields = []
            config.trim_variables = [
                {"label": "ANGLEA", "value": 0.0},
                {"label": "PITCH", "value": 0.0},
                {"label": "URDD3", "value": 0.0},
            ]
            config.trim_aeqr = 1.0
            config.validate()

            trim_path = write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")
            trim_lines = read_result_text(trim_path, encoding="utf-8").splitlines()
            trim_line_index = next(i for i, line in enumerate(trim_lines) if line.startswith("TRIM"))
            first_trim_fields = trim_lines[trim_line_index].split()
            self.assertEqual(["TRIM", "1", ".6", "100.", "ANGLEA", "0.", "PITCH", "0.", "1."], first_trim_fields)
            self.assertIn("URDD3", trim_lines[trim_line_index + 1])

    def test_trim_config_rejects_intercpt_as_control_variable(self) -> None:
        config = _config("output/test_case")
        config.aeparm_variables = [{"id": 1, "label": "INTERCPT", "units": ""}]
        with self.assertRaisesRegex(ValueError, "INTERCPT cannot be used as an AEPARM label"):
            config.validate()

        config = _config("output/test_case")
        config.aestat_variables = [{"id": 5001, "label": "INTERCPT"}]
        with self.assertRaisesRegex(ValueError, "INTERCPT cannot be used as an AESTAT label"):
            config.validate()

        config = _config("output/test_case")
        config.aesurf_variables = [
            {
                "id": 6001,
                "label": "INTERCPT",
                "cid1": 0,
                "component_name_1": "shuiwei_left",
                "cid2": 0,
                "component_name_2": "shuiwei_right",
                "eff": 1.0,
                "ldw": "LDW",
                "crefc": 1.0,
                "crefs": 1.0,
                "pllim": -0.5,
                "pulim": 0.5,
                "hmllim": None,
                "hmulim": None,
                "tqllim": None,
                "tqulim": None,
            }
        ]
        with self.assertRaisesRegex(ValueError, "INTERCPT cannot be used as an AESURF label"):
            config.validate()

        config = _config("output/test_case")
        config.trim_variables = [{"label": "INTERCPT", "value": 1.0}]
        with self.assertRaisesRegex(ValueError, "must be a defined AEPARM/AESTAT/AESURF label"):
            config.validate()

    def test_trim_config_rejects_unknown_uxvec_or_trim_labels(self) -> None:
        config = _config("output/test_case")
        config.aestat_variables = []
        config.uxvec_use_structured_fields = True
        config.uxvec_extra_fields = [{"label": "UNKNOWN", "value": 1.0}]
        with self.assertRaisesRegex(ValueError, "must match an AEPARM/AESTAT/AESURF label"):
            config.validate()

        config = _config("output/test_case")
        config.uxvec_use_structured_fields = True
        config.uxvec_extra_fields = [{"label": "ANGLEA", "value": 0.5}]
        with self.assertRaisesRegex(ValueError, "must be 1.0 when the label references AESTAT"):
            config.validate()

        config = _config("output/test_case")
        config.aestat_variables = []
        config.uxvec_labels = ["INTERCPT"]
        config.uxvec_values = [1.0]
        config.trim_variables = [{"label": "UNKNOWN", "value": 1.0}]
        with self.assertRaisesRegex(ValueError, "must be a defined AEPARM/AESTAT/AESURF label"):
            config.validate()

    def test_dmij_can_write_actual_pressure_values_with_even_row_count(self) -> None:
        with _workspace_temp_dir("bdf_dmij_even_") as temp_dir:
            config = _config(temp_dir)
            config.dmij_value_mode = "actual_pressure"
            pressure_mapping = _custom_pressure_mapping([10.111111, 20.222222, 30.333333, 40.444444])
            validation = _custom_validation()
            pressure_path = write_pressure_dmij(
                pressure_mapping,
                validation,
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            pressure_text = read_result_text(pressure_path, encoding="utf-8")
            self.assertRegex(pressure_text, r"CFDPRS\s+0\s+9\s+1\s+0\s+0\s+1")
            self.assertRegex(pressure_text, r"CFDPRS\s+1\s+1")
            self.assertIn("1000", pressure_text)
            self.assertIn("1001", pressure_text)
            self.assertIn("1002", pressure_text)
            self.assertIn("1003", pressure_text)
            self.assertIn("10.11111", pressure_text)
            self.assertRegex(pressure_text, r"1000\s+3")
            self.assertRegex(pressure_text, r"1003\s+3")
            self.assertIn("40.44444", pressure_text)

    def test_dmij_rounds_cp_values_to_five_decimals_with_odd_row_count(self) -> None:
        with _workspace_temp_dir("bdf_dmij_odd_") as temp_dir:
            config = _config(temp_dir)
            config.dmij_value_mode = "cp_per_q"
            config.q_inf = 10.0
            pressure_mapping = _custom_pressure_mapping([1.111119, 2.222229, 3.333339])
            validation = _custom_validation()
            pressure_path = write_pressure_dmij(
                pressure_mapping,
                validation,
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            pressure_text = read_result_text(pressure_path, encoding="utf-8")
            self.assertRegex(pressure_text, r"CFDPRS\s+0\s+9\s+1\s+0\s+0\s+1")
            self.assertRegex(pressure_text, r"CFDPRS\s+1\s+1")
            self.assertRegex(pressure_text, r"1000\s+3")
            self.assertRegex(pressure_text, r"1002\s+3")
            self.assertRegex(pressure_text, r"(?<!\d)\.?11111(?!\d)")
            self.assertRegex(pressure_text, r"(?<!\d)\.?22222(?!\d)")
            self.assertRegex(pressure_text, r"(?<!\d)\.?33333(?!\d)")

    def test_equivalent_force_mode_writes_three_direction_dmik_and_aeforce(self) -> None:
        with _workspace_temp_dir("bdf_dmik_force_") as temp_dir:
            config = _config(temp_dir)
            config.external_aero_load_type = "equivalent_force"
            config.pressure_sign = -1.0
            config.q_inf = 10.0
            config.validate()
            pressure_mapping = _custom_pressure_mapping([20.0, 30.0])
            pressure_mapping.nodal_pressures[0].area_vector = (1.0, 2.0, 3.0)
            pressure_mapping.nodal_pressures[1].area_vector = (-2.0, 1.0, 0.5)
            pressure_model = ExternalAeroPressureModel(
                reference_mapping=pressure_mapping,
                states=[
                    ExternalAeroPressureState(101, "CFD0000", 0.0, 0.0, [20.0, 30.0]),
                    ExternalAeroPressureState(102, "CFD0005", 5.0, 5.0 * pi / 180.0, [25.0, 35.0]),
                ],
            )

            force_path = write_pressure_dmij(
                pressure_model,
                _custom_validation(),
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            force_text = read_result_text(force_path, encoding="utf-8")
            self.assertIn("DMIK", force_text)
            self.assertNotIn("DMIJ", force_text)
            self.assertRegex(force_text, r"1000\s+1\s+-2")
            self.assertRegex(force_text, r"1000\s+2\s+-4")
            self.assertRegex(force_text, r"1000\s+3\s+-6")
            self.assertRegex(force_text, r"1001\s+1\s+6")
            self.assertRegex(force_text, r"1001\s+2\s+-3")
            self.assertRegex(force_text, r"1001\s+3\s+-1.5")

            mesh = prepare_surface_mesh(_dataset(), config)
            trim_path = write_aero_trim(
                mesh,
                config,
                Path(temp_dir) / "aero_trim.bdf",
                external_pressure_model=pressure_model,
            )
            trim_text = read_result_text(trim_path, encoding="utf-8")
            self.assertEqual(2, sum(line.startswith("AEFORCE") for line in trim_text.splitlines()))
            self.assertNotIn("AEPRESS", trim_text)
            self.assertIn("AERO", trim_text)
            self.assertIn("CFD0000", trim_text)
            self.assertIn("CFD0005", trim_text)
            _assert_aligned_comment(self, trim_text, "AEFORCE", ["MACH", "SYMXZ", "SYMXY", "UXID"], width=16)

    def test_single_state_equivalent_force_writes_three_direction_dmik_and_aeforce(self) -> None:
        with _workspace_temp_dir("bdf_dmik_single_state_") as temp_dir:
            config = _config(temp_dir)
            config.external_aero_load_type = "equivalent_force"
            config.pressure_sign = -1.0
            config.q_inf = 10.0
            config.validate()
            pressure_mapping = _custom_pressure_mapping([20.0])
            pressure_mapping.nodal_pressures[0].area_vector = (1.0, 2.0, 3.0)

            force_path = write_pressure_dmij(
                pressure_mapping,
                _custom_validation(),
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            force_text = read_result_text(force_path, encoding="utf-8")
            self.assertIn("Single-state UXVEC INTERCPT", force_text)
            self.assertRegex(force_text, r"1000\s+1\s+-2")
            self.assertRegex(force_text, r"1000\s+2\s+-4")
            self.assertRegex(force_text, r"1000\s+3\s+-6")

            mesh = prepare_surface_mesh(_dataset(), config)
            trim_path = write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")
            trim_text = read_result_text(trim_path, encoding="utf-8")
            self.assertEqual(1, sum(line.startswith("AEFORCE") for line in trim_text.splitlines()))
            self.assertNotIn("AEPRESS", trim_text)
            self.assertIn("INTERCPT", trim_text)

    def test_equivalent_force_dmik_splits_large_columns(self) -> None:
        with _workspace_temp_dir("bdf_dmik_force_split_") as temp_dir:
            config = _config(temp_dir)
            config.external_aero_load_type = "equivalent_force"
            config.q_inf = 10.0
            config.validate()
            pressure_mapping = _custom_pressure_mapping([1.0] * 1667)
            for record in pressure_mapping.nodal_pressures:
                record.area_vector = (1.0, 1.0, 1.0)
            pressure_model = ExternalAeroPressureModel(
                reference_mapping=pressure_mapping,
                states=[
                    ExternalAeroPressureState(101, "CFD0000", 0.0, 0.0, [1.0] * 1667),
                    ExternalAeroPressureState(102, "CFD0005", 5.0, 5.0 * pi / 180.0, [1.0] * 1667),
                ],
            )

            force_path = write_pressure_dmij(
                pressure_model,
                _custom_validation(),
                config,
                Path(temp_dir) / "aero_pressure_dmij.bdf",
            )
            matrix_lines = [
                line
                for line in read_result_text(force_path, encoding="utf-8").splitlines()
                if line.startswith("DMIK")
            ]
            self.assertEqual(6, len(matrix_lines))
            self.assertEqual(3, sum("CFD0000" in line for line in matrix_lines))
            self.assertEqual(3, sum("CFD0005" in line for line in matrix_lines))

    def test_default_small_field_and_optional_large_field_outputs(self) -> None:
        with _workspace_temp_dir("bdf_size_") as temp_dir:
            config = _config(temp_dir)
            mesh = prepare_surface_mesh(_dataset(), config)

            beam_model = build_equivalent_beam_model(mesh, config)
            small_path = write_structural_model(mesh, config, Path(temp_dir) / "structure_small.bdf", beam_model)
            small_text = read_result_text(small_path, encoding="utf-8")
            self.assertIn("GRID", small_text)
            self.assertNotIn("GRID*", small_text)

            config.bdf_field_format = "large"
            large_path = write_structural_model(mesh, config, Path(temp_dir) / "structure_large.bdf", beam_model)
            large_text = read_result_text(large_path, encoding="utf-8")
            self.assertIn("GRID*", large_text)
            _assert_aligned_comment(self, large_text, "GRID*", ["NID", "CP", "X1", "X2", "X3"], width=16)

    def test_aeros_reference_values_follow_configured_aircraft_axes(self) -> None:
        with _workspace_temp_dir("bdf_aeros_axis_map_") as temp_dir:
            config = _config(temp_dir)
            config.aircraft_axis_map = {
                "longitudinal": "x",
                "lateral": "z",
                "vertical": "y",
            }
            config.validate()
            dataset = TecplotDataset(
                zones=[
                    _quad_zone(
                        1,
                        "zone",
                        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 2.0), (1.0, 0.0, 2.0)],
                    )
                ],
                variable_names=["X", "Y", "Z", "Pressure"],
                source_file="axis_map.dat",
            )
            mesh = prepare_surface_mesh(dataset, config)
            self.assertEqual((1.0, 2.0, 2.0), estimate_aeros_reference_values(mesh, config))


@unittest.skipIf(PYNASTRAN_AVAILABLE, "pyNastran is installed; missing-dependency guard is not applicable.")
class MissingPyNastranDependencyTest(unittest.TestCase):
    def test_writer_raises_clear_error_when_pynastran_is_missing(self) -> None:
        with _workspace_temp_dir("bdf_missing_") as temp_dir:
            config = _config(temp_dir)
            with self.assertRaisesRegex(ModuleNotFoundError, "pyNastran is required for BDF creation"):
                mesh = prepare_surface_mesh(_dataset(), config)
                write_aero_trim(mesh, config, Path(temp_dir) / "aero_trim.bdf")


if __name__ == "__main__":
    unittest.main()
