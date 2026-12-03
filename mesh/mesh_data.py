from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Nastran.runner.runner import RunResult


@dataclass
class TecplotZoneData:
    zone_index: int
    zone_name: str
    zone_type: str
    element_type: str
    nodes: list[tuple[float, float, float]]
    pressures: list[float]
    elements: list[tuple[int, ...]]
    node_count: int
    element_count: int
    pressure_location: str
    extra_variables: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class TecplotDataset:
    zones: list[TecplotZoneData]
    variable_names: list[str]
    source_file: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedNode:
    node_ref: int
    zone_index: int
    zone_name: str
    xyz: tuple[float, float, float]
    structural_nid: int
    aerodynamic_nid: int


@dataclass
class PreparedSurfaceElement:
    element_ref: int
    zone_index: int
    zone_name: str
    element_type: str
    node_refs: tuple[int, ...]
    structural_eid: int
    aerodynamic_eid: int
    structural_pid: int
    aerodynamic_cmpid: int
    pressure_value: float | None


@dataclass
class ComponentInfo:
    zone_index: int
    zone_name: str
    component_name: str
    structural_pid: int
    aerodynamic_cmpid: int
    thickness: float
    structural_node_ids: list[int]
    structural_node_start: int
    structural_node_end: int
    aerodynamic_node_start: int
    aerodynamic_node_end: int
    structural_element_start: int
    structural_element_end: int
    aerodynamic_element_start: int
    aerodynamic_element_end: int
    aelist_id: int
    structural_set_id: int
    spline_id: int


@dataclass
class ComponentMassEstimate:
    zone_name: str
    component_name: str
    area: float
    thickness: float
    density: float
    mass: float


@dataclass
class BeamProperty:
    pid: int
    mid: int
    area: float
    i1: float
    i2: float
    j: float
    component_name: str


@dataclass
class BeamNode:
    nid: int
    xyz: tuple[float, float, float]
    component_name: str
    station_index: int


@dataclass
class BeamElement:
    eid: int
    pid: int
    ga: int
    gb: int
    orientation: tuple[float, float, float]
    component_name: str


@dataclass
class ConcentratedMass:
    eid: int
    nid: int
    mass: float
    inertia: tuple[float, float, float, float, float, float]
    component_name: str


@dataclass
class Rbe3Connection:
    eid: int
    refgrid: int
    independent_nids: list[int]
    component_name: str
    section_beam_nid: int | None = None
    use_for_spline: bool = True
    reference_components: str | None = None
    independent_components: str | None = None


@dataclass
class Rbe2Connection:
    eid: int
    independent_nid: int
    dependent_nids: list[int]
    components: str
    component_name: str


@dataclass
class InternalShellProperty:
    pid: int
    mid: int
    thickness: float
    component_name: str


@dataclass
class InternalShellElement:
    eid: int
    pid: int
    node_ids: list[int]
    component_name: str


@dataclass
class EquivalentBeamModel:
    mass_estimates: list[ComponentMassEstimate]
    beam_properties: list[BeamProperty]
    beam_nodes: list[BeamNode]
    beam_elements: list[BeamElement]
    concentrated_masses: list[ConcentratedMass]
    rbe3_connections: list[Rbe3Connection]
    modal_rbe3_connections: list[Rbe3Connection] = field(default_factory=list)
    center_of_gravity_xyz: tuple[float, float, float] | None = None
    reference_grid_id: int | None = None
    reference_point_xyz: tuple[float, float, float] | None = None
    reference_section_shell_nids: list[int] = field(default_factory=list)
    body_section_shell_nids: list[int] = field(default_factory=list)
    modal_reference_section_shell_nids: list[int] = field(default_factory=list)
    modal_body_section_shell_nids: list[int] = field(default_factory=list)
    section_shell_ring_map: dict[int, list[int]] = field(default_factory=dict)
    modal_section_shell_ring_map: dict[int, list[int]] = field(default_factory=dict)
    modal_reserved_shared_shell_node_count: int = 0
    rbe3_section_map: dict[int, list[int]] = field(default_factory=dict)
    internal_structure_summary: dict[str, int] = field(default_factory=dict)
    internal_structure_station_rows: list[dict[str, Any]] = field(default_factory=list)
    internal_shell_properties: list[InternalShellProperty] = field(default_factory=list)
    internal_shell_elements: list[InternalShellElement] = field(default_factory=list)
    modal_rbe2_connections: list[Rbe2Connection] = field(default_factory=list)
    fuselage_frame_nodes_by_component: dict[str, list[list[int]]] = field(default_factory=dict)
    fuselage_frame_metadata_by_component: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    fuselage_support_element_ids_by_component: dict[str, list[int]] = field(default_factory=dict)
    internal_node_owner_components: dict[int, list[str]] = field(default_factory=dict)
    internal_element_owner_components: dict[int, list[str]] = field(default_factory=dict)
    wing_box_flange_nodes: dict[int, tuple[str, float]] = field(default_factory=dict)
    longitudinal_box_intersection_ids: list[int] = field(default_factory=list)
    longitudinal_box_surface: Any = None
    beam_shell_connection_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_mass(self) -> float:
        return sum(item.mass for item in self.mass_estimates)


@dataclass
class PreparedSurfaceMesh:
    nodes: list[PreparedNode]
    elements: list[PreparedSurfaceElement]
    components: list[ComponentInfo]
    source_file: str | None = None

    def node_by_ref(self, node_ref: int) -> PreparedNode:
        return self.nodes[node_ref - 1]


@dataclass
class ForceMomentResult:
    reference_point: tuple[float, float, float]
    force: tuple[float, float, float]
    moment: tuple[float, float, float]


@dataclass
class NodalPressureRecord:
    node_ref: int
    structural_nid: int
    aerodynamic_nid: int
    zone_name: str
    pressure: float
    tributary_area: float
    area_vector: tuple[float, float, float]
    raw_pressure: float | None = None
    resolved_pressure: float | None = None
    pressure_coefficient: float | None = None


@dataclass
class PressureMappingResult:
    nodal_pressures: list[NodalPressureRecord]
    direct_result: ForceMomentResult
    mapped_result: ForceMomentResult
    pressure_source: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExternalAeroPressureColumn:
    label: str
    gcj: tuple[int, int]
    values: list[float]
    source_description: str = ""


@dataclass
class ExternalAeroPressureState:
    uxvec_id: int
    matrix_name: str
    angle_deg: float
    angle_rad: float
    values: list[float]
    source_description: str = ""


@dataclass
class PressureLinearizationDiagnostic:
    angle_deg: float
    pressure_rms_error: float
    pressure_max_error: float
    actual_force: tuple[float, float, float]
    predicted_force: tuple[float, float, float]
    actual_moment: tuple[float, float, float]
    predicted_moment: tuple[float, float, float]


@dataclass
class ExternalAeroPressureModel:
    reference_mapping: PressureMappingResult
    columns: list[ExternalAeroPressureColumn] = field(default_factory=list)
    states: list[ExternalAeroPressureState] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    linearization_rows: list[PressureLinearizationDiagnostic] = field(default_factory=list)


@dataclass
class ValidationRow:
    element_ref: int
    zone_name: str
    element_type: str
    area: float
    aspect_ratio: float
    normal_dot: float


@dataclass
class ValidationReport:
    mesh_rows: list[ValidationRow]
    summary: dict[str, Any]
    direct_result: ForceMomentResult
    mapped_result: ForceMomentResult


@dataclass
class BuildResult:
    dataset: TecplotDataset
    prepared_mesh: PreparedSurfaceMesh
    equivalent_beam_model: EquivalentBeamModel | None
    pressure_mapping: PressureMappingResult
    validation: ValidationReport
    output_dir: Path
    generated_files: dict[str, Path]
    structural_dataset: TecplotDataset | None = None
    structural_mesh: PreparedSurfaceMesh | None = None
    aerodynamic_dataset: TecplotDataset | None = None
    aerodynamic_mesh: PreparedSurfaceMesh | None = None
    external_aero_pressure_model: ExternalAeroPressureModel | None = None
    nastran_run: RunResult | None = None  # Filled when run_nastran() executes.
    nastran_runs: dict[str, RunResult] = field(default_factory=dict)
