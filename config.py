from __future__ import annotations

import json
from math import isfinite
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _as_path(path_like: str | Path) -> Path:
    return path_like if isinstance(path_like, Path) else Path(path_like)


def _resolve(base_dir: Path, path_like: str | Path) -> Path:
    path = _as_path(path_like)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _to_xyz(value: list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"Expected a 3-value coordinate, got: {value}")
    return float(value[0]), float(value[1]), float(value[2])


def _normalize_float(value: Any, *, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric. Got: {value!r}") from exc


@dataclass
class MaterialProperties:
    youngs_modulus: float = 70.0e9
    poisson_ratio: float = 0.33
    density: float = 2700.0
    shear_modulus: float | None = None

    def __post_init__(self):
        for name in ('youngs_modulus', 'poisson_ratio', 'density', 'shear_modulus'):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _normalize_float(value, field_name=name))


@dataclass
class ConcentratedMassItem:
    name: str
    mass_kg: float
    xyz: tuple[float, float, float]
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_kg_m2: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


@dataclass
class MassCase:
    target_total_mass_kg: float
    component_nsm_fraction: dict[str, float] = field(default_factory=dict)
    concentrated_mass_items: list[ConcentratedMassItem] = field(default_factory=list)


@dataclass
class ProjectConfig:
    input_dat: str = ""
    input_mesh: str = ""
    input_format: str = "auto"
    analysis_solution: str = ""
    ase_elevator: dict[str, Any] = field(default_factory=dict)
    ase_state_space: dict[str, Any] = field(default_factory=dict)
    ase_ma4_1g_trim: dict[str, Any] = field(default_factory=dict)
    ase_rfa_validation: dict[str, Any] = field(default_factory=dict)
    ase_rfa_refinement: dict[str, Any] = field(default_factory=dict)
    ase_rfa_weighted: dict[str, Any] = field(default_factory=dict)
    ase_elastic_state_space: dict[str, Any] = field(default_factory=dict)
    ase_minimum_state: dict[str, Any] = field(default_factory=dict)
    ase_stability_evaluation: dict[str, Any] = field(default_factory=dict)
    flutter_speed: dict[str, Any] = field(default_factory=dict)
    sol145_current_flutter: dict[str, Any] = field(default_factory=dict)
    stage1_wide_mach_pathfinding: dict[str, Any] = field(default_factory=dict)
    shell_thickness_revision: dict[str, Any] = field(default_factory=dict)
    internal_plate_revision: dict[str, Any] = field(default_factory=dict)
    beam_plate_concept_sol103: dict[str, Any] = field(default_factory=dict)
    skin_flange_connection_revision: dict[str, Any] = field(default_factory=dict)
    current_structure_15km_ase: dict[str, Any] = field(default_factory=dict)
    skin_geometry_low_modes_sol103: dict[str, Any] = field(default_factory=dict)
    skin_bending_regularization_sol103: dict[str, Any] = field(default_factory=dict)
    equivalent_plate_structure: dict[str, Any] = field(default_factory=dict)
    sol144_load_epsilon_limit: float = 1e-6
    structure_stiffness_verification: dict[str, Any] = field(default_factory=dict)
    sol103_shell_wingbox: dict[str, Any] = field(default_factory=dict)
    sol144_shell_wingbox: dict[str, Any] = field(default_factory=dict)
    sol101_shell_wingbox_stiffness: dict[str, Any] = field(default_factory=dict)
    shell_wingbox_stiffness_sensitivity: dict[str, Any] = field(default_factory=dict)
    sol144_cbaero_hybrid: dict[str, Any] = field(default_factory=dict)
    aerodynamic_source: str = "external_pressure"
    structure_input_dat: str = ""
    aero_aoa_cases: list[dict[str, Any]] = field(default_factory=list)
    output_dir: str = ""
    unit_system: str = "SI"
    reference_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    p_inf: float = 0.0
    rho_inf: float = 0.0
    v_inf: float = 0.0
    q_inf: float = 0.5*rho_inf*v_inf*v_inf
    use_cp: bool = False
    pressure_reference_mode: str = "raw"
    structural_grid_id_offset: int = 1
    aero_grid_id_offset: int = 1000001
    structural_element_id_offset: int = 1
    aero_element_id_offset: int = 2000001
    component_pid_map: dict[str, int] = field(default_factory=dict)
    component_cmpid_map: dict[str, int] = field(default_factory=dict)
    component_thickness_map: dict[str, float] = field(default_factory=dict)
    material_properties: MaterialProperties = field(default_factory=MaterialProperties)
    active_mass_case: str = ""
    mass_cases: dict[str, MassCase] = field(default_factory=dict)
    modal_conm2_id_offset: int = 16000001
    modal_min_first_elastic_hz: float = 2.0
    modal_comparison_reference_op2: str = ""
    modal_sensitivity_enabled: bool = False
    modal_sensitivity_fraction: float = 0.2
    case_name: str = ""
    export_csv: bool = True
    spline_enabled: bool = True
    sol101_enabled: bool = True
    sol144_enabled: bool = True
    sol103_enabled: bool = True
    sol145_enabled: bool = False
    flutter: dict[str, Any] = field(default_factory=dict)
    flutter_soft_verification: dict[str, Any] = field(default_factory=dict)
    flutter_benchmark: dict[str, Any] = field(default_factory=dict)
    param_post: int = -1
    sol103_internal_coupling: str = "rigid_section_spider"
    sol103_internal_coupling_card: str = "RBE3"
    sol103_internal_coupling_components: str = "123"
    sol103_boundary_mode: str = "free_free"
    sol103_extract_elastic_only: bool = True
    sol103_eigrl_v1: float = 0.1
    sol103_num_modes: int = 30
    modal_structural_strategy: str = "equivalent_beam"
    support_mode: str = "cg_spc_suport"
    sol144_support_mode: str = "cg_spc_suport"
    pressure_sign: float = -1.0
    mapping_method: str = "area_weighted"
    mapping_balance_tolerance: float = 0.05
    coordinate_scale: float = 100.0
    coordinate_transform: dict[str, str] = field(
        default_factory=lambda: {
            "output_x": "source_x",
            "output_y": "source_y",
            "output_z": "source_z",
        }
    )
    aircraft_axis_map: dict[str, str] = field(
        default_factory=lambda: {
            "longitudinal": "x",
            "lateral": "y",
            "vertical": "z",
        }
    )
    merge_structural_coincident_nodes: bool = True
    structural_triangle_quad_merge_enabled: bool = False
    structural_triangle_quad_merge_min_triangle_aspect: float = 20.0
    structural_triangle_quad_merge_max_quad_aspect: float = 10.0
    structural_triangle_quad_merge_min_improvement: float = 5.0
    structural_triangle_quad_merge_min_quad_angle_deg: float = 0.1
    structural_triangle_quad_merge_max_quad_angle_deg: float = 179.9
    mass_model: str = "beam_conm2"
    print_mass_summary: bool = True
    beam_element_type: str = "CBAR"
    beam_default_segments: int = 6
    beam_min_total_nodes: int = 50
    beam_component_segments: dict[str, int] = field(default_factory=dict)
    beam_component_axis_map: dict[str, str] = field(
        default_factory=lambda: {
            "body": "x",
            "chuiwei": "z",
            "jiyi_ight": "y",
            "jiyi_left": "y",
            "shuiwei_right": "y",
            "shuiwei_left": "y",
        }
    )
    beam_topology: str = "branched_two_segment"
    beam_component_parent_map: dict[str, str] = field(default_factory=dict)
    beam_excluded_components: list[str] = field(default_factory=list)
    beam_component_role_map: dict[str, str] = field(
        default_factory=lambda: {
            "body": "fuselage",
            "chuiwei": "vertical_tail",
            "jiyi_ight": "wing",
            "jiyi_left": "wing",
            "shuiwei_right": "horizontal_tail",
            "shuiwei_left": "horizontal_tail",
        }
    )
    beam_symmetric_component_pairs: list[list[str]] = field(
        default_factory=lambda: [
            ["jiyi_left", "jiyi_ight"],
            ["shuiwei_left", "shuiwei_right"],
        ]
    )
    beam_attach_tolerance: float = 1.0e-6
    beam_grid_id_offset: int = 6000001
    beam_element_id_offset: int = 7000001
    beam_property_id_offset: int = 8000001
    conm2_id_offset: int = 9000001
    rbe3_id_offset: int = 10000001
    internal_structure_enabled: bool = False
    shell_wingbox_generation_enabled: bool = False
    internal_structure_grid_id_offset: int = 11000001
    internal_structure_element_id_offset: int = 12000001
    internal_structure_property_id_offset: int = 13000001
    internal_structure_rbe3_id_offset: int = 14000001
    internal_structure_rbe2_id_offset: int = 15000001
    fuselage_frame_conm2_id_offset: int = 17000001
    internal_structure_skin_connection_count: int = 4
    fuselage_structure_refinement_enabled: bool = False
    modal_nsm_set_id: int = 19001
    wing_spar_chord_fractions: list[float] = field(default_factory=lambda: [0.2, 0.65])
    wing_skeleton_chains: list[list[str]] = field(default_factory=list)
    wing_chain_station_fractions: dict[str, list[float]] = field(
        default_factory=lambda: {
            "fixed": [0.0, 0.5, 1.0],
            "morph": [0.5, 1.0],
        }
    )
    wing_shell_coupling_components: str = "123"
    wing_box_enabled: bool = False
    wing_box_components: list[list[str]] = field(default_factory=list)
    wing_box_station_fractions: list[float] = field(
        default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0]
    )
    wing_box_spar_chord_fractions: list[float] = field(default_factory=lambda: [0.2, 0.65])
    wing_box_chordwise_definition: str = "fraction"
    wing_box_front_edge_inset_ratio: float = 0.10
    wing_box_middle_spar_fraction: float = 0.55
    wing_box_rear_edge_inset_ratio: float = 0.03
    wing_box_min_internal_height: float = 0.05
    surface_box_geometry_method: str = "projected_triangle_intersection"
    surface_box_preserve_boundary_corners: bool = True
    surface_box_boundary_corner_angle_deg: float = 10.0
    surface_box_allow_disconnected_intervals: bool = True
    surface_box_boundary_fit_tolerance_ratio: float = 0.01
    wing_box_primary_station_fractions: dict[str, list[float]] = field(default_factory=dict)
    wing_box_secondary_station_fractions: dict[str, list[float]] = field(default_factory=dict)
    wing_box_spar_web_thickness: float = 0.004
    wing_box_rib_thickness: float = 0.004
    wing_box_middeck_enabled: bool = False
    wing_box_auto_compare_middeck: bool = False
    wing_box_middeck_thickness: float = 0.0025
    wing_box_skin_connection_card: str = "RBE2"
    wing_box_skin_connection_components: str = "123"
    wing_box_skin_support_card: str = "RBE3"
    wing_box_skin_support_components: str = "123"
    wing_box_skin_support_patch_node_count: int = 8
    wing_box_skin_patch_node_count: int = 3
    wing_box_skin_patch_radius_fraction: float = 0.04
    wing_box_tip_inset_fraction: float = 0.02
    wing_box_bulging_limit: float = 0.10
    wing_box_bulging_min_participation_ratio: float = 0.25
    wing_box_rib_chord_divisions: int = 2
    wing_box_rib_height_divisions: int = 2
    wing_box_web_span_divisions: int = 1
    internal_panel_element_type: str = "CTRIA3"
    internal_box_layouts: dict[str, dict[str, Any]] = field(default_factory=dict)
    internal_structure_clearance_ratio: float = 0.0
    internal_structure_min_clearance: float = 0.0
    internal_structure_containment_samples_per_beam: int = 5
    internal_structure_containment_tolerance: float = 0.001
    wing_root_carrythrough_enabled: bool = False
    wing_root_carrythrough_web_thickness: float = 0.004
    wing_root_carrythrough_cap_area: float = 0.008
    fuselage_longitudinal_box_enabled: bool = False
    fuselage_longitudinal_box_thickness: float = 0.004
    fuselage_longitudinal_box_target_edge: float = 0.30
    fuselage_longitudinal_box_stringer_spacing: float = 0.0
    fuselage_aft_bulkhead_enabled: bool = True
    fuselage_aft_bulkhead_comparison_enabled: bool = False
    tail_root_carrythrough_enabled: bool = False
    tail_root_carrythrough_web_thickness: float = 0.004
    tail_root_carrythrough_cap_scale: float = 1.0
    tail_root_carrythrough_cap_scale_candidates: list[float] = field(
        default_factory=lambda: [1.0, 1.5, 2.0]
    )
    tail_root_carrythrough_transverse_divisions: int = 5
    tail_root_carrythrough_frame_connection_count: int = 4
    tail_internal_relative_motion_limit: float = 0.50
    wing_rib_span_fractions: list[float] = field(
        default_factory=lambda: [0.0, 0.12, 0.25, 0.4, 0.58, 0.78, 1.0]
    )
    internal_structure_layouts: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    spline_component_parent_map: dict[str, str] = field(default_factory=dict)
    wing_rib_chord_fractions: list[float] = field(default_factory=lambda: [0.05, 0.2, 0.65, 0.95])
    fuselage_frame_x_fractions: list[float] = field(
        default_factory=lambda: [0.08, 0.18, 0.3, 0.43, 0.56, 0.7, 0.84, 0.94]
    )
    fuselage_longeron_angles_deg: list[float] = field(
        default_factory=lambda: [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    )
    fuselage_bulkhead_x_fractions: list[float] = field(
        default_factory=lambda: [0.17, 0.29, 0.47, 0.71, 0.89]
    )
    fuselage_bulkhead_thickness: float = 0.004
    fuselage_frame_circumferential_divisions: int = 12
    fuselage_bulkhead_circumferential_divisions: int = 12
    fuselage_bulkhead_radial_divisions: int = 1
    fuselage_bulkhead_radial_stiffener_count: int = 0
    fuselage_bulkhead_stiffener_ring_fractions: list[float] = field(default_factory=list)
    fuselage_skin_nsm_retained_fraction: float = 0.20
    fuselage_frame_mass_fraction: float = 0.80
    fuselage_frame_mass_distribution: str = "nearest_frame_sector"
    fuselage_skin_bulging_limit: float = 0.10
    fuselage_skin_bulging_min_participation_ratio: float = 0.50
    fuselage_secondary_frame_midbay_enabled: bool = False
    fuselage_secondary_longeron_count: int = 0
    fuselage_secondary_member_area_ratio: float = 0.40
    fuselage_secondary_member_inertia_ratio: float = 0.25
    fuselage_longeron_skin_support_subdivisions: int = 1
    sol103_first_elastic_frequency_min_hz: float = 2.0
    sol103_global_mode_check_end: int = 12
    wing_spar_cap_calibration_factors: list[float] = field(
        default_factory=lambda: [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    )
    wing_spar_cap_stiffness_factor: float = 1.0
    tail_skeleton_stiffness_factor: float = 1.0
    internal_wing_spar_area: float = 0.008
    internal_wing_spar_i1: float = 2.0e-4
    internal_wing_spar_i2: float = 8.0e-5
    internal_wing_rib_area: float = 0.004
    internal_wing_rib_i1: float = 8.0e-5
    internal_wing_rib_i2: float = 3.0e-5
    internal_fuselage_frame_area: float = 0.006
    internal_fuselage_frame_i1: float = 1.2e-4
    internal_fuselage_frame_i2: float = 6.0e-5
    internal_fuselage_longeron_area: float = 0.005
    internal_fuselage_longeron_i1: float = 8.0e-5
    internal_fuselage_longeron_i2: float = 4.0e-5
    bdf_field_format: str = "small"
    component_name_map: dict[str, str] = field(default_factory=dict)
    min_area: float = 1.0e-12
    expected_normal_direction: str = "outward"
    auto_orient_closed_surfaces: bool = True
    max_open_edge_fraction_for_orientation: float = 0.05
    structural_cp: int = 0
    structural_cd: int = 0
    structural_ps: str = ""
    structural_seid: int = 0
    aerodynamic_cp: int = 0
    default_thickness: float = 0.01
    material_id: int = 1
    pshell_bending_inertia_ratio: float = 1.0
    pshell_transverse_shear_ratio: float = 5.0 / 6.0
    spline_usage: str = "BOTH"
    spline_method: str = "FPS6"
    spline_methvs: str = "VS6"
    spline_vstype: str = "AERO"
    spline_cid: int = 0
    spline_dz: float = 0.0
    spline_dzr: float | None = None
    spline_methcon: str = ""
    spline_ngrid: int | None = None
    spline_eltol: float | None = None
    spline_ncycle: int | None = None
    spline_augwei: float | None = None
    spline_aelist_id_offset: int = 3000001
    section_spline_aelist_id_offset: int = 3100001
    spline_vsurface_aelist_id_offset: int = 3500001
    section_spline_vsurface_aelist_id_offset: int = 3600001
    spline_struct_set_id_offset: int = 4000001
    section_spline_struct_set_id_offset: int = 4100001
    spline_id_offset: int = 5000001
    anglea_derivative_reference_deg: float = 5.0
    aeparm_variables: list[dict[str, Any]] = field(default_factory=list)
    aestat_variables: list[dict[str, Any]] = field(
        default_factory=lambda: [{"id": 5001, "label": "ANGLEA"}]
    )
    aesurf_variables: list[dict[str, Any]] = field(default_factory=list)
    aeparm_id_offset: int = field(default=1, repr=False)
    additional_aeparm_labels: list[str] = field(default_factory=list, repr=False)
    aepress_mach: float = 0.6
    aepress_symxz: str = "ASYMM"
    aepress_symxy: str = "ASYMM"
    aepress_dmij_name: str = "CFDPRS"
    aepress_dmiji_name: str = ""
    external_aero_load_type: str = "pressure"
    uxvec_id: int = 101
    uxvec_use_structured_fields: bool = field(default=False, repr=False)
    uxvec_intercpt_value: float = 1.0
    uxvec_extra_fields: list[dict[str, Any]] = field(
        default_factory=lambda: [{"label": "ANGLEA", "value": 1.0}]
    )
    uxvec_labels: list[str] = field(default_factory=lambda: ["INTERCPT", "ANGLEA"], repr=False)
    uxvec_values: list[float] = field(default_factory=lambda: [1.0, 1.0], repr=False)
    dmij_row_component: int = 3
    dmij_value_mode: str = "cp_per_q"
    trim_id: int = 1
    trim_type: str = "TRIM"
    trim_aeqr: float = 1.0
    spc_id: int = 1
    reference_spc_components: str = "1246"
    body_spc1_components: str = "246"
    sol144_stabilization_spc_components: str = "3"
    reference_suport_components: str = "35"
    sol144_trim_refgrid_components: str = "123456"
    sol144_trim_independent_components: str = "123"
    suport1_id: int = 1
    eigrl_id: int = 1
    eigrl_v1: float = -1.0
    eigrl_nd: int = 12
    trim_variables: list[dict[str, Any]] = field(
        default_factory=lambda: [{"label": "ANGLEA", "value": 0.0}]
    )
    trim_labels: list[str] = field(default_factory=lambda: ["ANGLEA"], repr=False)
    trim_values: list[float] = field(default_factory=lambda: [0.0], repr=False)
    aeconfig_name: str = "RAERO"
    aeuxref_mode: str = "TRIM"
    aeros_acsid: int = 0
    aeros_rcsid: int = 0
    aeros_cref: float | None = None
    aeros_bref: float | None = None
    aeros_sref: float | None = None
    executive_lines_sol101: list[str] = field(default_factory=list)
    executive_lines_sol144: list[str] = field(default_factory=list)
    executive_lines_sol103: list[str] = field(default_factory=list)
    extra_case_control_lines_sol101: list[str] = field(default_factory=list)
    extra_case_control_lines_sol144: list[str] = field(default_factory=list)
    extra_case_control_lines_sol103: list[str] = field(default_factory=list)
    sol144_include_aero_outputs: bool = False
    trim_case_type: str = ""
    trim_angle_of_attack_deg: float | None = None
    sol144_aesmeth: str | None = None
    sol144_aestol: float | None = None
    sol144_aesmaxit: int | None = None
    sol144_iter_parameter_override: bool = False
    trim_acceleration_units: float = 1.0
    caero1_target_chord_length: float = 0.75
    caero1_target_span_length: float = 0.75
    caero1_min_chord_panels: int = 2
    caero1_min_span_panels: int = 2
    caero1_max_chord_panels: int = 16
    caero1_max_span_panels: int = 16
    caero1_geometry_method: str = "projected_triangle_intersection"
    caero_surface_components: list[str] = field(default_factory=list)
    trim_reference_frame: str = 'aircraft'
    caero_mesh_convergence_enabled: bool = False
    caero_refined_target_length: float = 0.50
    caero_convergence_max_levels: int = 4
    caero_convergence_max_boxes: int = 6000
    caero_spline_sampling_length: float = 0.50
    caero1_boundary_simplification_ratio: float = 0.0025
    caero1_boundary_simplification_max_ratio: float = 0.005
    caero1_max_box_aspect_ratio: float = 3.0
    sol103_reference_first_elastic_hz: float = 0.0
    caero1_root_intersection_policy: str = "legacy"
    caero1_min_valid_chord_ratio: float = 0.15
    caero1_preserve_boundary_corners: bool = True
    caero1_boundary_corner_angle_deg: float = 8.0
    caero1_boundary_fit_tolerance_ratio: float = 0.01
    caero2_axial_station_count: int = 25
    caero2_cross_section_method: str = "area_equivalent_radius"
    caero2_geometry_method: str = "segmented_area_equivalent_body"
    caero2_segment_count: int = 3
    caero2_segment_method: str = "radius_slope_breakpoints"
    caero2_min_radius: float = 0.02
    caero2_centerline_fit_tolerance: float = 0.05
    caero2_enabled: bool = True
    fuselage_aerodynamics_enabled: bool = True
    control_surface_aero_extension_enabled: bool = False
    control_surface_extension_study_enabled: bool = False
    control_surface_area_scale: float = 1.0
    control_surface_area_scale_candidates: list[float] = field(
        default_factory=lambda: [1.0, 1.25, 1.5, 1.75, 2.0]
    )
    control_surface_trim_angle_limit_deg: float = 30.0
    control_surface_extension_mode: str = "aft_trailing_edge"
    control_surface_max_spline_extrapolation_ratio: float = 1.0
    caero_spline_type: str = "component_surface_spline"
    trim_control_surface: str = "component_pair"
    aft_elevator: dict[str, Any] = field(default_factory=dict)
    aeros_reference_method: str = "legacy_mesh_extents"
    aeros_reference_origin: str = "global_origin"
    caero_id_offset: int = 21000001
    caero_property_id_offset: int = 22000001
    caero_aelist_id_offset: int = 23000001
    caero_set_id_offset: int = 24000001
    caero_spline_id_offset: int = 25000001
    caero_coord_id_offset: int = 26000001
    caero_aefact_id_offset: int = 27000001
    extra_pressure_comments: list[str] = field(default_factory=list)
    # ── Nastran 运行配置 ──
    nastran_executable: str = "nastran"
    nastran_command_args: list[str] = field(default_factory=list)
    nastran_timeout_seconds: int = 18000  # 5 小时
    nastran_run_mode: str = "snapshot"
    nastran_output_subdir: str = "nastran_run"
    nastran_cleanup_previous_results: bool = False
    # ──────────────────────
    config_path: Path | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], config_path: str | Path | None = None) -> "ProjectConfig":
        payload = dict(data)
        analysis_solution = str(payload.get("analysis_solution", "")).strip().lower()
        if analysis_solution == "skinless_mass_retained_sol103":
            raise ValueError("skinless_mass_retained_sol103 is retired; see docs/project_cleanup.md.")
        # Historical generation configs may include this obsolete settings block.
        payload.pop("skinless_mass_retained_sol103", None)
        if analysis_solution:
            payload["sol101_enabled"] = analysis_solution == "sol101"
            payload["sol103_enabled"] = analysis_solution in {"sol103", "sol103_then_sol144", "sol103_then_sol145", "sol145_soft_verification", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence"}
            payload["sol144_enabled"] = analysis_solution in {"sol144", "sol103_then_sol144"}
            payload["sol145_enabled"] = analysis_solution in {"sol145", "sol103_then_sol145", "sol145_soft_verification", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence"}
        use_structured_uxvec = "uxvec_intercpt_value" in payload or "uxvec_extra_fields" in payload
        if "aeparm_variables" not in payload:
            payload["aeparm_variables"] = [
                {
                    "id": int(payload.get("aeparm_id_offset", 1)) + index,
                    "label": label,
                    "units": "",
                }
                for index, label in enumerate(payload.get("additional_aeparm_labels", []))
            ]
        payload.setdefault("aestat_variables", [{"id": 5001, "label": "ANGLEA"}])
        if "trim_variables" not in payload:
            if "trim_labels" in payload or "trim_values" in payload:
                payload["trim_variables"] = [
                    {"label": label, "value": value}
                    for label, value in zip(payload.get("trim_labels", []), payload.get("trim_values", []))
                ]
            else:
                payload["trim_variables"] = (
                    [{"label": "PITCH", "value": 0.0}, {"label": "URDD5", "value": 0.0}]
                    if payload.get("trim_case_type") == "fixed_alpha_pitch_trim"
                    else [{"label": "ANGLEA", "value": 0.0}]
                )
        if "reference_point" in payload:
            payload["reference_point"] = _to_xyz(payload["reference_point"])
        payload.setdefault("sol144_support_mode", payload.get("support_mode", "cg_spc_suport"))
        material_payload = payload.get("material_properties", {})
        payload["material_properties"] = MaterialProperties(**material_payload)
        mass_cases: dict[str, MassCase] = {}
        for case_name, case_payload in payload.get("mass_cases", {}).items():
            item_payloads = case_payload.get("concentrated_mass_items", [])
            concentrated_items = [
                ConcentratedMassItem(
                    name=str(item["name"]),
                    mass_kg=float(item["mass_kg"]),
                    xyz=_to_xyz(item["xyz"]),
                    offset_xyz=_to_xyz(item.get("offset_xyz", (0.0, 0.0, 0.0))),
                    inertia_kg_m2=tuple(float(value) for value in item.get("inertia_kg_m2", (0.0,) * 6)),
                )
                for item in item_payloads
            ]
            mass_cases[str(case_name)] = MassCase(
                target_total_mass_kg=float(case_payload["target_total_mass_kg"]),
                component_nsm_fraction={
                    str(name): float(value)
                    for name, value in case_payload.get("component_nsm_fraction", {}).items()
                },
                concentrated_mass_items=concentrated_items,
            )
        payload["mass_cases"] = mass_cases
        payload["config_path"] = _as_path(config_path) if config_path is not None else None
        config = cls(**payload)
        config.uxvec_use_structured_fields = use_structured_uxvec
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        config_path = _as_path(path).resolve()
        with config_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return cls.from_dict(data, config_path=config_path)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reference_point"] = list(self.reference_point)
        payload.pop("config_path", None)
        payload.pop("uxvec_use_structured_fields", None)
        payload.pop("aeparm_id_offset", None)
        payload.pop("additional_aeparm_labels", None)
        payload.pop("uxvec_labels", None)
        payload.pop("uxvec_values", None)
        payload.pop("trim_labels", None)
        payload.pop("trim_values", None)
        return payload

    def to_json(self, path: str | Path) -> Path:
        target = _as_path(path)
        with target.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
        return target

    @property
    def base_dir(self) -> Path:
        return self.config_path.parent if self.config_path is not None else Path.cwd()

    @property
    def input_dat_path(self) -> Path:
        return _resolve(self.base_dir, self.input_dat)

    @property
    def input_mesh_path(self) -> Path:
        mesh_input = str(self.input_mesh).strip()
        return _resolve(self.base_dir, mesh_input or self.input_dat)

    @property
    def uses_dual_grid_inputs(self) -> bool:
        return bool(str(self.structure_input_dat).strip() or self.aero_aoa_cases)

    @property
    def structure_input_dat_path(self) -> Path:
        structure_input = str(self.structure_input_dat).strip()
        return _resolve(self.base_dir, structure_input or str(self.input_mesh).strip() or self.input_dat)

    @property
    def aero_aoa_case_paths(self) -> list[tuple[float, Path]]:
        return [
            (float(item["angle_deg"]), _resolve(self.base_dir, item["path"]))
            for item in self.aero_aoa_cases
        ]

    @property
    def aero_reference_input_dat_path(self) -> Path:
        if self.aero_aoa_cases:
            return next(path for angle_deg, path in self.aero_aoa_case_paths if angle_deg == 0.0)
        return self.input_mesh_path

    @property
    def output_dir_path(self) -> Path:
        return _resolve(self.base_dir, self.output_dir)

    @property
    def diagnostics_dir_path(self) -> Path:
        return self.output_dir_path / "results_analysis"

    @property
    def resolved_case_name(self) -> str:
        if self.case_name:
            return self.case_name
        return self.aero_reference_input_dat_path.stem if self.uses_dual_grid_inputs else self.input_mesh_path.stem

    @property
    def resolved_trim_variables(self) -> list[dict[str, Any]]:
        if self.trim_case_type == "fixed_alpha_pitch_trim":
            from math import radians
            return [{"label": "ANGLEA", "value": radians(self.trim_angle_of_attack_deg)},
                    *self.trim_variables]
        return self.trim_variables

    def validate(self) -> None:
        if self.analysis_solution == 'current_structure_15km_ase':
            from Nastran.current_structure_flight import settings
            settings(self)
            return
        if self.analysis_solution == 'skin_geometry_low_modes_sol103':
            from Nastran.skin_geometry_low_modes_sol103 import settings
            settings(self)
            return
        if self.analysis_solution == 'skin_bending_regularization_sol103':
            from Nastran.skin_bending_regularization import settings
            settings(self)
            return
        if self.analysis_solution == 'skin_flange_connection_revision':
            from Nastran.skin_flange_sol103 import settings
            settings(self)
            return
        if self.nastran_run_mode not in {"in_place", "snapshot"}:
            raise ValueError("nastran_run_mode must be either 'in_place' or 'snapshot'.")
        # Fixed case outputs supersede historical timestamp snapshots.
        self.nastran_run_mode = "in_place"
        if not isfinite(self.sol144_load_epsilon_limit) or self.sol144_load_epsilon_limit <= 0:
            raise ValueError('sol144_load_epsilon_limit must be finite and positive.')
        if self.analysis_solution == 'equivalent_plate_structure':
            from Nastran.equivalent_plate_structure import settings
            settings(self)
            return
        if self.analysis_solution == 'beam_plate_concept_sol103':
            from Nastran.beam_plate_concept import settings
            settings(self)
            return
        if self.analysis_solution == 'ase_ma4_1g_rigid_root_diagnostic':
            from Nastran.ase_ma4_1g_rigid_root_diagnostic import settings
            settings(self)
            return
        if self.analysis_solution == 'ase_ma4_1g_pole_repair':
            from Nastran.ase_ma4_1g_pole_repair import settings
            settings(self)
            return
        if self.analysis_solution == 'ase_ma4_1g_trim':
            from Nastran.ase_ma4_1g_trim import settings
            settings(self)
            return
        if self.analysis_solution == 'skinless_mass_retained_sol103':
            raise ValueError("skinless_mass_retained_sol103 is retired; see docs/project_cleanup.md.")
        if self.analysis_solution == 'stage1_wide_mach_pathfinding':
            from Nastran.stage1_wide_mach_pathfinding import settings
            settings(self)
            return
        if self.analysis_solution == 'internal_plate_revision':
            from Nastran.internal_plate_revision import settings
            settings(self)
            return
        if self.analysis_solution == 'shell_thickness_revision':
            from Nastran.shell_thickness_revision import settings
            settings(self)
            return
        if self.analysis_solution == 'sol145_current_flutter':
            from Nastran.current_flutter import settings
            settings(self)
            return
        if self.analysis_solution in {'sol145_flutter_speed', 'sol145_flutter_sensitivity'}:
            from Nastran.flutter_speed import speed_paths
            if not self.output_dir:
                self.output_dir = ('output/MA37_flutter_sensitivity' if self.analysis_solution.endswith('sensitivity')
                                   else 'output/MA37_flutter_speed')
            speed_paths(self)
            return
        if self.analysis_solution == 'ase_stability_evaluation':
            from Nastran.ase_stability import evaluation_paths
            if not self.output_dir:
                self.output_dir = 'output/MA37_ase_stability_evaluation'
            evaluation_paths(self)
            return
        if self.analysis_solution == 'ase_elastic_minimum_state':
            from Nastran.ase_minimum_state import ms_settings
            from Nastran.ase_actuator import actuator_parameters
            from Nastran.rfa_conversion import conversion_settings
            ms_settings(self.ase_minimum_state)
            actuator_parameters(self.ase_elevator)
            conversion_settings(self.ase_rfa_validation)
            if abs(float(self.q_inf)-8971.365) > 1e-6 or not self.output_dir:
                raise ValueError('Minimum-State validation requires q=8971.365 Pa and isolated output.')
            if not self.ase_elevator.get('coupling_result_dir'):
                raise ValueError('Frozen ASE evidence is required.')
            return
        if self.analysis_solution == 'ase_elastic_state_space':
            from Nastran.ase_elastic import elastic_settings
            from Nastran.ase_actuator import actuator_parameters
            from Nastran.rfa_conversion import conversion_settings
            elastic_settings(self.ase_elastic_state_space)
            actuator_parameters(self.ase_elevator)
            conversion_settings(self.ase_rfa_validation)
            if abs(float(self.q_inf)-8971.365) > 1e-6 or not self.output_dir:
                raise ValueError('Elastic ASE validation requires q=8971.365 Pa and isolated output.')
            if not self.ase_elevator.get('coupling_result_dir'):
                raise ValueError('Frozen ASE evidence is required.')
            return
        if self.analysis_solution == 'ase_native_low_k_validation':
            if not self.output_dir or not self.ase_elevator.get('coupling_result_dir'):
                raise ValueError('Low-k audit requires frozen evidence and an isolated output directory.')
            if self.nastran_run_mode != 'in_place' or abs(float(self.q_inf)-8971.365) > 1e-6:
                raise ValueError('Low-k audit uses the fixed ASE flight state and in-place results.')
            from Nastran.rfa_conversion import conversion_settings
            conversion_settings(self.ase_rfa_validation)
            return
        if self.analysis_solution in {'ase_elevator_coupling', 'ase_elevator_actuator', 'ase_longitudinal_feedback', 'ase_single_point_validation', 'ase_state_space', 'ase_rfa_validation', 'ase_rfa_refinement', 'ase_rfa_weighted_validation'}:
            if not self.output_dir or not all(self.ase_elevator.get(k) for k in ('sol144_deck', 'sol145_deck')):
                raise ValueError('ASE coupling requires output_dir and frozen SOL144/SOL145 decks.')
            if self.nastran_run_mode != 'in_place':
                raise ValueError('ASE coupling uses fixed in-place result names.')
            if abs(float(self.q_inf) - 8971.365) > 1e-6:
                raise ValueError('ASE coupling is restricted to q=8971.365 Pa.')
            if self.analysis_solution in {'ase_elevator_actuator', 'ase_longitudinal_feedback', 'ase_single_point_validation', 'ase_state_space', 'ase_rfa_validation', 'ase_rfa_refinement', 'ase_rfa_weighted_validation'}:
                from Nastran.ase_actuator import actuator_parameters
                actuator_parameters(self.ase_elevator)
                if not self.ase_elevator.get('coupling_result_dir'):
                    raise ValueError('Actuator verification requires accepted stage2 results.')
                if self.analysis_solution in {'ase_longitudinal_feedback', 'ase_single_point_validation', 'ase_state_space', 'ase_rfa_validation', 'ase_rfa_refinement', 'ase_rfa_weighted_validation'}:
                    from Nastran.ase_feedback import feedback_parameters
                    feedback_parameters(self.ase_elevator)
            if self.analysis_solution == 'ase_state_space':
                from Nastran.roger_rfa import settings_from_dict
                settings_from_dict(self.ase_state_space)
                if not self.ase_elevator.get('actuator_parameter_source'):
                    raise ValueError('State-space models require actuator_parameter_source.')
            if self.analysis_solution in {'ase_rfa_validation', 'ase_rfa_refinement', 'ase_rfa_weighted_validation'}:
                from Nastran.rfa_conversion import conversion_settings
                conversion_settings(self.ase_rfa_validation)
            if self.analysis_solution == 'ase_rfa_refinement':
                from Nastran.ase_rfa_refinement import refinement_settings
                refinement_settings(self.ase_rfa_refinement)
            if self.analysis_solution == 'ase_rfa_weighted_validation':
                from Nastran.weighted_roger import weighted_settings
                weighted_settings(self.ase_rfa_weighted)
            return
        if self.analysis_solution == 'sol145_benchmark':
            if not self.output_dir or not self.flutter_benchmark.get('reference_deck'):
                raise ValueError('Benchmark requires output_dir and flutter_benchmark.reference_deck.')
            if self.nastran_run_mode != 'in_place':
                raise ValueError('Benchmark uses fixed in-place result names.')
            return
        for name in ('fuselage_longitudinal_box_thickness', 'fuselage_longitudinal_box_target_edge'):
            value = _normalize_float(getattr(self, name), field_name=name)
            if not value > 0:
                raise ValueError(f'{name} must be positive.')
            setattr(self, name, value)
        self.fuselage_longitudinal_box_stringer_spacing = float(self.fuselage_longitudinal_box_stringer_spacing)
        if not isfinite(self.fuselage_longitudinal_box_stringer_spacing) or self.fuselage_longitudinal_box_stringer_spacing < 0:
            raise ValueError('fuselage_longitudinal_box_stringer_spacing must be finite and nonnegative.')
        if self.fuselage_longitudinal_box_enabled and not self.wing_root_carrythrough_enabled:
            raise ValueError('fuselage_longitudinal_box_enabled requires wing_root_carrythrough_enabled.')
        if self.fuselage_aft_bulkhead_comparison_enabled and not self.fuselage_longitudinal_box_enabled:
            raise ValueError('Aft bulkhead comparison requires the longitudinal fuselage box.')
        if not str(self.input_mesh).strip() and not str(self.input_dat).strip():
            raise ValueError("input_mesh or input_dat must be provided.")
        self.input_format = str(self.input_format).strip().lower() or "auto"
        if self.input_format not in {"auto", "tecplot_dat", "fluent_ascii_case", "cbaero_fem", "cbaero_msh"}:
            raise ValueError(
                "input_format must be 'auto', 'tecplot_dat', 'fluent_ascii_case', 'cbaero_fem' or 'cbaero_msh'."
            )
        if not str(self.output_dir).strip():
            raise ValueError("output_dir must be provided.")
        self.analysis_solution = str(self.analysis_solution).strip().lower()
        if self.analysis_solution not in {"", "sol101", "sol103", "sol144", "sol145", "sol103_then_sol144", "sol103_then_sol145", "sol145_soft_verification", "sol145_benchmark", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence", "structural_stiffness_verification", "sol103_shell_wingbox", "sol144_shell_wingbox", "sol101_shell_wingbox_stiffness", "shell_wingbox_stiffness_sensitivity", "sol144_cbaero_hybrid"}:
            raise ValueError("Unsupported analysis_solution.")
        if self.sol145_enabled:
            from Nastran.flutter import FlutterSettings
            FlutterSettings.from_dict(self.flutter)
            if self.aerodynamic_source != 'caero_dlm' or self.modal_structural_strategy != 'shell_internal_skeleton':
                raise ValueError('SOL145 requires CAERO/DLM and shell_internal_skeleton.')
            if self.sol103_boundary_mode != 'free_free' or self.sol103_extract_elastic_only:
                raise ValueError('SOL145 requires all six free-free rigid modes.')
            if self.caero2_enabled or self.fuselage_aerodynamics_enabled:
                raise ValueError('This SOL145 path intentionally omits fuselage aerodynamics.')
            if self.analysis_solution == 'sol145_soft_verification':
                from Nastran.flutter_verification import validate_soft_settings
                validate_soft_settings(self)
        self.caero_surface_components = [str(name).strip().lower() for name in self.caero_surface_components]
        if self.trim_reference_frame not in {'aircraft', 'naca'}:
            raise ValueError('trim_reference_frame must be aircraft or naca.')
        if len(self.caero_surface_components) != len(set(self.caero_surface_components)):
            raise ValueError('caero_surface_components must be unique.')
        self.caero_refined_target_length = float(self.caero_refined_target_length)
        self.sol103_reference_first_elastic_hz = float(self.sol103_reference_first_elastic_hz)
        if not isfinite(self.caero_refined_target_length) or self.caero_refined_target_length <= 0:
            raise ValueError('caero_refined_target_length must be finite and positive.')
        if not isfinite(self.sol103_reference_first_elastic_hz) or self.sol103_reference_first_elastic_hz < 0:
            raise ValueError('sol103_reference_first_elastic_hz must be finite and nonnegative.')
        self.aerodynamic_source = str(self.aerodynamic_source).strip().lower()
        if self.aerodynamic_source not in {"external_pressure", "caero_dlm"}:
            raise ValueError("aerodynamic_source must be 'external_pressure' or 'caero_dlm'.")
        self.trim_case_type = str(self.trim_case_type).strip().lower()
        if self.trim_case_type not in {"", "symmetric_level_flight_1g", "fixed_alpha_pitch_trim"}:
            raise ValueError("Unsupported trim_case_type.")
        if self.trim_angle_of_attack_deg is not None:
            self.trim_angle_of_attack_deg = _normalize_float(
                self.trim_angle_of_attack_deg, field_name="trim_angle_of_attack_deg")
            if not isfinite(self.trim_angle_of_attack_deg):
                raise ValueError("trim_angle_of_attack_deg must be finite.")
        if self.trim_case_type == "fixed_alpha_pitch_trim":
            if self.trim_angle_of_attack_deg is None:
                raise ValueError("Fixed-alpha trim requires trim_angle_of_attack_deg.")
            if self.aerodynamic_source != "caero_dlm" or self.trim_reference_frame != "naca":
                raise ValueError("Fixed-alpha trim requires CAERO and the NACA reference frame.")
        if self.sol144_aesmeth is not None:
            self.sol144_aesmeth = str(self.sol144_aesmeth).strip().upper()
            if self.sol144_aesmeth not in {"SELECT", "AUTO", "ITER", "DIRECT", "RITZ", "MODAL"}:
                raise ValueError("Unsupported sol144_aesmeth.")
        if self.sol144_aestol is not None:
            self.sol144_aestol = _normalize_float(self.sol144_aestol, field_name="sol144_aestol")
            if not isfinite(self.sol144_aestol) or self.sol144_aestol <= 0:
                raise ValueError("sol144_aestol must be positive.")
        if self.sol144_aesmaxit is not None:
            value = _normalize_float(self.sol144_aesmaxit, field_name="sol144_aesmaxit")
            if not isfinite(value) or value < 1 or value != int(value):
                raise ValueError("sol144_aesmaxit must be a positive integer.")
            self.sol144_aesmaxit = int(value)
        if self.sol144_iter_parameter_override and (
                self.sol144_aesmeth != 'ITER' or self.sol144_aestol is None
                or self.sol144_aesmaxit is None):
            raise ValueError('ITER parameter override requires ITER, AESTOL and AESMAXIT.')
        self.trim_acceleration_units = _normalize_float(
            self.trim_acceleration_units,
            field_name="trim_acceleration_units",
        )
        if self.trim_acceleration_units <= 0.0:
            raise ValueError("trim_acceleration_units must be positive.")
        if self.trim_case_type == "fixed_alpha_pitch_trim" and abs(
                self.trim_acceleration_units - 1.0 / 9.80665) > 1e-12:
            raise ValueError("Fixed-alpha load-factor reporting requires AUNITS=1/9.80665.")
        for field_name in ("caero1_target_chord_length", "caero1_target_span_length"):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if value <= 0.0:
                raise ValueError(f"{field_name} must be positive.")
            setattr(self, field_name, value)
        for minimum_name, maximum_name in (
            ("caero1_min_chord_panels", "caero1_max_chord_panels"),
            ("caero1_min_span_panels", "caero1_max_span_panels"),
        ):
            minimum = int(getattr(self, minimum_name))
            maximum = int(getattr(self, maximum_name))
            if minimum <= 0 or maximum < minimum:
                raise ValueError(f"{minimum_name}/{maximum_name} define an invalid panel range.")
            setattr(self, minimum_name, minimum)
            setattr(self, maximum_name, maximum)
        for name in ('caero_convergence_max_levels', 'caero_convergence_max_boxes'):
            value = getattr(self, name)
            if int(value) != value or value < (3 if name.endswith('levels') else 1):
                raise ValueError(f'{name} must be a positive integer (at least 3 levels).')
            setattr(self, name, int(value))
        for name in ('caero_spline_sampling_length', 'caero1_boundary_simplification_ratio',
                     'caero1_boundary_simplification_max_ratio', 'caero1_max_box_aspect_ratio'):
            value = _normalize_float(getattr(self, name), field_name=name)
            if value <= 0.0:
                raise ValueError(f'{name} must be positive.')
            setattr(self, name, value)
        if self.caero1_boundary_simplification_ratio > self.caero1_boundary_simplification_max_ratio:
            raise ValueError('CAERO boundary simplification ratios are out of order.')
        if self.caero1_boundary_simplification_max_ratio > .005:
            raise ValueError('CAERO boundary simplification must not exceed 0.5% of mean chord.')
        if self.caero_convergence_max_levels > 4:
            raise ValueError('CAERO convergence is limited to four levels.')
        if not 1.0 <= self.caero1_max_box_aspect_ratio <= 3.0:
            raise ValueError('CAERO box aspect ratio must be between one and three.')
        self.caero2_axial_station_count = int(self.caero2_axial_station_count)
        if self.caero2_axial_station_count < 3:
            raise ValueError("caero2_axial_station_count must be at least 3.")
        self.caero2_cross_section_method = str(self.caero2_cross_section_method).strip().lower()
        if self.caero2_cross_section_method != "area_equivalent_radius":
            raise ValueError("Only caero2_cross_section_method='area_equivalent_radius' is supported.")
        self.caero1_geometry_method = str(self.caero1_geometry_method).strip().lower()
        if self.caero1_geometry_method not in {"projected_triangle_intersection", "projected_zone_boundary"}:
            raise ValueError(
                "caero1_geometry_method must be 'projected_triangle_intersection' or "
                "'projected_zone_boundary'."
            )
        self.caero1_root_intersection_policy = str(self.caero1_root_intersection_policy).strip().lower()
        if self.caero1_root_intersection_policy not in {"legacy", "exposed_planform"}:
            raise ValueError(
                "caero1_root_intersection_policy must be 'legacy' or 'exposed_planform'."
            )
        self.caero1_min_valid_chord_ratio = _normalize_float(
            self.caero1_min_valid_chord_ratio,
            field_name="caero1_min_valid_chord_ratio",
        )
        if not 0.0 < self.caero1_min_valid_chord_ratio < 1.0:
            raise ValueError("caero1_min_valid_chord_ratio must be in (0, 1).")
        self.caero1_boundary_corner_angle_deg = _normalize_float(
            self.caero1_boundary_corner_angle_deg,
            field_name="caero1_boundary_corner_angle_deg",
        )
        self.caero1_boundary_fit_tolerance_ratio = _normalize_float(
            self.caero1_boundary_fit_tolerance_ratio,
            field_name="caero1_boundary_fit_tolerance_ratio",
        )
        if self.caero1_boundary_corner_angle_deg <= 0.0:
            raise ValueError("caero1_boundary_corner_angle_deg must be positive.")
        if not 0.0 < self.caero1_boundary_fit_tolerance_ratio <= 0.1:
            raise ValueError("caero1_boundary_fit_tolerance_ratio must be in (0, 0.1].")
        self.caero2_geometry_method = str(self.caero2_geometry_method).strip().lower()
        if self.caero2_geometry_method != "segmented_area_equivalent_body":
            raise ValueError("Only caero2_geometry_method='segmented_area_equivalent_body' is supported.")
        self.caero2_segment_count = int(self.caero2_segment_count)
        if self.caero2_segment_count < 1:
            raise ValueError("caero2_segment_count must be positive.")
        self.caero2_segment_method = str(self.caero2_segment_method).strip().lower()
        if self.caero2_segment_method != "radius_slope_breakpoints":
            raise ValueError("Only caero2_segment_method='radius_slope_breakpoints' is supported.")
        self.caero2_min_radius = _normalize_float(
            self.caero2_min_radius, field_name="caero2_min_radius"
        )
        self.caero2_centerline_fit_tolerance = _normalize_float(
            self.caero2_centerline_fit_tolerance,
            field_name="caero2_centerline_fit_tolerance",
        )
        if self.caero2_min_radius <= 0.0 or self.caero2_centerline_fit_tolerance <= 0.0:
            raise ValueError("CAERO2 minimum radius and centerline tolerance must be positive.")
        if self.caero2_enabled != self.fuselage_aerodynamics_enabled:
            raise ValueError(
                "caero2_enabled and fuselage_aerodynamics_enabled must have the same value."
            )
        self.control_surface_area_scale = _normalize_float(
            self.control_surface_area_scale,
            field_name="control_surface_area_scale",
        )
        self.control_surface_area_scale_candidates = sorted({
            _normalize_float(value, field_name="control_surface_area_scale_candidates")
            for value in self.control_surface_area_scale_candidates
        })
        if self.control_surface_area_scale < 1.0:
            raise ValueError("control_surface_area_scale must be at least 1.0.")
        if not self.control_surface_area_scale_candidates or self.control_surface_area_scale_candidates[0] < 1.0:
            raise ValueError("control_surface_area_scale_candidates must contain values of at least 1.0.")
        self.control_surface_trim_angle_limit_deg = _normalize_float(
            self.control_surface_trim_angle_limit_deg,
            field_name="control_surface_trim_angle_limit_deg",
        )
        self.control_surface_extension_mode = str(self.control_surface_extension_mode).strip().lower()
        if self.control_surface_extension_mode != "aft_trailing_edge":
            raise ValueError("Only control_surface_extension_mode='aft_trailing_edge' is supported.")
        self.control_surface_max_spline_extrapolation_ratio = _normalize_float(
            self.control_surface_max_spline_extrapolation_ratio,
            field_name="control_surface_max_spline_extrapolation_ratio",
        )
        if self.control_surface_trim_angle_limit_deg <= 0.0:
            raise ValueError("control_surface_trim_angle_limit_deg must be positive.")
        if self.control_surface_max_spline_extrapolation_ratio < 0.0:
            raise ValueError("control_surface_max_spline_extrapolation_ratio must be non-negative.")
        self.caero_spline_type = str(self.caero_spline_type).strip().lower()
        if self.caero_spline_type != "component_surface_spline":
            raise ValueError("Only caero_spline_type='component_surface_spline' is supported.")
        self.trim_control_surface = str(self.trim_control_surface).strip().lower()
        if self.trim_control_surface not in {"component_pair", "aft_elevator", "single_component"}:
            raise ValueError("trim_control_surface must be 'component_pair' or 'aft_elevator'.")
        self.aeros_reference_method = str(self.aeros_reference_method).strip().lower()
        if self.aeros_reference_method not in {"legacy_mesh_extents", "main_wing_planform"}:
            raise ValueError(
                "aeros_reference_method must be 'legacy_mesh_extents' or 'main_wing_planform'."
            )
        self.aeros_reference_origin = str(self.aeros_reference_origin).strip().lower()
        if self.aeros_reference_origin not in {"global_origin", "structural_cg"}:
            raise ValueError("aeros_reference_origin must be 'global_origin' or 'structural_cg'.")
        if self.trim_control_surface == "aft_elevator":
            required = {
                "enabled", "label", "chord", "span", "longitudinal_placement",
                "leading_edge_x", "center_y", "z_definition", "structural_coupling",
                "target_chord_length", "target_span_length",
            }
            missing = required.difference(self.aft_elevator)
            if missing:
                raise ValueError(f"aft_elevator is missing required fields: {sorted(missing)}")
            if not bool(self.aft_elevator["enabled"]):
                raise ValueError("aft_elevator.enabled must be true when trim_control_surface='aft_elevator'.")
            for name in ("chord", "span", "target_chord_length", "target_span_length"):
                value = _normalize_float(self.aft_elevator[name], field_name=f"aft_elevator.{name}")
                if value <= 0.0:
                    raise ValueError(f"aft_elevator.{name} must be positive.")
                self.aft_elevator[name] = value
            self.aft_elevator["center_y"] = _normalize_float(
                self.aft_elevator["center_y"], field_name="aft_elevator.center_y"
            )
            if str(self.aft_elevator["longitudinal_placement"]).strip().lower() != "aft_of_fuselage":
                raise ValueError("Only aft_elevator.longitudinal_placement='aft_of_fuselage' is supported.")
            if str(self.aft_elevator["leading_edge_x"]).strip().lower() != "fuselage_aft_end":
                raise ValueError("Only aft_elevator.leading_edge_x='fuselage_aft_end' is supported.")
            if str(self.aft_elevator["z_definition"]).strip().lower() != "tail_root_mean_plane":
                raise ValueError("Only aft_elevator.z_definition='tail_root_mean_plane' is supported.")
            if str(self.aft_elevator["structural_coupling"]).strip().lower() != "existing_aft_structure":
                raise ValueError(
                    "Only aft_elevator.structural_coupling='existing_aft_structure' is supported."
                )
        self.structure_input_dat = str(self.structure_input_dat).strip()
        if self.uses_dual_grid_inputs and (not self.structure_input_dat or not self.aero_aoa_cases):
            raise ValueError(
                "Dual-grid input mode requires both structure_input_dat and aero_aoa_cases."
            )
        normalized_aoa_cases: list[dict[str, Any]] = []
        seen_aoa_angles: set[float] = set()
        for index, item in enumerate(self.aero_aoa_cases):
            if not isinstance(item, dict):
                raise ValueError("aero_aoa_cases entries must be objects with angle_deg and path.")
            if "angle_deg" not in item or "path" not in item:
                raise ValueError("Each aero_aoa_cases entry must define angle_deg and path.")
            angle_deg = _normalize_float(item["angle_deg"], field_name=f"aero_aoa_cases[{index}].angle_deg")
            path = str(item["path"]).strip()
            if not path:
                raise ValueError(f"aero_aoa_cases[{index}].path must be non-empty.")
            if angle_deg in seen_aoa_angles:
                raise ValueError(f"Duplicate aero_aoa_cases angle_deg detected: {angle_deg}")
            seen_aoa_angles.add(angle_deg)
            normalized_aoa_cases.append({"angle_deg": angle_deg, "path": path})
        normalized_aoa_cases.sort(key=lambda item: item["angle_deg"])
        self.aero_aoa_cases = normalized_aoa_cases
        self.anglea_derivative_reference_deg = _normalize_float(
            self.anglea_derivative_reference_deg,
            field_name="anglea_derivative_reference_deg",
        )
        if self.anglea_derivative_reference_deg <= 0.0:
            raise ValueError("anglea_derivative_reference_deg must be positive.")
        if self.aero_aoa_cases:
            available_angles = {item["angle_deg"] for item in self.aero_aoa_cases}
            if 0.0 not in available_angles:
                raise ValueError("aero_aoa_cases must contain a 0.0-degree reference case.")
            if self.anglea_derivative_reference_deg not in available_angles:
                raise ValueError(
                    "aero_aoa_cases must contain the anglea_derivative_reference_deg case."
                )
        if self.use_cp and self.q_inf == 0.0:
            raise ValueError("q_inf must be non-zero when use_cp is true.")
        self.pressure_reference_mode = str(self.pressure_reference_mode).strip().lower()
        if self.pressure_reference_mode not in {"raw", "absolute_minus_pinf"}:
            raise ValueError("pressure_reference_mode must be either 'raw' or 'absolute_minus_pinf'.")
        if self.dmij_value_mode.lower() == "cp_per_q" and self.q_inf == 0.0:
            raise ValueError("q_inf must be non-zero when dmij_value_mode is 'cp_per_q'.")
        if self.mapping_method.lower() != "area_weighted":
            raise ValueError(f"Unsupported mapping_method: {self.mapping_method}")
        self.mapping_balance_tolerance = _normalize_float(
            self.mapping_balance_tolerance,
            field_name="mapping_balance_tolerance",
        )
        if self.mapping_balance_tolerance <= 0.0:
            raise ValueError("mapping_balance_tolerance must be positive.")
        self.param_post = int(self.param_post)
        if self.coordinate_scale <= 0.0:
            raise ValueError("coordinate_scale must be positive.")
        self.pshell_bending_inertia_ratio = _normalize_float(
            self.pshell_bending_inertia_ratio,
            field_name="pshell_bending_inertia_ratio",
        )
        self.pshell_transverse_shear_ratio = _normalize_float(
            self.pshell_transverse_shear_ratio,
            field_name="pshell_transverse_shear_ratio",
        )
        if self.pshell_bending_inertia_ratio <= 0.0:
            raise ValueError("pshell_bending_inertia_ratio must be positive.")
        if self.pshell_transverse_shear_ratio <= 0.0:
            raise ValueError("pshell_transverse_shear_ratio must be positive.")
        self.structural_triangle_quad_merge_enabled = bool(self.structural_triangle_quad_merge_enabled)
        self.structural_triangle_quad_merge_min_triangle_aspect = _normalize_float(
            self.structural_triangle_quad_merge_min_triangle_aspect,
            field_name="structural_triangle_quad_merge_min_triangle_aspect",
        )
        self.structural_triangle_quad_merge_max_quad_aspect = _normalize_float(
            self.structural_triangle_quad_merge_max_quad_aspect,
            field_name="structural_triangle_quad_merge_max_quad_aspect",
        )
        self.structural_triangle_quad_merge_min_improvement = _normalize_float(
            self.structural_triangle_quad_merge_min_improvement,
            field_name="structural_triangle_quad_merge_min_improvement",
        )
        self.structural_triangle_quad_merge_min_quad_angle_deg = _normalize_float(
            self.structural_triangle_quad_merge_min_quad_angle_deg,
            field_name="structural_triangle_quad_merge_min_quad_angle_deg",
        )
        self.structural_triangle_quad_merge_max_quad_angle_deg = _normalize_float(
            self.structural_triangle_quad_merge_max_quad_angle_deg,
            field_name="structural_triangle_quad_merge_max_quad_angle_deg",
        )
        if self.structural_triangle_quad_merge_min_triangle_aspect <= 0.0:
            raise ValueError("structural_triangle_quad_merge_min_triangle_aspect must be positive.")
        if self.structural_triangle_quad_merge_max_quad_aspect <= 0.0:
            raise ValueError("structural_triangle_quad_merge_max_quad_aspect must be positive.")
        if self.structural_triangle_quad_merge_min_improvement < 0.0:
            raise ValueError("structural_triangle_quad_merge_min_improvement must be non-negative.")
        if not 0.0 < self.structural_triangle_quad_merge_min_quad_angle_deg < 180.0:
            raise ValueError("structural_triangle_quad_merge_min_quad_angle_deg must be between 0 and 180.")
        if not 0.0 < self.structural_triangle_quad_merge_max_quad_angle_deg < 180.0:
            raise ValueError("structural_triangle_quad_merge_max_quad_angle_deg must be between 0 and 180.")
        if self.structural_triangle_quad_merge_min_quad_angle_deg >= self.structural_triangle_quad_merge_max_quad_angle_deg:
            raise ValueError(
                "structural_triangle_quad_merge_min_quad_angle_deg must be less than "
                "structural_triangle_quad_merge_max_quad_angle_deg."
            )
        if self.mass_model.lower() not in {"beam_conm2", "shell"}:
            raise ValueError("mass_model must be either 'beam_conm2' or 'shell'.")
        self.active_mass_case = str(self.active_mass_case).strip()
        if self.active_mass_case and self.active_mass_case not in self.mass_cases:
            raise ValueError(f"active_mass_case {self.active_mass_case!r} is not defined in mass_cases.")
        for case_name, mass_case in self.mass_cases.items():
            if mass_case.target_total_mass_kg <= 0.0:
                raise ValueError(f"mass_cases[{case_name!r}].target_total_mass_kg must be positive.")
            if any(value < 0.0 for value in mass_case.component_nsm_fraction.values()):
                raise ValueError(f"mass_cases[{case_name!r}].component_nsm_fraction values must be non-negative.")
            fraction_sum = sum(mass_case.component_nsm_fraction.values())
            if abs(fraction_sum - 1.0) > 1.0e-9:
                raise ValueError(
                    f"mass_cases[{case_name!r}].component_nsm_fraction must sum to 1.0; got {fraction_sum:.12g}."
                )
            names: set[str] = set()
            for item in mass_case.concentrated_mass_items:
                if not item.name.strip() or item.name in names:
                    raise ValueError(f"mass_cases[{case_name!r}] concentrated mass names must be unique and non-empty.")
                names.add(item.name)
                if item.mass_kg <= 0.0:
                    raise ValueError(f"Concentrated mass {item.name!r} must have positive mass_kg.")
                if len(item.inertia_kg_m2) != 6 or any(value < 0.0 for value in (item.inertia_kg_m2[0], item.inertia_kg_m2[2], item.inertia_kg_m2[5])):
                    raise ValueError(f"Concentrated mass {item.name!r} must define six inertia values with non-negative diagonal terms.")
        if self.modal_conm2_id_offset <= 0:
            raise ValueError("modal_conm2_id_offset must be positive.")
        if self.modal_min_first_elastic_hz <= 0.0:
            raise ValueError("modal_min_first_elastic_hz must be positive.")
        if not 0.0 < self.modal_sensitivity_fraction < 1.0:
            raise ValueError("modal_sensitivity_fraction must be between 0 and 1.")
        if self.beam_element_type.upper() not in {"CBAR", "CBEAM"}:
            raise ValueError("beam_element_type must be either 'CBAR' or 'CBEAM'.")
        if self.beam_default_segments < 1:
            raise ValueError("beam_default_segments must be >= 1.")
        self.beam_min_total_nodes = int(self.beam_min_total_nodes)
        if self.beam_min_total_nodes < 1:
            raise ValueError("beam_min_total_nodes must be >= 1.")
        normalized_segments: dict[str, int] = {}
        for component_name, segment_count in self.beam_component_segments.items():
            normalized_name = str(component_name).strip()
            normalized_count = int(segment_count)
            if not normalized_name or normalized_count < 1:
                raise ValueError("beam_component_segments values must be positive integers.")
            normalized_segments[normalized_name] = normalized_count
        self.beam_component_segments = normalized_segments
        if self.beam_topology.lower() not in {
            "component_chain",
            "branched_two_segment",
            "branched_component_chain",
        }:
            raise ValueError(
                "beam_topology must be 'component_chain', 'branched_two_segment' or "
                "'branched_component_chain'."
            )
        required_aircraft_axes = {"longitudinal", "lateral", "vertical"}
        if set(self.aircraft_axis_map) != required_aircraft_axes:
            raise ValueError(
                "aircraft_axis_map must define exactly longitudinal, lateral and vertical axes."
            )
        normalized_aircraft_axes = {
            key: str(value).strip().lower()
            for key, value in self.aircraft_axis_map.items()
        }
        if set(normalized_aircraft_axes.values()) != {"x", "y", "z"}:
            raise ValueError("aircraft_axis_map must be a one-to-one mapping of x, y and z.")
        self.aircraft_axis_map = normalized_aircraft_axes
        required_transform_keys = {"output_x", "output_y", "output_z"}
        if set(self.coordinate_transform) != required_transform_keys:
            raise ValueError(
                "coordinate_transform must define exactly output_x, output_y and output_z."
            )
        normalized_transform = {
            key: str(value).strip().lower()
            for key, value in self.coordinate_transform.items()
        }
        if set(normalized_transform.values()) != {"source_x", "source_y", "source_z"}:
            raise ValueError(
                "coordinate_transform must be a one-to-one mapping of source_x, source_y and source_z."
            )
        self.coordinate_transform = normalized_transform
        for component_name, axis in self.beam_component_axis_map.items():
            if str(axis).lower() not in {"x", "y", "z"}:
                raise ValueError(
                    f"beam_component_axis_map[{component_name!r}] must be one of x, y or z."
                )
        allowed_roles = {
            "fuselage",
            "wing",
            "control_surface",
            "horizontal_tail",
            "vertical_tail",
            "generic",
        }
        for component_name, role in self.beam_component_role_map.items():
            if str(role).lower() not in allowed_roles:
                raise ValueError(
                    f"beam_component_role_map[{component_name!r}] must be one of "
                    "fuselage, wing, control_surface, horizontal_tail, vertical_tail or generic."
                )
        if self.beam_attach_tolerance <= 0.0:
            raise ValueError("beam_attach_tolerance must be positive.")
        normalized_parent_map: dict[str, str] = {}
        for child, parent in self.beam_component_parent_map.items():
            child_name = str(child).strip()
            parent_name = str(parent).strip()
            if not child_name or not parent_name or child_name == parent_name:
                raise ValueError("beam_component_parent_map entries must map two different non-empty names.")
            normalized_parent_map[child_name] = parent_name
        self.beam_component_parent_map = normalized_parent_map
        self.beam_excluded_components = list(
            dict.fromkeys(str(name).strip() for name in self.beam_excluded_components if str(name).strip())
        )
        normalized_spline_parent_map: dict[str, str] = {}
        for child, parent in self.spline_component_parent_map.items():
            child_name = str(child).strip()
            parent_name = str(parent).strip()
            if not child_name or not parent_name or child_name == parent_name:
                raise ValueError("spline_component_parent_map entries must map two different non-empty names.")
            normalized_spline_parent_map[child_name] = parent_name
        self.spline_component_parent_map = normalized_spline_parent_map
        self.internal_structure_enabled = bool(self.internal_structure_enabled)
        self.shell_wingbox_generation_enabled = bool(self.shell_wingbox_generation_enabled)
        if self.shell_wingbox_generation_enabled and (
                not self.internal_structure_enabled or not self.wing_box_enabled
                or self.structural_triangle_quad_merge_enabled):
            raise ValueError('Nominal shell wing-box generation requires internal structure, wing boxes and triangular skin.')
        self.internal_structure_skin_connection_count = int(self.internal_structure_skin_connection_count)
        if self.internal_structure_skin_connection_count < 3:
            raise ValueError("internal_structure_skin_connection_count must be >= 3.")
        self.modal_structural_strategy = str(self.modal_structural_strategy).strip().lower()
        if self.modal_structural_strategy not in {"equivalent_beam", "shell_internal_skeleton"}:
            raise ValueError(
                "modal_structural_strategy must be 'equivalent_beam' or 'shell_internal_skeleton'."
            )
        normalized_chains: list[list[str]] = []
        used_chain_components: set[str] = set()
        for chain_index, chain in enumerate(self.wing_skeleton_chains):
            if len(chain) != 2:
                raise ValueError(
                    f"wing_skeleton_chains[{chain_index}] must contain fixed-wing and morphing-wing names."
                )
            fixed_name, morph_name = (str(name).strip() for name in chain)
            if not fixed_name or not morph_name or fixed_name == morph_name:
                raise ValueError("wing_skeleton_chains entries must contain two different non-empty names.")
            if fixed_name in used_chain_components or morph_name in used_chain_components:
                raise ValueError("A component may appear in only one wing_skeleton_chains entry.")
            used_chain_components.update((fixed_name, morph_name))
            normalized_chains.append([fixed_name, morph_name])
        self.wing_skeleton_chains = normalized_chains
        if self.wing_skeleton_chains and len(set(self.wing_spar_chord_fractions)) != 2:
            raise ValueError("Continuous five-station wing skeletons require exactly two spar fractions.")
        if set(self.wing_chain_station_fractions) != {"fixed", "morph"}:
            raise ValueError("wing_chain_station_fractions must define exactly 'fixed' and 'morph'.")
        normalized_chain_fractions: dict[str, list[float]] = {}
        for segment_name, expected_count in (("fixed", 3), ("morph", 2)):
            values = sorted(
                {
                    _normalize_float(value, field_name=f"wing_chain_station_fractions.{segment_name}")
                    for value in self.wing_chain_station_fractions[segment_name]
                }
            )
            if len(values) != expected_count or any(value < 0.0 or value > 1.0 for value in values):
                raise ValueError(
                    f"wing_chain_station_fractions.{segment_name} must contain exactly "
                    f"{expected_count} unique values between 0 and 1."
                )
            normalized_chain_fractions[segment_name] = values
        if normalized_chain_fractions["fixed"] != [0.0, 0.5, 1.0]:
            raise ValueError("The first-stage fixed wing stations must be [0.0, 0.5, 1.0].")
        if normalized_chain_fractions["morph"] != [0.5, 1.0]:
            raise ValueError("The first-stage morphing wing stations must be [0.5, 1.0].")
        self.wing_chain_station_fractions = normalized_chain_fractions
        self.wing_shell_coupling_components = str(self.wing_shell_coupling_components).strip()
        if (
            not self.wing_shell_coupling_components
            or any(component not in "123456" for component in self.wing_shell_coupling_components)
        ):
            raise ValueError("wing_shell_coupling_components must contain only component numbers 1 through 6.")
        self.wing_box_enabled = bool(self.wing_box_enabled)
        self.wing_box_middeck_enabled = bool(self.wing_box_middeck_enabled)
        self.wing_box_auto_compare_middeck = bool(self.wing_box_auto_compare_middeck)
        normalized_wing_box_components: list[list[str]] = []
        for index, chain in enumerate(self.wing_box_components):
            if len(chain) != 2:
                raise ValueError(f"wing_box_components[{index}] must contain exactly two component names.")
            fixed_name, morph_name = (str(name).strip() for name in chain)
            if not fixed_name or not morph_name or fixed_name == morph_name:
                raise ValueError("wing_box_components entries must contain two different non-empty names.")
            normalized_wing_box_components.append([fixed_name, morph_name])
        self.wing_box_components = normalized_wing_box_components
        if self.wing_box_enabled and not self.wing_box_components:
            raise ValueError("wing_box_components must be defined when wing_box_enabled=true.")
        self.wing_box_station_fractions = [
            _normalize_float(value, field_name="wing_box_station_fractions")
            for value in self.wing_box_station_fractions
        ]
        if self.wing_box_enabled and self.wing_box_station_fractions != [0.0, 0.5, 1.0, 1.5, 2.0]:
            raise ValueError("wing_box_station_fractions must be [0.0, 0.5, 1.0, 1.5, 2.0].")
        self.wing_box_spar_chord_fractions = sorted(
            {_normalize_float(value, field_name="wing_box_spar_chord_fractions") for value in self.wing_box_spar_chord_fractions}
        )
        if len(self.wing_box_spar_chord_fractions) < 2 or any(
            value <= 0.0 or value >= 1.0 for value in self.wing_box_spar_chord_fractions
        ):
            raise ValueError("wing_box_spar_chord_fractions must contain at least two unique values between 0 and 1.")
        self.wing_box_chordwise_definition = str(self.wing_box_chordwise_definition).strip().lower()
        if self.wing_box_chordwise_definition not in {"fraction", "surface_edge_offset"}:
            raise ValueError("wing_box_chordwise_definition must be 'fraction' or 'surface_edge_offset'.")
        for field_name in (
            "wing_box_front_edge_inset_ratio",
            "wing_box_middle_spar_fraction",
            "wing_box_rear_edge_inset_ratio",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1.")
            setattr(self, field_name, value)
        if self.wing_box_front_edge_inset_ratio + self.wing_box_rear_edge_inset_ratio >= 1.0:
            raise ValueError("Wing-box leading/trailing edge inset ratios leave no usable chord.")
        self.surface_box_geometry_method = str(self.surface_box_geometry_method).strip().lower()
        if self.surface_box_geometry_method not in {
            "section_band",
            "projected_triangle_intersection",
        }:
            raise ValueError(
                "surface_box_geometry_method must be 'section_band' or "
                "'projected_triangle_intersection'."
            )
        self.surface_box_preserve_boundary_corners = bool(
            self.surface_box_preserve_boundary_corners
        )
        self.surface_box_allow_disconnected_intervals = bool(
            self.surface_box_allow_disconnected_intervals
        )
        self.surface_box_boundary_corner_angle_deg = _normalize_float(
            self.surface_box_boundary_corner_angle_deg,
            field_name="surface_box_boundary_corner_angle_deg",
        )
        self.surface_box_boundary_fit_tolerance_ratio = _normalize_float(
            self.surface_box_boundary_fit_tolerance_ratio,
            field_name="surface_box_boundary_fit_tolerance_ratio",
        )
        if not 0.0 < self.surface_box_boundary_corner_angle_deg < 180.0:
            raise ValueError("surface_box_boundary_corner_angle_deg must be in (0, 180).")
        if not 0.0 < self.surface_box_boundary_fit_tolerance_ratio <= 0.1:
            raise ValueError("surface_box_boundary_fit_tolerance_ratio must be in (0, 0.1].")
        self.wing_box_min_internal_height = _normalize_float(
            self.wing_box_min_internal_height, field_name="wing_box_min_internal_height"
        )
        if self.wing_box_min_internal_height <= 0.0:
            raise ValueError("wing_box_min_internal_height must be positive.")
        for field_name in ("wing_box_primary_station_fractions", "wing_box_secondary_station_fractions"):
            normalized_station_map: dict[str, list[float]] = {}
            for segment in ("fixed", "morph"):
                values = sorted({
                    _normalize_float(value, field_name=f"{field_name}.{segment}")
                    for value in getattr(self, field_name).get(segment, [])
                })
                if any(value < 0.0 or value > 1.0 for value in values):
                    raise ValueError(f"{field_name}.{segment} values must be between 0 and 1.")
                normalized_station_map[segment] = values
            setattr(self, field_name, normalized_station_map)
        for field_name in (
            "wing_box_spar_web_thickness",
            "wing_box_rib_thickness",
            "wing_box_middeck_thickness",
            "wing_box_skin_patch_radius_fraction",
            "wing_box_tip_inset_fraction",
            "wing_box_bulging_limit",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if value <= 0.0:
                raise ValueError(f"{field_name} must be positive.")
            setattr(self, field_name, value)
        self.wing_box_bulging_min_participation_ratio = _normalize_float(
            self.wing_box_bulging_min_participation_ratio,
            field_name="wing_box_bulging_min_participation_ratio",
        )
        if not 0.0 <= self.wing_box_bulging_min_participation_ratio <= 1.0:
            raise ValueError(
                "wing_box_bulging_min_participation_ratio must be between 0 and 1."
            )
        for field_name, minimum in (
            ("wing_box_rib_chord_divisions", 1),
            ("wing_box_rib_height_divisions", 1),
            ("wing_box_web_span_divisions", 1),
        ):
            value = int(getattr(self, field_name))
            if value < minimum:
                raise ValueError(f"{field_name} must be at least {minimum}.")
            setattr(self, field_name, value)
        self.internal_panel_element_type = str(self.internal_panel_element_type).strip().upper()
        if self.internal_panel_element_type != "CTRIA3":
            raise ValueError("internal_panel_element_type is currently limited to 'CTRIA3'.")
        self.wing_root_carrythrough_enabled = bool(self.wing_root_carrythrough_enabled)
        self.tail_root_carrythrough_enabled = bool(self.tail_root_carrythrough_enabled)
        for field_name in (
            "wing_root_carrythrough_web_thickness",
            "wing_root_carrythrough_cap_area",
            "tail_root_carrythrough_web_thickness",
            "tail_root_carrythrough_cap_scale",
            "tail_internal_relative_motion_limit",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if value <= 0.0:
                raise ValueError(f"{field_name} must be positive.")
            setattr(self, field_name, value)
        self.tail_root_carrythrough_cap_scale_candidates = sorted(
            {
                _normalize_float(value, field_name="tail_root_carrythrough_cap_scale_candidates")
                for value in self.tail_root_carrythrough_cap_scale_candidates
            }
        )
        if (
            not self.tail_root_carrythrough_cap_scale_candidates
            or self.tail_root_carrythrough_cap_scale_candidates[0] <= 0.0
        ):
            raise ValueError("tail_root_carrythrough_cap_scale_candidates must contain positive values.")
        if not any(
            abs(self.tail_root_carrythrough_cap_scale - value) <= 1.0e-12
            for value in self.tail_root_carrythrough_cap_scale_candidates
        ):
            raise ValueError(
                "tail_root_carrythrough_cap_scale must be one of "
                "tail_root_carrythrough_cap_scale_candidates."
            )
        self.tail_root_carrythrough_transverse_divisions = int(
            self.tail_root_carrythrough_transverse_divisions
        )
        if self.tail_root_carrythrough_transverse_divisions < 1:
            raise ValueError("tail_root_carrythrough_transverse_divisions must be positive.")
        self.tail_root_carrythrough_frame_connection_count = int(
            self.tail_root_carrythrough_frame_connection_count
        )
        if self.tail_root_carrythrough_frame_connection_count < 3:
            raise ValueError("tail_root_carrythrough_frame_connection_count must be at least 3.")
        if self.wing_box_tip_inset_fraction >= 0.2:
            raise ValueError("wing_box_tip_inset_fraction must be less than 0.2.")
        self.wing_box_skin_patch_node_count = int(self.wing_box_skin_patch_node_count)
        if self.wing_box_skin_patch_node_count < 1:
            raise ValueError("wing_box_skin_patch_node_count must be positive.")
        self.wing_box_skin_connection_card = str(self.wing_box_skin_connection_card).strip().upper()
        if self.wing_box_skin_connection_card != "RBE2":
            raise ValueError("wing_box_skin_connection_card is currently limited to 'RBE2'.")
        self.wing_box_skin_connection_components = str(self.wing_box_skin_connection_components).strip()
        if not self.wing_box_skin_connection_components or any(
            component not in "123456" for component in self.wing_box_skin_connection_components
        ):
            raise ValueError("wing_box_skin_connection_components must contain only components 1 through 6.")
        self.wing_box_skin_support_card = str(self.wing_box_skin_support_card).strip().upper()
        if self.wing_box_skin_support_card != "RBE3":
            raise ValueError("wing_box_skin_support_card is currently limited to 'RBE3'.")
        self.wing_box_skin_support_components = str(self.wing_box_skin_support_components).strip()
        if not self.wing_box_skin_support_components or any(
            component not in "123456" for component in self.wing_box_skin_support_components
        ):
            raise ValueError("wing_box_skin_support_components must contain only components 1 through 6.")
        self.wing_box_skin_support_patch_node_count = int(self.wing_box_skin_support_patch_node_count)
        if self.wing_box_skin_support_patch_node_count < 3:
            raise ValueError("wing_box_skin_support_patch_node_count must be at least 3.")
        for field_name in (
            "wing_spar_chord_fractions",
            "wing_rib_span_fractions",
            "wing_rib_chord_fractions",
            "fuselage_frame_x_fractions",
        ):
            values = sorted({_normalize_float(value, field_name=field_name) for value in getattr(self, field_name)})
            if len(values) < 2 or any(value < 0.0 or value > 1.0 for value in values):
                raise ValueError(f"{field_name} must contain at least two unique values between 0 and 1.")
            setattr(self, field_name, values)
        self.fuselage_bulkhead_x_fractions = sorted(
            {
                _normalize_float(value, field_name="fuselage_bulkhead_x_fractions")
                for value in self.fuselage_bulkhead_x_fractions
            }
        )
        if any(value < 0.0 or value > 1.0 for value in self.fuselage_bulkhead_x_fractions):
            raise ValueError("fuselage_bulkhead_x_fractions must be between 0 and 1 inclusive.")
        normalized_layouts: dict[str, dict[str, list[float]]] = {}
        for role, layout in self.internal_structure_layouts.items():
            normalized_role = str(role).strip().lower()
            if not normalized_role:
                raise ValueError("internal_structure_layouts role names must be non-empty.")
            if not isinstance(layout, dict):
                raise ValueError("internal_structure_layouts values must be objects.")
            required_layout_keys = {
                "spar_chord_fractions",
                "rib_span_fractions",
                "rib_chord_fractions",
            }
            if set(layout) != required_layout_keys:
                raise ValueError(
                    f"internal_structure_layouts[{normalized_role!r}] must define "
                    "spar_chord_fractions, rib_span_fractions and rib_chord_fractions."
                )
            normalized_layouts[normalized_role] = {}
            for layout_key, minimum_count in (
                ("spar_chord_fractions", 1),
                ("rib_span_fractions", 2),
                ("rib_chord_fractions", 2),
            ):
                values = sorted(
                    {
                        _normalize_float(value, field_name=f"{normalized_role}.{layout_key}")
                        for value in layout[layout_key]
                    }
                )
                if len(values) < minimum_count or any(value < 0.0 or value > 1.0 for value in values):
                    raise ValueError(
                        f"{normalized_role}.{layout_key} must contain at least "
                        f"{minimum_count} unique values between 0 and 1."
                    )
                normalized_layouts[normalized_role][layout_key] = values
        self.internal_structure_layouts = normalized_layouts
        normalized_box_layouts: dict[str, dict[str, Any]] = {}
        for role, layout in self.internal_box_layouts.items():
            normalized_role = str(role).strip().lower()
            if not normalized_role or not isinstance(layout, dict):
                raise ValueError("internal_box_layouts must map non-empty role names to objects.")
            chordwise_definition = str(layout.get("chordwise_definition", "fraction")).strip().lower()
            if chordwise_definition not in {"fraction", "surface_edge_offset"}:
                raise ValueError(f"{normalized_role}.chordwise_definition is invalid.")
            spars = sorted({
                _normalize_float(value, field_name=f"{normalized_role}.spar_chord_fractions")
                for value in layout.get("spar_chord_fractions", [])
            })
            if chordwise_definition == "surface_edge_offset":
                front_inset = _normalize_float(
                    layout.get("front_edge_inset_ratio", 0.05),
                    field_name=f"{normalized_role}.front_edge_inset_ratio",
                )
                rear_inset = _normalize_float(
                    layout.get("rear_edge_inset_ratio", 0.05),
                    field_name=f"{normalized_role}.rear_edge_inset_ratio",
                )
                if not 0.0 < front_inset < 1.0 or not 0.0 < rear_inset < 1.0 or front_inset + rear_inset >= 1.0:
                    raise ValueError(f"{normalized_role} edge inset ratios are invalid.")
                spars = [front_inset, 1.0 - rear_inset]
            ribs = sorted(
                {
                    _normalize_float(value, field_name=f"{normalized_role}.rib_span_fractions")
                    for value in layout["rib_span_fractions"]
                }
            )
            if len(spars) < 2 or any(value <= 0.0 or value >= 1.0 for value in spars):
                raise ValueError(f"{normalized_role}.spar_chord_fractions must contain at least two values in (0, 1).")
            if len(ribs) < 2 or any(value < 0.0 or value > 1.0 for value in ribs):
                raise ValueError(f"{normalized_role}.rib_span_fractions must contain at least two values in [0, 1].")
            normalized = {
                "enabled": bool(layout["enabled"]),
                "chordwise_definition": chordwise_definition,
                "geometry_method": str(
                    layout.get("geometry_method", self.surface_box_geometry_method)
                ).strip().lower(),
                "preserve_boundary_corners": bool(
                    layout.get(
                        "preserve_boundary_corners",
                        self.surface_box_preserve_boundary_corners,
                    )
                ),
                "middle_spar_enabled": bool(layout.get("middle_spar_enabled", False)),
                "spar_chord_fractions": spars,
                "rib_span_fractions": ribs,
                "front_edge_inset_ratio": float(layout.get("front_edge_inset_ratio", spars[0])),
                "rear_edge_inset_ratio": float(layout.get("rear_edge_inset_ratio", 1.0 - spars[-1])),
                "web_midheight_stringer_enabled": bool(
                    layout.get("web_midheight_stringer_enabled", False)
                ),
            }
            if normalized["geometry_method"] not in {
                "section_band",
                "projected_triangle_intersection",
            }:
                raise ValueError(f"{normalized_role}.geometry_method is invalid.")
            division_aliases = {
                "rib_chord_divisions": "rib_chord_divisions_min",
                "rib_height_divisions": "rib_height_divisions",
                "web_span_divisions": "web_span_divisions_min",
            }
            for key, alias in division_aliases.items():
                value = int(layout.get(alias, layout.get(key, 1)))
                if value < 1:
                    raise ValueError(f"{normalized_role}.{key} must be positive.")
                normalized[key] = value
            for key in ("web_thickness", "rib_thickness"):
                value = _normalize_float(layout[key], field_name=f"{normalized_role}.{key}")
                if value <= 0.0:
                    raise ValueError(f"{normalized_role}.{key} must be positive.")
                normalized[key] = value
            stringer_height_fractions = sorted({
                _normalize_float(
                    value,
                    field_name=f"{normalized_role}.web_midheight_stringer_height_fractions",
                )
                for value in layout.get("web_midheight_stringer_height_fractions", [0.5])
            })
            if any(value <= 0.0 or value >= 1.0 for value in stringer_height_fractions):
                raise ValueError(
                    f"{normalized_role}.web_midheight_stringer_height_fractions "
                    "must be between 0 and 1."
                )
            normalized["web_midheight_stringer_height_fractions"] = stringer_height_fractions
            scale_candidates = sorted({
                _normalize_float(
                    value,
                    field_name=f"{normalized_role}.web_midheight_stringer_scale_candidates",
                )
                for value in layout.get("web_midheight_stringer_scale_candidates", [0.1])
            })
            if not scale_candidates or any(value <= 0.0 for value in scale_candidates):
                raise ValueError(
                    f"{normalized_role}.web_midheight_stringer_scale_candidates "
                    "must contain positive values."
                )
            active_scale = _normalize_float(
                layout.get("web_midheight_stringer_scale", scale_candidates[0]),
                field_name=f"{normalized_role}.web_midheight_stringer_scale",
            )
            if active_scale <= 0.0:
                raise ValueError(f"{normalized_role}.web_midheight_stringer_scale must be positive.")
            normalized["web_midheight_stringer_scale_candidates"] = scale_candidates
            normalized["web_midheight_stringer_scale"] = active_scale
            thickness_candidates = sorted({
                _normalize_float(
                    value,
                    field_name=f"{normalized_role}.web_thickness_candidates",
                )
                for value in layout.get("web_thickness_candidates", [normalized["web_thickness"]])
            })
            if not thickness_candidates or any(value <= 0.0 for value in thickness_candidates):
                raise ValueError(
                    f"{normalized_role}.web_thickness_candidates must contain positive values."
                )
            normalized["web_thickness_candidates"] = thickness_candidates
            normalized_box_layouts[normalized_role] = normalized
        self.internal_box_layouts = normalized_box_layouts
        for field_name in (
            "internal_structure_clearance_ratio",
            "internal_structure_min_clearance",
            "internal_structure_containment_tolerance",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if value < 0.0:
                raise ValueError(f"{field_name} must be non-negative.")
            setattr(self, field_name, value)
        self.internal_structure_containment_samples_per_beam = int(
            self.internal_structure_containment_samples_per_beam
        )
        if self.internal_structure_containment_samples_per_beam < 2:
            raise ValueError("internal_structure_containment_samples_per_beam must be at least 2.")
        self.fuselage_longeron_angles_deg = sorted(
            {
                _normalize_float(value, field_name="fuselage_longeron_angles_deg") % 360.0
                for value in self.fuselage_longeron_angles_deg
            }
        )
        if len(self.fuselage_longeron_angles_deg) < 3:
            raise ValueError("fuselage_longeron_angles_deg must contain at least three unique angles.")
        if self.fuselage_structure_refinement_enabled:
            if len(self.fuselage_frame_x_fractions) != 16:
                raise ValueError(
                    "fuselage_structure_refinement_enabled requires exactly 16 fuselage frame stations."
                )
            if len(self.fuselage_longeron_angles_deg) != 12:
                raise ValueError(
                    "fuselage_structure_refinement_enabled requires exactly 12 longeron angles."
                )
            if not 5 <= len(self.fuselage_bulkhead_x_fractions) <= len(self.fuselage_frame_x_fractions):
                raise ValueError(
                    "fuselage_structure_refinement_enabled requires at least 5 bulkhead stations "
                    "and no more bulkheads than frame stations."
                )
            frame_fraction_set = set(self.fuselage_frame_x_fractions)
            if any(
                min(abs(frame_fraction - bulkhead_fraction) for frame_fraction in frame_fraction_set) > 1.0e-8
                for bulkhead_fraction in self.fuselage_bulkhead_x_fractions
            ):
                raise ValueError("Every fuselage bulkhead must coincide with a fuselage frame station.")
        for field_name, minimum in (
            ("fuselage_frame_circumferential_divisions", 12),
            ("fuselage_bulkhead_circumferential_divisions", 12),
            ("fuselage_bulkhead_radial_divisions", 1),
            ("fuselage_bulkhead_radial_stiffener_count", 0),
        ):
            value = int(getattr(self, field_name))
            if value < minimum:
                raise ValueError(f"{field_name} must be at least {minimum}.")
            setattr(self, field_name, value)
        if self.fuselage_structure_refinement_enabled:
            if self.fuselage_frame_circumferential_divisions % len(self.fuselage_longeron_angles_deg) != 0:
                raise ValueError(
                    "fuselage_frame_circumferential_divisions must be divisible by the longeron count."
                )
            if self.fuselage_bulkhead_circumferential_divisions != self.fuselage_frame_circumferential_divisions:
                raise ValueError(
                    "Fuselage bulkhead and frame circumferential divisions must match for shared GRID boundaries."
                )
            if self.fuselage_bulkhead_radial_stiffener_count > self.fuselage_frame_circumferential_divisions:
                raise ValueError("fuselage_bulkhead_radial_stiffener_count exceeds the circumferential divisions.")
        self.fuselage_secondary_frame_midbay_enabled = bool(self.fuselage_secondary_frame_midbay_enabled)
        self.fuselage_secondary_longeron_count = int(self.fuselage_secondary_longeron_count)
        self.fuselage_longeron_skin_support_subdivisions = int(
            self.fuselage_longeron_skin_support_subdivisions
        )
        if self.fuselage_secondary_longeron_count < 0:
            raise ValueError("fuselage_secondary_longeron_count must be non-negative.")
        if self.fuselage_longeron_skin_support_subdivisions < 1:
            raise ValueError("fuselage_longeron_skin_support_subdivisions must be positive.")
        for field_name in (
            "fuselage_secondary_member_area_ratio",
            "fuselage_secondary_member_inertia_ratio",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{field_name} must be in (0, 1].")
            setattr(self, field_name, value)
        self.fuselage_bulkhead_stiffener_ring_fractions = sorted(
            {
                _normalize_float(value, field_name="fuselage_bulkhead_stiffener_ring_fractions")
                for value in self.fuselage_bulkhead_stiffener_ring_fractions
            }
        )
        if any(value <= 0.0 or value >= 1.0 for value in self.fuselage_bulkhead_stiffener_ring_fractions):
            raise ValueError("Fuselage bulkhead stiffener ring fractions must be between 0 and 1.")
        self.fuselage_bulkhead_thickness = _normalize_float(
            self.fuselage_bulkhead_thickness,
            field_name="fuselage_bulkhead_thickness",
        )
        if self.fuselage_bulkhead_thickness <= 0.0:
            raise ValueError("fuselage_bulkhead_thickness must be positive.")
        for field_name in (
            "fuselage_skin_nsm_retained_fraction",
            "fuselage_frame_mass_fraction",
            "fuselage_skin_bulging_limit",
            "fuselage_skin_bulging_min_participation_ratio",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if field_name in {"fuselage_skin_nsm_retained_fraction", "fuselage_frame_mass_fraction", "fuselage_skin_bulging_min_participation_ratio"} and not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1.")
            if field_name == "fuselage_skin_bulging_limit" and value <= 0.0:
                raise ValueError("fuselage_skin_bulging_limit must be positive.")
            setattr(self, field_name, value)
        if abs(self.fuselage_skin_nsm_retained_fraction + self.fuselage_frame_mass_fraction - 1.0) > 1.0e-8:
            raise ValueError(
                "fuselage_skin_nsm_retained_fraction and fuselage_frame_mass_fraction must sum to 1.0."
            )
        self.fuselage_frame_mass_distribution = str(self.fuselage_frame_mass_distribution).strip().lower()
        if self.fuselage_frame_mass_distribution not in {"nearest_frame_sector", "distributed_element_nsm"}:
            raise ValueError(
                "fuselage_frame_mass_distribution must be 'nearest_frame_sector' or "
                "'distributed_element_nsm'."
            )
        self.modal_nsm_set_id = int(self.modal_nsm_set_id)
        if self.modal_nsm_set_id <= 0:
            raise ValueError("modal_nsm_set_id must be positive.")
        self.sol103_first_elastic_frequency_min_hz = _normalize_float(
            self.sol103_first_elastic_frequency_min_hz,
            field_name="sol103_first_elastic_frequency_min_hz",
        )
        self.sol103_global_mode_check_end = int(self.sol103_global_mode_check_end)
        if self.sol103_first_elastic_frequency_min_hz <= 0.0 or self.sol103_global_mode_check_end < 7:
            raise ValueError("SOL103 frequency target must be positive and global mode check must end at mode 7 or later.")
        self.wing_spar_cap_calibration_factors = sorted(
            {
                _normalize_float(value, field_name="wing_spar_cap_calibration_factors")
                for value in self.wing_spar_cap_calibration_factors
            }
        )
        if not self.wing_spar_cap_calibration_factors or self.wing_spar_cap_calibration_factors[0] <= 0.0:
            raise ValueError("wing_spar_cap_calibration_factors must contain positive values.")
        self.wing_spar_cap_stiffness_factor = _normalize_float(
            self.wing_spar_cap_stiffness_factor,
            field_name="wing_spar_cap_stiffness_factor",
        )
        self.tail_skeleton_stiffness_factor = _normalize_float(
            self.tail_skeleton_stiffness_factor,
            field_name="tail_skeleton_stiffness_factor",
        )
        if self.wing_spar_cap_stiffness_factor <= 0.0 or self.tail_skeleton_stiffness_factor <= 0.0:
            raise ValueError("Wing spar-cap and tail skeleton stiffness factors must be positive.")
        for field_name in (
            "internal_wing_spar_area",
            "internal_wing_spar_i1",
            "internal_wing_spar_i2",
            "internal_wing_rib_area",
            "internal_wing_rib_i1",
            "internal_wing_rib_i2",
            "internal_fuselage_frame_area",
            "internal_fuselage_frame_i1",
            "internal_fuselage_frame_i2",
            "internal_fuselage_longeron_area",
            "internal_fuselage_longeron_i1",
            "internal_fuselage_longeron_i2",
        ):
            value = _normalize_float(getattr(self, field_name), field_name=field_name)
            if value <= 0.0:
                raise ValueError(f"{field_name} must be positive.")
            setattr(self, field_name, value)
        normalized_pairs: list[list[str]] = []
        for pair_index, pair in enumerate(self.beam_symmetric_component_pairs):
            if len(pair) != 2:
                raise ValueError(
                    f"beam_symmetric_component_pairs[{pair_index}] must contain exactly two component names."
                )
            left_name = str(pair[0]).strip()
            right_name = str(pair[1]).strip()
            if not left_name or not right_name:
                raise ValueError("beam_symmetric_component_pairs entries cannot contain blank names.")
            if left_name == right_name:
                raise ValueError("beam_symmetric_component_pairs entries must contain two different names.")
            normalized_pairs.append([left_name, right_name])
        self.beam_symmetric_component_pairs = normalized_pairs
        id_offsets = {
            "structural_grid_id_offset": self.structural_grid_id_offset,
            "aero_grid_id_offset": self.aero_grid_id_offset,
            "structural_element_id_offset": self.structural_element_id_offset,
            "aero_element_id_offset": self.aero_element_id_offset,
            "beam_grid_id_offset": self.beam_grid_id_offset,
            "beam_element_id_offset": self.beam_element_id_offset,
            "beam_property_id_offset": self.beam_property_id_offset,
            "conm2_id_offset": self.conm2_id_offset,
            "rbe3_id_offset": self.rbe3_id_offset,
            "internal_structure_grid_id_offset": self.internal_structure_grid_id_offset,
            "internal_structure_element_id_offset": self.internal_structure_element_id_offset,
            "internal_structure_property_id_offset": self.internal_structure_property_id_offset,
            "internal_structure_rbe3_id_offset": self.internal_structure_rbe3_id_offset,
            "internal_structure_rbe2_id_offset": self.internal_structure_rbe2_id_offset,
            "fuselage_frame_conm2_id_offset": self.fuselage_frame_conm2_id_offset,
            "section_spline_aelist_id_offset": self.section_spline_aelist_id_offset,
            "section_spline_vsurface_aelist_id_offset": self.section_spline_vsurface_aelist_id_offset,
            "section_spline_struct_set_id_offset": self.section_spline_struct_set_id_offset,
        }
        if any(value <= 0 for value in id_offsets.values()):
            raise ValueError("All grid/element/property/mass/RBE3 ID offsets must be positive.")
        if self.structural_grid_id_offset == self.beam_grid_id_offset:
            raise ValueError("structural_grid_id_offset and beam_grid_id_offset must be different.")
        if len(
            {
                self.structural_grid_id_offset,
                self.aero_grid_id_offset,
                self.beam_grid_id_offset,
                self.internal_structure_grid_id_offset,
            }
        ) != 4:
            raise ValueError("Structural/aero/equivalent-beam/internal-structure GRID ID offsets must be unique.")
        if self.beam_property_id_offset == self.internal_structure_property_id_offset:
            raise ValueError("beam_property_id_offset and internal_structure_property_id_offset must be different.")
        element_offsets = [
            self.structural_element_id_offset,
            self.aero_element_id_offset,
            self.beam_element_id_offset,
            self.conm2_id_offset,
            self.rbe3_id_offset,
            self.internal_structure_element_id_offset,
            self.internal_structure_rbe3_id_offset,
            self.internal_structure_rbe2_id_offset,
            self.fuselage_frame_conm2_id_offset,
        ]
        if len(set(element_offsets)) != len(element_offsets):
            raise ValueError("Structural/aero/beam/mass/RBE3 element ID offsets must be unique.")
        set_offsets = [
            self.spline_aelist_id_offset,
            self.section_spline_aelist_id_offset,
            self.spline_vsurface_aelist_id_offset,
            self.section_spline_vsurface_aelist_id_offset,
            self.spline_struct_set_id_offset,
            self.section_spline_struct_set_id_offset,
            self.spline_id_offset,
        ]
        if len(set(set_offsets)) != len(set_offsets):
            raise ValueError("Spline AELIST/SET1/SPLINE6 ID offsets must be unique.")
        if self.bdf_field_format.lower() not in {"small", "large"}:
            raise ValueError("bdf_field_format must be either 'small' or 'large'.")
        if self.support_mode.lower() not in {"cg_spc_suport", "free_trim", "none"}:
            raise ValueError("support_mode must be 'cg_spc_suport', 'free_trim' or 'none'.")
        self.support_mode = str(self.support_mode).strip().lower()
        self.sol144_support_mode = str(self.sol144_support_mode).strip().lower()
        if self.sol144_support_mode not in {"cg_spc_suport", "free_trim", "none"}:
            raise ValueError("sol144_support_mode must be 'cg_spc_suport', 'free_trim' or 'none'.")
        if self.sol103_internal_coupling_card.upper() not in {"RBE2", "RBE3"}:
            raise ValueError("sol103_internal_coupling_card must be either 'RBE2' or 'RBE3'.")
        sol103_components = str(self.sol103_internal_coupling_components).strip()
        if not sol103_components or any(component not in "123456" for component in sol103_components):
            raise ValueError("sol103_internal_coupling_components must contain only component numbers 1 through 6.")
        self.sol103_internal_coupling_components = sol103_components
        for field_name in ("sol144_trim_refgrid_components", "sol144_trim_independent_components"):
            components = str(getattr(self, field_name)).strip()
            if not components or any(component not in "123456" for component in components):
                raise ValueError(f"{field_name} must contain only component numbers 1 through 6.")
            setattr(self, field_name, components)
        self.sol103_boundary_mode = str(self.sol103_boundary_mode).strip().lower()
        if self.sol103_boundary_mode not in {"free_free", "constrained"}:
            raise ValueError("sol103_boundary_mode must be either 'free_free' or 'constrained'.")
        self.sol103_extract_elastic_only = bool(self.sol103_extract_elastic_only)
        self.sol103_eigrl_v1 = float(self.sol103_eigrl_v1)
        self.sol103_num_modes = int(self.sol103_num_modes)
        if self.sol103_num_modes <= 6:
            raise ValueError("sol103_num_modes must be greater than 6 for free-free modal analysis.")
        if self.sol103_boundary_mode == "free_free" and self.sol103_extract_elastic_only and self.sol103_eigrl_v1 <= 0.0:
            raise ValueError("sol103_eigrl_v1 must be > 0.0 when sol103_boundary_mode='free_free' and sol103_extract_elastic_only=true.")
        if (
            self.sol144_enabled
            and self.sol144_support_mode in {"cg_spc_suport", "free_trim"}
            and self.eigrl_v1 > 0.0
        ):
            raise ValueError("eigrl_v1 must be <= 0.0 for SOL144 when METHOD/EIGRL support is enabled.")
        if self.spc_id <= 0:
            raise ValueError("spc_id must be positive.")
        for field_name in (
            "reference_spc_components",
            "body_spc1_components",
            "sol144_stabilization_spc_components",
            "reference_suport_components",
        ):
            components = str(getattr(self, field_name)).strip()
            if not components or any(component not in "123456" for component in components):
                raise ValueError(f"{field_name} must contain only component numbers 1 through 6.")
            setattr(self, field_name, components)
        if self.expected_normal_direction.lower() not in {"outward", "inward"}:
            raise ValueError(
                "expected_normal_direction must be either 'outward' or 'inward'."
            )
        self.auto_orient_closed_surfaces = bool(self.auto_orient_closed_surfaces)
        if not 0.0 <= self.max_open_edge_fraction_for_orientation <= 1.0:
            raise ValueError(
                "max_open_edge_fraction_for_orientation must be between 0.0 and 1.0."
            )
        if self.aepress_mach <= 0.0 or self.aepress_mach == 1.0:
            raise ValueError("aepress_mach must be > 0.0 and != 1.0.")
        if self.aepress_symxz.upper() not in {"SYMM", "ASYMM", "ANTI"}:
            raise ValueError("aepress_symxz must be one of SYMM, ASYMM or ANTI.")
        if self.aepress_symxy.upper() not in {"SYMM", "ASYMM", "ANTI"}:
            raise ValueError("aepress_symxy must be one of SYMM, ASYMM or ANTI.")
        if len(self.aepress_dmij_name) == 0 or len(self.aepress_dmij_name) > 8:
            raise ValueError("aepress_dmij_name must be 1 to 8 characters long.")
        if self.aepress_dmiji_name and len(self.aepress_dmiji_name) > 8:
            raise ValueError("aepress_dmiji_name must be at most 8 characters long.")
        self.external_aero_load_type = str(self.external_aero_load_type).strip().lower()
        if self.external_aero_load_type not in {"pressure", "equivalent_force"}:
            raise ValueError("external_aero_load_type must be either 'pressure' or 'equivalent_force'.")
        if self.external_aero_load_type == "equivalent_force" and self.q_inf == 0.0:
            raise ValueError("q_inf must be non-zero when external_aero_load_type is 'equivalent_force'.")
        self.nastran_run_mode = str(self.nastran_run_mode).strip().lower()
        if self.nastran_run_mode not in {"in_place", "snapshot"}:
            raise ValueError("nastran_run_mode must be either 'in_place' or 'snapshot'.")
        self.nastran_output_subdir = str(self.nastran_output_subdir).strip()
        if self.nastran_run_mode == "snapshot" and not self.nastran_output_subdir:
            raise ValueError("nastran_output_subdir must be non-empty when nastran_run_mode='snapshot'.")
        if not isinstance(self.aeparm_variables, list):
            raise ValueError("aeparm_variables must be a list.")
        normalized_aeparm_variables: list[dict[str, Any]] = []
        aeparm_labels: set[str] = set()
        aeparm_ids: set[int] = set()
        for index, item in enumerate(self.aeparm_variables):
            if not isinstance(item, dict):
                raise ValueError("aeparm_variables entries must be objects with id, label and units.")
            if "id" not in item or "label" not in item or "units" not in item:
                raise ValueError("Each aeparm_variables entry must define id, label and units.")
            aeparm_id = int(item["id"])
            if aeparm_id <= 0:
                raise ValueError(f"aeparm_variables[{index}].id must be a positive integer.")
            label = str(item["label"]).strip()
            units = str(item["units"])
            if not label:
                raise ValueError(f"aeparm_variables[{index}].label must be non-empty.")
            if label.upper() == "INTERCPT":
                raise ValueError("INTERCPT cannot be used as an AEPARM label.")
            if label in aeparm_labels:
                raise ValueError(f"Duplicate AEPARM label detected: {label}")
            if aeparm_id in aeparm_ids:
                raise ValueError(f"Duplicate AEPARM id detected: {aeparm_id}")
            aeparm_labels.add(label)
            aeparm_ids.add(aeparm_id)
            normalized_aeparm_variables.append({"id": aeparm_id, "label": label, "units": units})
        self.aeparm_variables = normalized_aeparm_variables

        if not isinstance(self.aestat_variables, list):
            raise ValueError("aestat_variables must be a list.")
        normalized_aestat_variables: list[dict[str, Any]] = []
        aestat_labels: set[str] = set()
        aestat_ids: set[int] = set()
        for index, item in enumerate(self.aestat_variables):
            if not isinstance(item, dict):
                raise ValueError("aestat_variables entries must be objects with id and label.")
            if "id" not in item or "label" not in item:
                raise ValueError("Each aestat_variables entry must define id and label.")
            aestat_id = int(item["id"])
            if aestat_id <= 0:
                raise ValueError(f"aestat_variables[{index}].id must be a positive integer.")
            label = str(item["label"]).strip()
            if not label:
                raise ValueError(f"aestat_variables[{index}].label must be non-empty.")
            if label.upper() == "INTERCPT":
                raise ValueError("INTERCPT cannot be used as an AESTAT label.")
            if label in aestat_labels or label in aeparm_labels:
                raise ValueError(f"Duplicate trim label detected across AEPARM/AESTAT: {label}")
            if aestat_id in aestat_ids:
                raise ValueError(f"Duplicate AESTAT id detected: {aestat_id}")
            aestat_labels.add(label)
            aestat_ids.add(aestat_id)
            normalized_aestat_variables.append({"id": aestat_id, "label": label})
        self.aestat_variables = normalized_aestat_variables

        if not isinstance(self.aesurf_variables, list):
            raise ValueError("aesurf_variables must be a list.")
        normalized_aesurf_variables: list[dict[str, Any]] = []
        aesurf_labels: set[str] = set()
        aesurf_ids: set[int] = set()
        for index, item in enumerate(self.aesurf_variables):
            if not isinstance(item, dict):
                raise ValueError(
                    "aesurf_variables entries must be objects with id, label, cid1, component_name_1, "
                    "cid2, component_name_2, eff, ldw, crefc, crefs, pllim and pulim."
                )
            required_fields = (
                {"id", "label"}
                if self.aerodynamic_source == "caero_dlm"
                else {
                    "id",
                    "label",
                    "cid1",
                    "component_name_1",
                    "cid2",
                    "component_name_2",
                    "eff",
                    "ldw",
                    "crefc",
                    "crefs",
                    "pllim",
                    "pulim",
                }
            )
            missing_fields = required_fields.difference(item)
            if missing_fields:
                raise ValueError(
                    f"Each aesurf_variables entry must define {', '.join(sorted(required_fields))}. "
                    f"Missing: {', '.join(sorted(missing_fields))}"
                )
            aesurf_id = int(item["id"])
            if aesurf_id <= 0:
                raise ValueError(f"aesurf_variables[{index}].id must be a positive integer.")
            label = str(item["label"]).strip()
            if not label:
                raise ValueError(f"aesurf_variables[{index}].label must be non-empty.")
            if label.upper() == "INTERCPT":
                raise ValueError("INTERCPT cannot be used as an AESURF label.")
            if label in aeparm_labels or label in aestat_labels or label in aesurf_labels:
                raise ValueError(f"Duplicate trim label detected across AEPARM/AESTAT/AESURF: {label}")
            if aesurf_id in aesurf_ids:
                raise ValueError(f"Duplicate AESURF id detected: {aesurf_id}")
            component_name_1 = str(
                item.get("component_name_1", item.get("left_component", ""))
            ).strip()
            component_name_2 = str(
                item.get("component_name_2", item.get("right_component", ""))
            ).strip()
            single_caero_surface = (
                self.aerodynamic_source == "caero_dlm"
                and self.trim_control_surface in {"aft_elevator", "single_component"}
                and (self.trim_control_surface == "single_component" or component_name_1 == "aft_elevator")
                and not component_name_2
            )
            if not component_name_1 or (not component_name_2 and not single_caero_surface):
                raise ValueError(
                    f"aesurf_variables[{index}].component_name_1 and component_name_2 must be non-empty "
                    "unless the configured CAERO control is the single aft_elevator surface."
                )
            if component_name_1 == component_name_2 and not single_caero_surface:
                raise ValueError(
                    f"aesurf_variables[{index}] must reference two different component names."
                )
            ldw = str(item.get("ldw", "LDW")).strip().upper()
            if ldw not in {"LDW", "NOLDW"}:
                raise ValueError(f"aesurf_variables[{index}].ldw must be either 'LDW' or 'NOLDW'.")
            crefc = float(item.get("crefc", 1.0))
            crefs = float(item.get("crefs", 1.0))
            if crefc <= 0.0:
                raise ValueError(f"aesurf_variables[{index}].crefc must be positive.")
            if crefs <= 0.0:
                raise ValueError(f"aesurf_variables[{index}].crefs must be positive.")
            pllim = float(item.get("pllim", -1.5707963267948966))
            pulim = float(item.get("pulim", 1.5707963267948966))
            if pllim >= pulim:
                raise ValueError(f"aesurf_variables[{index}].pllim must be less than pulim.")
            hmllim = None if item.get("hmllim") is None else float(item["hmllim"])
            hmulim = None if item.get("hmulim") is None else float(item["hmulim"])
            tqllim = None if item.get("tqllim") is None else int(item["tqllim"])
            tqulim = None if item.get("tqulim") is None else int(item["tqulim"])
            if tqllim is not None and tqllim <= 0:
                raise ValueError(f"aesurf_variables[{index}].tqllim must be positive when provided.")
            if tqulim is not None and tqulim <= 0:
                raise ValueError(f"aesurf_variables[{index}].tqulim must be positive when provided.")
            aesurf_labels.add(label)
            aesurf_ids.add(aesurf_id)
            normalized_aesurf_variables.append(
                {
                    "id": aesurf_id,
                    "label": label,
                    "cid1": int(item.get("cid1", 0)),
                    "component_name_1": component_name_1,
                    "cid2": None if item.get("cid2") is None else int(item["cid2"]),
                    "component_name_2": component_name_2,
                    "eff": float(item.get("eff", 1.0)),
                    "ldw": ldw,
                    "crefc": crefc,
                    "crefs": crefs,
                    "pllim": pllim,
                    "pulim": pulim,
                    "hmllim": hmllim,
                    "hmulim": hmulim,
                    "tqllim": tqllim,
                    "tqulim": tqulim,
                }
            )
        self.aesurf_variables = normalized_aesurf_variables

        if self.uxvec_use_structured_fields:
            if not isinstance(self.uxvec_extra_fields, list):
                raise ValueError("uxvec_extra_fields must be a list when provided.")
            labels = ["INTERCPT"]
            values = [float(self.uxvec_intercpt_value)]
            seen = {"INTERCPT"}
            normalized_extra_fields: list[dict[str, float | str]] = []
            for field_index, item in enumerate(self.uxvec_extra_fields):
                if not isinstance(item, dict):
                    raise ValueError("uxvec_extra_fields entries must be objects with 'label' and 'value'.")
                label = str(item.get("label", "")).strip()
                if not label:
                    raise ValueError(f"uxvec_extra_fields[{field_index}] must define a non-empty label.")
                if label.upper() == "INTERCPT":
                    raise ValueError("uxvec_extra_fields cannot redefine the fixed INTERCPT label.")
                if label not in aeparm_labels and label not in aestat_labels and label not in aesurf_labels:
                    raise ValueError(
                        f"uxvec_extra_fields[{field_index}].label must match an AEPARM/AESTAT/AESURF label. Got: {label}"
                    )
                if label in seen:
                    raise ValueError(f"Duplicate UXVEC label detected: {label}")
                if "value" not in item:
                    raise ValueError(f"uxvec_extra_fields[{field_index}] must define a value.")
                value = float(item["value"])
                if label in aestat_labels and value != 1.0:
                    raise ValueError(
                        f"uxvec_extra_fields[{field_index}].value must be 1.0 when the label references AESTAT."
                    )
                labels.append(label)
                values.append(value)
                seen.add(label)
                normalized_extra_fields.append({"label": label, "value": value})
            self.uxvec_labels = labels
            self.uxvec_values = values
            self.uxvec_extra_fields = normalized_extra_fields
        else:
            if len(self.uxvec_labels) != len(self.uxvec_values) or not self.uxvec_labels:
                raise ValueError("uxvec_labels and uxvec_values must have the same non-zero length.")
            normalized_labels: list[str] = []
            normalized_values: list[float] = []
            seen: set[str] = set()
            for label, value in zip(self.uxvec_labels, self.uxvec_values):
                normalized_label = str(label).strip()
                if not normalized_label:
                    raise ValueError("uxvec_labels cannot contain blank labels.")
                if normalized_label in seen:
                    raise ValueError(f"Duplicate UXVEC label detected: {normalized_label}")
                if (
                    normalized_label.upper() != "INTERCPT"
                    and normalized_label not in aeparm_labels
                    and normalized_label not in aestat_labels
                    and normalized_label not in aesurf_labels
                ):
                    raise ValueError(
                        f"UXVEC label '{normalized_label}' must match an AEPARM/AESTAT/AESURF label or be the first INTERCPT entry."
                    )
                if normalized_label in aestat_labels and float(value) != 1.0:
                    raise ValueError(
                        f"UXVEC label '{normalized_label}' references AESTAT and must have value 1.0."
                    )
                normalized_labels.append(normalized_label)
                normalized_values.append(float(value))
                seen.add(normalized_label)
            if normalized_labels[0].upper() != "INTERCPT":
                raise ValueError("The first UXVEC label must be the fixed value 'INTERCPT'.")
            if any(label.upper() == "INTERCPT" for label in normalized_labels[1:]):
                raise ValueError("Only the first UXVEC label may be INTERCPT.")
            self.uxvec_labels = normalized_labels
            self.uxvec_values = normalized_values
            self.uxvec_intercpt_value = self.uxvec_values[0]
            self.uxvec_extra_fields = [
                {"label": label, "value": value}
                for label, value in zip(self.uxvec_labels[1:], self.uxvec_values[1:])
            ]
        if not isinstance(self.trim_variables, list) or not self.trim_variables:
            raise ValueError("trim_variables must be a non-empty list.")
        normalized_trim_variables: list[dict[str, Any]] = []
        trim_labels: list[str] = []
        trim_values: list[float] = []
        allowed_trim_labels = aeparm_labels | aestat_labels | aesurf_labels
        for index, item in enumerate(self.trim_variables):
            if not isinstance(item, dict):
                raise ValueError("trim_variables entries must be objects with label and value.")
            if "label" not in item or "value" not in item:
                raise ValueError("Each trim_variables entry must define label and value.")
            label = str(item["label"]).strip()
            if not label:
                raise ValueError(f"trim_variables[{index}].label must be non-empty.")
            if label not in allowed_trim_labels:
                raise ValueError(
                    f"trim_variables[{index}].label must be a defined AEPARM/AESTAT/AESURF label. Got: {label}"
                )
            if label in trim_labels:
                raise ValueError(f"Duplicate TRIM label: {label}")
            value = _normalize_float(item["value"], field_name=f"trim_variables[{index}].value")
            if not isfinite(value):
                raise ValueError("TRIM values must be finite.")
            normalized_trim_variables.append({"label": label, "value": value})
            trim_labels.append(label)
            trim_values.append(value)
        self.trim_variables = normalized_trim_variables
        if self.trim_case_type == "fixed_alpha_pitch_trim":
            if set(trim_labels) != {"PITCH", "URDD5"} or any(trim_values):
                raise ValueError("Fixed-alpha trim requires only PITCH=0 and URDD5=0; "
                                 "ANGLEA comes from degrees and URDD3/ELEV must remain free.")
            if aestat_labels != {"ANGLEA", "PITCH", "URDD3", "URDD5"}:
                raise ValueError("Fixed-alpha trim requires ANGLEA/PITCH/URDD3/URDD5 AESTAT variables.")
            if aesurf_labels != {"ELEV"}:
                raise ValueError("Fixed-alpha trim requires ELEV as the sole control variable.")
        self.trim_labels = trim_labels
        self.trim_values = trim_values
        if self.uses_dual_grid_inputs and self.sol144_enabled and self.sol144_support_mode == "free_trim":
            reserved_dual_grid_labels = {"AOA_EXT"}
            configured_trim_labels = aeparm_labels | aestat_labels | aesurf_labels
            conflicting_reserved_labels = reserved_dual_grid_labels.intersection(configured_trim_labels)
            if conflicting_reserved_labels:
                raise ValueError(
                    "Dual-grid ANGLEA free-trim reserves helper labels "
                    f"{sorted(reserved_dual_grid_labels)}. Conflicting configured labels: "
                    f"{sorted(conflicting_reserved_labels)}"
                )
            if "ANGLEA" not in aestat_labels:
                raise ValueError("Dual-grid ANGLEA free-trim requires an AESTAT label named ANGLEA.")
        if self.dmij_row_component not in {1, 2, 3, 5, 6}:
            raise ValueError("dmij_row_component must be one of 1, 2, 3, 5 or 6.")
        if self.dmij_value_mode.lower() not in {"cp_per_q", "actual_pressure"}:
            raise ValueError("dmij_value_mode must be 'cp_per_q' or 'actual_pressure'.")
        if self.trim_type.upper() != "TRIM":
            raise ValueError("trim_type is currently limited to 'TRIM'.")
        if self.trim_aeqr <= 0.0:
            raise ValueError("trim_aeqr must be positive.")
        if self.suport1_id <= 0:
            raise ValueError("suport1_id must be positive.")
        if self.eigrl_id <= 0:
            raise ValueError("eigrl_id must be positive.")
        if self.eigrl_nd <= 0:
            raise ValueError("eigrl_nd must be positive.")
        if self.aeros_cref is not None and self.aeros_cref <= 0.0:
            raise ValueError("aeros_cref must be positive when provided.")
        if self.aeros_bref is not None and self.aeros_bref <= 0.0:
            raise ValueError("aeros_bref must be positive when provided.")
        if self.aeros_sref is not None and self.aeros_sref <= 0.0:
            raise ValueError("aeros_sref must be positive when provided.")
        if self.spline_method.upper() not in {"FPS3", "FPS6"}:
            raise ValueError("spline_method must be either FPS3 or FPS6.")
        if self.spline_methvs.upper() not in {"VS3", "VS6"}:
            raise ValueError("spline_methvs must be either VS3 or VS6.")
        if self.spline_vstype.upper() not in {"AERO", "STRUC"}:
            raise ValueError("spline_vstype must be either AERO or STRUC.")
        if self.spline_usage.upper() not in {"FORCE", "DISP", "BOTH"}:
            raise ValueError("spline_usage must be FORCE, DISP or BOTH.")
        if self.spline_dz < 0.0:
            raise ValueError("spline_dz must be non-negative.")
        if self.spline_dzr is not None and self.spline_dzr < 0.0:
            raise ValueError("spline_dzr must be non-negative when provided.")
        if self.spline_eltol is not None and self.spline_eltol < 0.0:
            raise ValueError("spline_eltol must be non-negative when provided.")
        if self.spline_augwei is not None and self.spline_augwei < 0.0:
            raise ValueError("spline_augwei must be non-negative when provided.")
        if self.spline_ngrid is not None and self.spline_ngrid <= 0:
            raise ValueError("spline_ngrid must be positive when provided.")
        if self.spline_ncycle is not None and self.spline_ncycle <= 0:
            raise ValueError("spline_ncycle must be positive when provided.")
