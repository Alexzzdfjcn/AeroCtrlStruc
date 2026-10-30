# MA37 Longitudinal Box / SOL103

The box extends the existing wing-root carrythrough to the first fuselage
bulkhead and the front web of the real `elev` wing box. It uses upper/lower
shear panels and side webs, with shared GRID points at structural interfaces.
The existing bulkheads are restored to their center planes before remeshing.

The upper/lower extension panels have longitudinal stiffeners using the
existing lightweight-longeron section. Local RBE3-123 interpolation connects
them to both main and secondary frames. The retained aft diaphragm also
supports the closing fuselage skin through its stiffener intersections.
Neither the original carrythrough-cap section nor shell bending factor is scaled.

Configuration fields in `project_config.json` and `project_config_sol103.json`:

| Field | Default for MA37 | Meaning |
| --- | --- | --- |
| `fuselage_longitudinal_box_enabled` | `true` | Generate the longitudinal box. |
| `fuselage_longitudinal_box_thickness` | `0.004` | Panel thickness in metres. |
| `fuselage_longitudinal_box_target_edge` | `0.30` | Initial triangle edge target in metres. |
| `fuselage_longitudinal_box_stringer_spacing` | `0.50` | Longitudinal upper/lower panel stiffeners, using the existing lightweight-longeron section; zero disables them. |
| `fuselage_aft_bulkhead_enabled` | `true` | Retain the last internal bulkhead. |
| `fuselage_aft_bulkhead_comparison_enabled` | `false` | Run both bulkhead variants when explicitly enabled. The current elevator repair retains the last bulkhead without this comparison. |
| `nastran_cleanup_previous_results` | `false` | Preserve historical timestamped files; current same-name solver results are always replaced. |

Install the constrained meshing dependencies in the project interpreter:

```powershell
D:\anaconda3\envs\pyNastran\python.exe -m pip install -r requirements-geometry.txt
```

Generate only, or generate and run the configured SOL103 variant:

```powershell
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config_sol103.json --solution sol103
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config_sol103.json --solution sol103 --run
```

When the bulkhead comparison is enabled, both variants are stored in fixed `keep_aft_bulkhead` and
`remove_aft_bulkhead` directories. The selected complete deck and results are
copied to `output/MA37_sol103`. Solver results use `main_sol103.f06`,
`main_sol103.op2`, and `main_sol103.log`. Historical timestamped results and
the fixed comparison baseline are retained. Only known current same-name
solver output files are cleared before generation and execution.

Inspect `fuselage_longitudinal_box_summary.csv`, `structural_property_roles.csv`,
`internal_structure_containment.csv`, and `aft_bulkhead_decision.csv` in the
diagnostics directory. The modal comparison uses outer-skin translations,
one-to-one assignment, and subspace matching for near-repeated frequencies.
Modal vectors are normalized eigenvectors rather than physical displacement
amplitudes. Geometry checks refer to the undeformed model.

`longitudinal_box_validation.csv` records solver/modal criteria, mass properties,
changes from the saved baseline, and remaining panel aspect-ratio warnings
separately. A successful solve does not imply every mesh-quality warning passed.

Set `fuselage_aft_bulkhead_comparison_enabled=false` to run only the configured
variant. This workflow requires an isolated SOL103 case and keeps the total
mass at the active mass-case target through recalculated NSM.
