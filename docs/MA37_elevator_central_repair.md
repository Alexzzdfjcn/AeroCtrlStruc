# MA37 Elevator and Central Box Repair

## Scope

This revision generates and runs only the 30-mode, free-free SOL103 case.
The last fuselage bulkhead is retained. SOL144 code is preserved but is not
executed. Current solver files overwrite the fixed names in
`output/MA37_sol103`; the pre-repair baseline is preserved in
`comparison/central_box_baseline`.

## Structural Changes

- Elevator beam-to-skin RBE3 joints use reference components `123456` and
  independent skin components `123`. Other existing joints retain their
  original settings unless explicitly selected as a central beam joint.
- Elevator beam section orientation uses the projected aircraft vertical
  direction, avoiding X/Z orientation flips caused by coordinate noise.
- Elevator shape, panel thickness, and load-bearing cap sections are unchanged.
  Web interior nodes retain elastic degrees of freedom.
- Main-wing and horizontal-tail central boxes use conforming, closed, 4 mm
  PSHELL panels. The initial edge target is 0.30 m, with lightweight
  longitudinal stringers spaced at 0.50 m. Original load-bearing cap sections
  and orientations are retained, and existing beams are split at shared joints.
- Tail central geometry is fitted to actual surface sections, including the
  concave fuselage/tail transition. Shared nodes are adjusted consistently;
  panel and beam sample points are checked against the true surface envelope.
- Energy diagnostics use each mode's corresponding element-ID row. TOTAL
  rows are excluded, while unknown IDs and their energy are reported rather
  than silently discarded. Elevator relative-motion interpolation uses only
  the elevator's own upper and lower skin surfaces.

## Verified Results

| Check | Result |
| --- | --- |
| Unit tests | 91 tests, 1 skipped, all remaining tests passed |
| F06 FATAL / WARNING occurrences | 0 / 0 |
| Rigid modes | Exactly 6; largest frequency approximately 0.0000669 Hz |
| First elastic frequency | 9.334720 Hz |
| Repaired Mode 10 | 16.524621 Hz; mode numbering is not preserved across revisions |
| Total mass | 79,000 kg |
| Lateral CG | 0.07669 mm |
| Moment-transfer RBE3 patches | 1,304; rank and dependency checks passed |
| Containment samples | 849,289 passed; none failed |
| Zero-length beams | 0 |
| Unmapped strain-energy elements | 0 |
| Maximum elevator relative motion / elevator skin P95, Modes 7-20 | 0.04086; limit 0.50 |
| Maximum elevator internal displacement / internal P95, Modes 7-20 | 1.16551; limit 5 |
| Maximum tail relative motion / tail skin P95, Modes 7-20 | 0.04312; limit 0.50 |
| Local-mode classification, Modes 7-20 | No local shell or local internal-structure modes identified |

The corrected baseline diagnostics identify old Modes 10 and 13 as local
failures. The old 15.709619 Hz Mode 10 must not be compared to the repaired
Mode 10 merely because they share an index. Mode amplitudes are normalized
eigenvectors, not physical displacement amplitudes.

## Remaining Acceptance Failures

The complete plan is **not fully accepted**:

- The first two matched global modes have outer-skin MAC values 0.99791 and
  0.93336. However, several other matches fall below 0.90; the minimum
  near-repeated-mode subspace MAC is 0.73220. No matched global frequency
  decreased by more than 5%, but one matched frequency increased by 49.35%.
  These changes require engineering review, not an automatic PASS.
- Internal-panel diagnostics contain 105,686 PASS records and 701 aspect-ratio
  WARN records. No zero-area panels remain. Acute constrained junctions still
  require local remeshing; the target edge size is not a guarantee that every
  triangle satisfies the aspect-ratio limit.
- Beyond the requested Mode 7-20 acceptance range, Mode 28 still fails the
  elevator relative-motion threshold. This is retained in the diagnostic CSV.
- pyNastran API reading is verified; interactive GUI visual review has not been
  performed in this run.

A diagnostic-only solve changed central beam joints back to translation-only
interpolation while keeping the same mesh and mass. It improved some MAC
values but did not recover the baseline throughout. Both the new closed-box
geometry and complete moment-transfer path contribute to the shifts. This
variant is not selected; it must not replace the repaired main output merely
to obtain higher agreement with the defective baseline.

Mass redistribution preserves the target mass. Relative to the saved baseline,
CG X changes by +0.01443 m and CG Z by -0.00680 m; diagonal inertia changes are
approximately -0.630%, -0.860%, and -0.805%.

## Files to Inspect

All diagnostic files are under `output/MA37_sol103/diagnostics`:

- `beam_shell_moment_connections.csv`: RBE3 end components and patch rank.
- `central_box_mesh_summary.csv`: semantic roles, actual PIDs, mesh counts.
- `elevator_internal_mode_summary.csv`: own-skin relative motion and rotations.
- `modal_mode_classification.csv`: energy and localization classifications.
- `modal_unmapped_strain_energy.csv`: unknown element IDs, if present.
- `modal_acceptance.csv`: current-model checks, not full baseline invariance.
- `central_box_modal_comparison.csv`: MAC/subspace matching and frequency shifts.
- `elevator_repair_comparison.csv`: explicitly retains the failed MAC criterion.
- `central_joint_moment_sensitivity.csv`: diagnostic-only connection comparison.
- `central_box_mass_comparison.csv`: mass, CG, and inertia changes.
- `internal_panel_quality.csv`: remaining mesh-quality warnings.
- `internal_structure_containment.csv`: geometric envelope checks.

Run again with fixed output names:

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol103.json --solution sol103 --run
```

Use the matching report, not raw mode indices, for before/after GUI comparison.
Review the main output with the same display amplification and inspect both
skin and internal structure. A successful solve does not establish final
engineering calibration or remove the remaining acceptance failures.
