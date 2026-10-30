import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.structure_sections import rectangle_section
from summarize_ma37_structure import collect_data, group_elements, load_labels, read_layouts, write_table


class StructureSummaryTests(unittest.TestCase):
    def model(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        for nid, point in ((1, [0., 0., 0.]), (2, [1., 0., 0.]),
                           (3, [0., 1., 0.]), (4, [2., 0., 0.])):
            model.add_grid(nid, point)
        model.add_pshell(6, mid1=1, t=.006, mid2=1, mid3=1)
        model.add_ctria3(10, 6, [1, 2, 3])
        section = rectangle_section(.008)
        model.add_pbeam(30, 1, [0., 1.], ['YES', 'YES'], [section['area_m2']]*2,
                       [section['i1_m4']]*2, [section['i2_m4']]*2, [0.]*2, [section['jt_m4']]*2)
        for eid, nodes in ((101, [1, 2]), (102, [2, 4])):
            model.add_cbeam(eid, 30, nodes, x=[0., 1., 0.], g0=None,
                            wa=[0., 0., .2], wb=[0., 0., .2])
        model.add_rbe3(400, 1, '123', [1.], ['123'], [[2, 3]])
        roles = {101: ('internal_horizontal_tail_root_carrythrough_frame_tie', ('fuselage',)),
                 102: ('internal_horizontal_tail_root_carrythrough_frame_tie', ('l_tail',))}
        records = {eid: dict(eid=str(eid), bdf_pid='30', **section) for eid in (101, 102)}
        return model, roles, records

    def test_disjoint_groups_shared_property_and_offset_mass(self):
        model, roles, records = self.model()
        data = collect_data(model, roles, records)
        self.assertEqual(3, len(data['groups']))
        self.assertEqual(3, sum(row['element_count'] for row in data['geometry'][1:]))
        self.assertAlmostEqual(8.1+43.2, data['mass']['mass_kg'])
        self.assertAlmostEqual(.2*43.2/(8.1+43.2), data['mass']['cg_m'][2])
        self.assertAlmostEqual(data['mass']['mass_kg'], sum(row['mass_kg'] for row in data['geometry'][1:]))
        rows = [r for r in data['parameters'] if r['pid']==30]
        self.assertEqual({'机身', '左平尾'}, {r['component'] for r in rows})
        self.assertTrue(all(r['b_mm']==200 and r['t_mm']==40 for r in rows))
        self.assertTrue(all(r['centroid_offset_max_mm']==200 for r in rows))
        self.assertEqual(1, len(model.rigid_elements))
        self.assertNotIn(400, {eid for ids in data['groups'].values() for eid in ids})

    def test_deleted_cap_metadata_is_filtered_and_current_sections_are_checked(self):
        model, roles, records = self.model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            role_rows = [dict(element_id=eid, sample_index=0, component=key[0],
                              owner_components=' '.join(key[1])) for eid, key in roles.items()]
            role_rows.append(dict(element_id=999, sample_index=0,
                                  component='internal_wing_spar_cap', owner_components='l_wing'))
            write_table(root/'roles.csv', role_rows)
            records[999] = dict(records[101], eid='999')
            write_table(root/'sections.csv', list(records.values()))
            selected, sections = load_labels(model, root/'roles.csv', root/'sections.csv')
            self.assertEqual({101, 102}, set(selected))
            self.assertEqual({101, 102}, set(sections))
            bad = list(records.values()); bad[0] = dict(bad[0], area_m2=.08)
            write_table(root/'sections.csv', bad)
            with self.assertRaisesRegex(ValueError, 'property mismatch'):
                load_labels(model, root/'roles.csv', root/'sections.csv')

    def test_equivalent_beam_dimensions_are_not_inferred(self):
        model, roles, records = self.model()
        roles = {eid: ('internal_fuselage_longeron', ('fuselage',)) for eid in roles}
        data = collect_data(model, roles, {})
        row = next(r for r in data['parameters'] if r['pid']==30)
        self.assertEqual('', row['b_mm'])
        self.assertEqual('', row['t_mm'])
        self.assertEqual('EXISTING_EQUIVALENT_PBEAM', row['property_source'])
        self.assertAlmostEqual(.008, row['area_m2'])

    def test_missing_role_added_mass_and_active_cap_are_not_silently_summarized(self):
        model, roles, records = self.model()
        with self.assertRaisesRegex(ValueError, 'Missing component role'):
            group_elements(model, {})
        roles[101] = ('internal_wing_spar_cap', ('l_wing',))
        with self.assertRaisesRegex(ValueError, 'independent cap'):
            group_elements(model, roles)
        model, roles, records = self.model()
        model.add_conm2(500, 1, 10.)
        with self.assertRaisesRegex(ValueError, 'added mass'):
            collect_data(model, roles, records)

    def test_units_and_csv_values_retain_native_properties(self):
        model, roles, records = self.model()
        data = collect_data(model, roles, records)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'parameters.csv'
            write_table(path, data['parameters'])
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            shell = next(r for r in rows if r['property_type']=='PSHELL')
            self.assertEqual(6., float(shell['thickness_mm']))
            beam = next(r for r in rows if r['pid']=='30')
            self.assertAlmostEqual(float(model.properties[30].j[0]), float(beam['j_m4']))
            self.assertAlmostEqual(float(beam['j_m4'])*model.materials[1].g, float(beam['gj_N_m2']))
            self.assertTrue(np.isfinite(data['mass']['inertia_cg_kg_m2']).all())

    def test_layout_summary_rows_are_not_treated_as_geometry_stations(self):
        model, _, _ = self.model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, key in [('wing_skeleton_summary.csv', 'chain'),
                              ('control_surface_box_summary.csv', 'component'),
                              ('tail_box_summary.csv', 'component')]:
                rows = [dict(station_index=str(i), **{key:'l_wing'},
                    front_lower_grid=1, front_upper_grid=2, rear_lower_grid=3,
                    rear_upper_grid=4) for i in (0, 1)]
                rows.append(dict(station_index='', **{key:'TOTAL'}, front_lower_grid='',
                                 front_upper_grid='', rear_lower_grid='', rear_upper_grid=''))
                write_table(root/name, rows)
            layouts = read_layouts(root, model)
            self.assertEqual(3, len(layouts))
            self.assertTrue(all(row['station_count']==2 for row in layouts))


if __name__ == '__main__':
    unittest.main()
