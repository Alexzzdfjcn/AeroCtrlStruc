from __future__ import annotations

import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from project_io.tecplot_reader import read_tecplot_surface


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


class TecplotReaderTest(unittest.TestCase):
    def test_reader_reorders_coordinates_to_x_side_up_convention(self) -> None:
        tecplot_text = """TITLE = "coord test"
VARIABLES = "X" "Y" "Z" "Pressure"
ZONE T="zoneA", N=3, E=1, ZONETYPE=FETRIANGLE, DATAPACKING=BLOCK, VARLOCATION=([4]=CELLCENTERED)
0.0 1.0 2.0
10.0 20.0 30.0
100.0 200.0 300.0
5.0
1 2 3
"""
        with _workspace_temp_dir("tec_reader_") as temp_dir:
            input_path = Path(temp_dir) / "sample.dat"
            input_path.write_text(tecplot_text, encoding="utf-8")

            dataset = read_tecplot_surface(input_path)

        zone = dataset.zones[0]
        self.assertEqual(
            [(0.0, 100.0, 10.0), (1.0, 200.0, 20.0), (2.0, 300.0, 30.0)],
            zone.nodes,
        )
        self.assertEqual([5.0], zone.pressures)
        self.assertEqual([(1, 2, 3)], zone.elements)


if __name__ == "__main__":
    unittest.main()
