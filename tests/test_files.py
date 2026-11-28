import json

import numpy as np

from glaucoma_project.shared.files import read_table, write_json


def test_write_json_turns_nan_and_infinity_into_null(tmp_path):
    path = tmp_path / "x.json"
    write_json(path, {"nan": float("nan"), "inf": np.float64("inf"), "n": np.int64(3), "p": tmp_path})
    assert json.loads(path.read_text()) == {"nan": None, "inf": None, "n": 3, "p": str(tmp_path)}


def test_read_table_keeps_empty_cells_as_empty_text(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("id,patient\na,\nb,p1\n")
    assert read_table(path).patient.tolist() == ["", "p1"]
