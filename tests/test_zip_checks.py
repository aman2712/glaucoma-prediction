import io
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_chaksu import image_id, mask_problem, votes_agree  # noqa: E402
from check_papila import outline_problem  # noqa: E402
from check_report import CheckReport, repeated  # noqa: E402


def test_a_failed_check_stops_with_an_error_but_a_warning_does_not(capsys):
    report = CheckReport(examples=2)
    report.check("odd sizes", ["a", "b", "c"], warning=True)
    report.finish()
    assert "Examples (up to 2): a; b" in capsys.readouterr().out
    report.check("missing labels", ["x"])
    with pytest.raises(SystemExit):
        report.finish()


def test_repeated_lists_only_items_seen_twice():
    assert repeated(["a", "b", "a", "c"]) == ["a"]


def test_label_table_names_are_reduced_to_the_photo_id():
    assert image_id("Image101.jpg-Image101-1.jpg") == "image101"
    with pytest.raises(ValueError):
        image_id("no extension")


def test_the_votes_must_agree_with_the_group_decision():
    row = {f"Expert.{i}": "NORMAL" for i in range(1, 6)} | {"Majority Decision": "NORMAL"}
    assert votes_agree(row)
    assert not votes_agree(row | {"Majority Decision": "GLAUCOMA SUSPECT"})
    assert not votes_agree(row | {"Expert.1": "UNGRADED"})


def black_and_white(size=(4, 4)):
    mask = Image.new("L", size, 0)
    mask.putpixel((1, 1), 255)
    return mask


def test_a_mask_must_be_black_and_white_and_the_photo_size():
    assert mask_problem(black_and_white(), (4, 4)) == ""
    assert "size" in mask_problem(black_and_white(), (5, 5))
    grey = black_and_white()
    grey.putpixel((2, 2), 100)
    assert "black and white" in mask_problem(grey, (4, 4))
    assert "empty" in mask_problem(Image.new("L", (4, 4), 0), (4, 4))


def zip_with(name, text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return zipfile.ZipFile(buffer)


def test_an_outline_must_enclose_an_area_inside_the_photo():
    square = "1 1\n3 1\n3 3\n1 3\n"
    assert outline_problem(zip_with("o.txt", square), "o.txt", (5, 5)) == ""
    assert "outside" in outline_problem(zip_with("o.txt", square), "o.txt", (3, 3))
    assert "did not open" in outline_problem(zip_with("o.txt", square), "o.txt", None)
    assert "area" in outline_problem(zip_with("o.txt", "0 0\n1 1\n2 2\n"), "o.txt", (5, 5))
