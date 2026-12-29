"""The statements about papers in the catalogue of the package are those of the records."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "reproductions"))

import catalogue


def test_the_catalogue_is_the_one_of_the_records():
    assert catalogue.CATALOGUE.read_text(encoding="utf-8") == catalogue.catalogue(), (
        "run python reproductions/catalogue.py"
    )


def test_every_file_that_it_names_is_there():
    for use in {x["use"] for x in catalogue.json.loads(catalogue.catalogue())}:
        assert use.startswith("from ") or (catalogue.HERE.parent / use).exists(), use
