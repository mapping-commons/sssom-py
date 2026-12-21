"""Tests for non-standard slots ("extensions") in mapping records."""

import io
import json
import unittest
from pathlib import Path

import click
import pandas as pd
from click.testing import CliRunner

from sssom.cli import convert, invert, parse, sort, validate
from sssom.constants import SchemaValidationType
from sssom.parsers import from_sssom_dataframe, parse_sssom_table, to_mapping_set_document
from sssom.util import invert_mappings
from sssom.validators import validate as validate_msdf
from sssom.writers import write_json, write_rdf, write_table
from tests.constants import data_dir, test_out_dir

#: The example from https://github.com/mapping-commons/sssom-py/issues/583
EXTENSION_TSV = """\
#curie_map:
#  EX: https://example.org/ex/
#  skos: http://www.w3.org/2004/02/skos/core#
#  semapv: https://w3id.org/semapv/vocab/
#mapping_set_id: https://example.org/set/ext
#license: https://creativecommons.org/publicdomain/zero/1.0/
#extension_definitions:
#  - slot_name: target_domain_id
#    property: EX:target_domain_id
#    type_hint: http://www.w3.org/2001/XMLSchema#string
subject_id\tpredicate_id\tobject_id\tmapping_justification\ttarget_domain_id
EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\tObservation
EX:3\tskos:exactMatch\tEX:4\tsemapv:ManualMappingCuration\tMeasurement
"""

HEADER = """\
#curie_map:
#  EX: https://example.org/ex/
#mapping_set_id: https://example.org/set/ext
#license: https://creativecommons.org/publicdomain/zero/1.0/
"""


def _parse(text: str) -> "pd.DataFrame":
    return parse_sssom_table(io.StringIO(text)).df


def _write(text: str) -> str:
    msdf = parse_sssom_table(io.StringIO(text))
    out = io.StringIO()
    write_table(msdf, out)
    return out.getvalue()


def _header_row(tsv: str) -> list[str]:
    return next(line for line in tsv.splitlines() if not line.startswith("#")).split("\t")


class TestDefinedExtensions(unittest.TestCase):
    """Defined extension slots survive a SSSOM/TSV round trip."""

    def test_parse_keeps_defined_extension(self) -> None:
        """A column declared in extension_definitions is kept by the parser."""
        df = _parse(EXTENSION_TSV)
        self.assertIn("target_domain_id", df.columns)
        self.assertEqual(
            {"EX:1": "Observation", "EX:3": "Measurement"},
            dict(zip(df["subject_id"], df["target_domain_id"])),
        )

    def test_round_trip(self) -> None:
        """Parsing, writing and parsing again keeps the extension column and its values."""
        written = _write(EXTENSION_TSV)
        self.assertEqual("target_domain_id", _header_row(written)[-1])
        self.assertIn(
            "EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\tObservation", written
        )
        self.assertIn(
            "EX:3\tskos:exactMatch\tEX:4\tsemapv:ManualMappingCuration\tMeasurement", written
        )
        df = _parse(written)
        self.assertEqual(["Observation", "Measurement"], list(df["target_domain_id"]))

    def test_extension_without_property(self) -> None:
        """A definition without a property, or with a built-in xsd type hint, is valid."""
        text = (
            HEADER
            + "#extension_definitions:\n"
            + "#  - slot_name: ext_score\n"
            + "#    type_hint: xsd:integer\n"
            + "subject_id\tpredicate_id\tobject_id\tmapping_justification\text_score\n"
            + "EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\t42\n"
        )
        df = _parse(text)
        self.assertEqual(["42"], list(df["ext_score"]))

    def test_empty_values(self) -> None:
        """Mappings without a value for an extension slot keep an empty cell."""
        text = EXTENSION_TSV.replace("\tMeasurement", "\t")
        df = _parse(text)
        self.assertEqual(
            {"EX:1": "Observation", "EX:3": ""},
            dict(zip(df["subject_id"], df["target_domain_id"])),
        )

    def test_columns_sorted_on_property(self) -> None:
        """Extension columns come after the standard ones, sorted on their property."""
        text = (
            HEADER
            + "#extension_definitions:\n"
            + "#  - slot_name: ext_a\n"
            + "#    property: EX:zzz\n"
            + "#  - slot_name: ext_b\n"
            + "#    property: EX:aaa\n"
            + "ext_a\tsubject_id\text_b\tpredicate_id\tobject_id\tmapping_justification\tsubject_label\n"
            + "A\tEX:1\tB\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\tone\n"
        )
        self.assertEqual(
            [
                "subject_id",
                "subject_label",
                "predicate_id",
                "object_id",
                "mapping_justification",
                "ext_b",
                "ext_a",
            ],
            _header_row(_write(text)),
        )

    def test_sssom11_test_file(self) -> None:
        """The defined mapping-level extension in the SSSOM 1.1 test file is kept, the undefined one is not."""
        msdf = parse_sssom_table(data_dir / "sssom11-extensions.sssom.tsv")
        self.assertIn("ext_fooable", msdf.df.columns)
        self.assertNotIn("ext_undefined", msdf.df.columns)
        self.assertEqual({"true", "false"}, set(msdf.df["ext_fooable"]))

    def test_from_sssom_dataframe_meta(self) -> None:
        """Extensions declared through ``meta`` are kept, with values in their SSSOM/TSV form."""
        df = pd.DataFrame(
            {
                "subject_id": ["EX:1", "EX:3"],
                "predicate_id": ["skos:exactMatch", "skos:exactMatch"],
                "object_id": ["EX:2", "EX:4"],
                "mapping_justification": ["semapv:ManualMappingCuration"] * 2,
                "PartTypeName": ["COMPONENT", "SYSTEM"],
                "subject_dangling": [True, False],
            }
        )
        meta = {
            "mapping_set_id": "https://example.org/set/ext",
            "license": "https://creativecommons.org/publicdomain/zero/1.0/",
            "extension_definitions": [
                {
                    "slot_name": "PartTypeName",
                    "property": "EX:PartTypeName",
                    "type_hint": "http://www.w3.org/2001/XMLSchema#string",
                },
                {
                    "slot_name": "subject_dangling",
                    "property": "EX:subject_dangling",
                    "type_hint": "http://www.w3.org/2001/XMLSchema#boolean",
                },
            ],
        }
        msdf = from_sssom_dataframe(df, prefix_map={"EX": "https://example.org/ex/"}, meta=meta)
        self.assertEqual(["COMPONENT", "SYSTEM"], list(msdf.df["PartTypeName"]))
        self.assertEqual(["true", "false"], list(msdf.df["subject_dangling"]))

    def test_from_sssom_dataframe_numbers(self) -> None:
        """Integers in a column with a missing value, which pandas makes floats, keep no ``.0``."""
        df = pd.DataFrame(
            {
                "subject_id": ["EX:1", "EX:3", "EX:5"],
                "predicate_id": ["skos:exactMatch"] * 3,
                "object_id": ["EX:2", "EX:4", "EX:6"],
                "mapping_justification": ["semapv:ManualMappingCuration"] * 3,
                "ext_count": [42, None, 7],
                "ext_ratio": [0.5, 1.0, None],
            }
        )
        self.assertEqual("float64", str(df["ext_count"].dtype))
        meta = {
            "mapping_set_id": "https://example.org/set/ext",
            "license": "https://creativecommons.org/publicdomain/zero/1.0/",
            "extension_definitions": [
                {"slot_name": "ext_count", "type_hint": "xsd:integer"},
                {"slot_name": "ext_ratio", "type_hint": "xsd:double"},
            ],
        }
        msdf = from_sssom_dataframe(df, prefix_map={"EX": "https://example.org/ex/"}, meta=meta)
        self.assertEqual(["42", "", "7"], list(msdf.df["ext_count"]))
        self.assertEqual(["0.5", "1", ""], list(msdf.df["ext_ratio"]))

    def test_invert(self) -> None:
        """Inverted mappings keep the values of their extension slots."""
        df = _parse(EXTENSION_TSV)
        for merge_inverted in (True, False):
            with self.subTest(merge_inverted=merge_inverted):
                inverted = invert_mappings(df, merge_inverted=merge_inverted)
                self.assertEqual(
                    {"EX:2": "Observation", "EX:4": "Measurement"},
                    {
                        s: v
                        for s, v in zip(inverted["subject_id"], inverted["target_domain_id"])
                        if s in ("EX:2", "EX:4")
                    },
                )
                self.assertEqual(4 if merge_inverted else 2, len(inverted))

    def test_invert_extension_named_like_subject_slot(self) -> None:
        """An extension slot whose name starts with subject is kept as it is."""
        text = (
            HEADER
            + "#extension_definitions:\n"
            + "#  - slot_name: subject_dangling\n"
            + "#    property: EX:subject_dangling\n"
            + "subject_id\tpredicate_id\tobject_id\tmapping_justification\tsubject_dangling\n"
            + "EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\ttrue\n"
        )
        inverted = invert_mappings(_parse(text), merge_inverted=False)
        self.assertEqual(["EX:2"], list(inverted["subject_id"]))
        self.assertEqual(["true"], list(inverted["subject_dangling"]))


class TestUndefinedAndInvalidExtensions(unittest.TestCase):
    """Columns without a valid definition are discarded, as the specification requires."""

    def test_undefined_column_discarded_with_warning(self) -> None:
        """A non-standard column without a definition is dropped, and the warning says so."""
        text = EXTENSION_TSV.replace(
            "\ttarget_domain_id\n", "\ttarget_domain_id\tundefined_col\n"
        ).replace("\tObservation\n", "\tObservation\tfoo\n")
        with self.assertLogs("sssom", level="WARNING") as logs:
            df = _parse(text)
        self.assertNotIn("undefined_col", df.columns)
        self.assertIn("target_domain_id", df.columns)
        messages = [m for m in logs.output if "undefined_col" in m]
        self.assertEqual(1, len(messages))
        self.assertIn("discarded", messages[0])
        self.assertIn("non-empty values: 1", messages[0])
        self.assertFalse(any("target_domain_id" in m for m in logs.output))

    def test_invalid_definitions_ignored(self) -> None:
        """Definitions the specification says to ignore do not keep their column."""
        cases = {
            "not an NCName": ("ext:bad", "#  - slot_name: 'ext:bad'\n"),
            "unexpected key": ("ext_bad", "#  - slot_name: ext_bad\n#    comment: hello\n"),
            "unresolvable property": (
                "ext_bad",
                "#  - slot_name: ext_bad\n#    property: UNKNOWN:bad\n",
            ),
            "standard slot name": (
                "subject_label",
                "#  - slot_name: subject_label\n#    property: EX:label\n",
            ),
        }
        for name, (slot, definition) in cases.items():
            with self.subTest(name=name):
                text = (
                    HEADER
                    + "#extension_definitions:\n"
                    + definition
                    + f"subject_id\tpredicate_id\tobject_id\tmapping_justification\t{slot}\n"
                    + "EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\tvalue\n"
                )
                with self.assertLogs("sssom", level="WARNING"):
                    df = _parse(text)
                if slot == "subject_label":
                    # A standard slot stays a standard slot
                    self.assertEqual(["value"], list(df[slot]))
                else:
                    self.assertNotIn(slot, df.columns)


class TestOtherFormats(unittest.TestCase):
    """Formats that do not support extensions yet drop them without failing."""

    def test_json(self) -> None:
        """Writing SSSOM/JSON drops extension slots with a warning."""
        msdf = parse_sssom_table(io.StringIO(EXTENSION_TSV))
        out = io.StringIO()
        with self.assertLogs("sssom", level="WARNING") as logs:
            write_json(msdf, out)
        data = json.loads(out.getvalue())
        self.assertEqual(2, len(data["mappings"]))
        self.assertNotIn("target_domain_id", data["mappings"][0])
        self.assertTrue(any("target_domain_id" in m for m in logs.output))

    def test_parse_does_not_warn(self) -> None:
        """Parsing a set with a defined extension, and converting it to a document, logs no warning."""
        with self.assertNoLogs(level="WARNING"):
            msdf = parse_sssom_table(io.StringIO(EXTENSION_TSV))
            to_mapping_set_document(msdf)

    def test_json_schema_validation_warns(self) -> None:
        """JSON schema validation warns that it does not check the extension slots."""
        msdf = parse_sssom_table(io.StringIO(EXTENSION_TSV))
        with self.assertLogs("sssom", level="WARNING") as logs:
            validate_msdf(msdf, [SchemaValidationType.JsonSchema], fail_on_error=False)
        self.assertTrue(any("target_domain_id" in m for m in logs.output))

    def test_rdf(self) -> None:
        """Writing SSSOM/RDF does not fail on extension columns."""
        msdf = parse_sssom_table(io.StringIO(EXTENSION_TSV))
        out = io.StringIO()
        write_rdf(msdf, out)
        self.assertIn("skos:exactMatch", out.getvalue())


class TestExtensionsCLI(unittest.TestCase):
    """Defined extension slots survive the command line tools."""

    def setUp(self) -> None:
        """Write the example file."""
        self.input = Path(test_out_dir) / "extension_slots.sssom.tsv"
        self.input.write_text(EXTENSION_TSV)

    def _run(self, command: click.Command, args: list[str]) -> str:
        output = Path(test_out_dir) / f"extension_slots_{command.name}.out.tsv"
        result = CliRunner().invoke(
            command, [self.input.as_posix(), *args, "-o", output.as_posix()]
        )
        self.assertEqual(0, result.exit_code, result.output)
        return output.read_text()

    def test_parse(self) -> None:
        """``sssom parse`` keeps the extension column."""
        written = self._run(parse, [])
        self.assertEqual("target_domain_id", _header_row(written)[-1])
        self.assertIn("\tObservation", written)
        self.assertIn("\tMeasurement", written)

    def test_convert(self) -> None:
        """``sssom convert`` to SSSOM/TSV keeps the extension column."""
        written = self._run(convert, ["-O", "tsv"])
        self.assertEqual("target_domain_id", _header_row(written)[-1])
        self.assertIn("\tObservation", written)

    def test_sort(self) -> None:
        """``sssom sort`` keeps the extension column."""
        written = self._run(sort, [])
        self.assertEqual("target_domain_id", _header_row(written)[-1])
        self.assertIn("\tMeasurement", written)

    def test_invert(self) -> None:
        """``sssom invert`` keeps the extension values of the inverted mappings."""
        written = self._run(invert, [])
        self.assertEqual("target_domain_id", _header_row(written)[-1])
        self.assertIn("EX:2\tskos:exactMatch\tEX:1\tsemapv:MappingInversion\tObservation", written)
        self.assertIn("EX:4\tskos:exactMatch\tEX:3\tsemapv:MappingInversion\tMeasurement", written)

    def test_validate(self) -> None:
        """``sssom validate`` accepts a set with a defined extension."""
        result = CliRunner().invoke(validate, [self.input.as_posix()])
        self.assertEqual(0, result.exit_code, result.output)
