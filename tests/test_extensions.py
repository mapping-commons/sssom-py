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
from sssom.parsers import (
    from_sssom_dataframe,
    from_sssom_json,
    parse_sssom_json,
    parse_sssom_table,
    to_mapping_set_document,
)
from sssom.util import invert_mappings
from sssom.validators import validate as validate_msdf
from sssom.writers import to_json, write_json, write_rdf, write_table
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
        """The defined extensions in the SSSOM 1.1 test file are kept, the undefined ones are not."""
        msdf = parse_sssom_table(data_dir / "sssom11-extensions.sssom.tsv")
        self.assertIn("ext_fooable", msdf.df.columns)
        self.assertNotIn("ext_undefined", msdf.df.columns)
        self.assertEqual({"true", "false"}, set(msdf.df["ext_fooable"]))
        self.assertEqual(79, msdf.metadata["ext_fooability_scale"])
        self.assertNotIn("ext_undefined", msdf.metadata)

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


#: Defined extensions with several type hints, on the mapping set and on mappings
TYPED_EXTENSION_TSV = """\
#curie_map:
#  EX: https://example.org/ex/
#mapping_set_id: https://example.org/set/typed
#license: https://creativecommons.org/publicdomain/zero/1.0/
#extension_definitions:
#  - slot_name: ext_flag
#    property: EX:flag
#    type_hint: xsd:boolean
#  - slot_name: ext_count
#    property: EX:count
#    type_hint: xsd:integer
#  - slot_name: ext_score
#    property: EX:score
#    type_hint: http://www.w3.org/2001/XMLSchema#double
#  - slot_name: ext_note
#    property: EX:note
#  - slot_name: ext_related
#    property: EX:related
#    type_hint: linkml:Uriorcurie
#  - slot_name: ext_set_version
#    property: EX:version
#    type_hint: xsd:integer
#  - slot_name: ext_set_reviewed
#    property: EX:reviewed
#    type_hint: xsd:boolean
#  - slot_name: ext_set_label
#    property: EX:label
#    type_hint: xsd:string
#ext_set_version: 3
#ext_set_reviewed: true
#ext_set_label: '12'
subject_id\tpredicate_id\tobject_id\tmapping_justification\text_flag\text_count\text_score\text_note\text_related
EX:1\tskos:exactMatch\tEX:2\tsemapv:ManualMappingCuration\ttrue\t42\t0.5\t42\tEX:9
EX:3\tskos:exactMatch\tEX:4\tsemapv:ManualMappingCuration\tfalse\t\t1.25\ta note\t
"""

#: A hand-written SSSOM/JSON set in the form the SSSOM/JSON specification gives
SPEC_STYLE_JSON = {
    "@context": {"EX": "https://example.org/ex/"},
    "@type": "MappingSet",
    "mapping_set_id": "https://example.org/set/spec",
    "license": "https://creativecommons.org/publicdomain/zero/1.0/",
    "extension_definitions": [
        {"slot_name": "ext_fooable", "property": "EX:isFooable", "type_hint": "xsd:boolean"},
        {
            "slot_name": "ext_fooability_scale",
            "property": "EX:fooabilityScale",
            "type_hint": "xsd:integer",
        },
        {
            "slot_name": "ext_weight",
            "property": "https://example.org/ex/weight",
            "type_hint": "http://www.w3.org/2001/XMLSchema#double",
        },
    ],
    "ext_fooability_scale": 79,
    "ext_undefined": "bar",
    "mappings": [
        {
            "@type": "Mapping",
            "subject_id": "EX:1",
            "predicate_id": "skos:exactMatch",
            "object_id": "EX:2",
            "mapping_justification": "semapv:ManualMappingCuration",
            "ext_fooable": True,
            "ext_weight": 0.75,
            "ext_undefined": "bar",
        },
        {
            "subject_id": "EX:3",
            "predicate_id": "skos:exactMatch",
            "object_id": "EX:4",
            "mapping_justification": "semapv:ManualMappingCuration",
            "ext_fooable": False,
        },
    ],
}


def _by_subject(mappings: list[dict[str, object]]) -> dict[object, dict[str, object]]:
    return {mapping["subject_id"]: mapping for mapping in mappings}


class TestJSON(unittest.TestCase):
    """Defined extension slots are written to and read from SSSOM/JSON."""

    def _write_spec_style_json(self) -> Path:
        path = Path(test_out_dir) / "extension_slots_spec_style.sssom.json"
        path.write_text(json.dumps(SPEC_STYLE_JSON, indent=2))
        return path

    def test_write_json_typed_values(self) -> None:
        """Extension values are written on the set and on the mappings, typed after their type hint."""
        msdf = parse_sssom_table(io.StringIO(TYPED_EXTENSION_TSV))
        with self.assertNoLogs("sssom", level="WARNING"):
            data = to_json(msdf)

        self.assertEqual(
            [definition["slot_name"] for definition in data["extension_definitions"]],
            [
                "ext_flag",
                "ext_count",
                "ext_score",
                "ext_note",
                "ext_related",
                "ext_set_version",
                "ext_set_reviewed",
                "ext_set_label",
            ],
        )
        self.assertEqual(
            {"slot_name": "ext_flag", "property": "EX:flag", "type_hint": "xsd:boolean"},
            data["extension_definitions"][0],
        )

        self.assertIs(type(data["ext_set_version"]), int)
        self.assertEqual(3, data["ext_set_version"])
        self.assertIs(True, data["ext_set_reviewed"])
        self.assertEqual("12", data["ext_set_label"])

        mappings = _by_subject(data["mappings"])
        first = mappings["EX:1"]
        self.assertIs(True, first["ext_flag"])
        self.assertIs(type(first["ext_count"]), int)
        self.assertEqual(42, first["ext_count"])
        self.assertEqual(0.5, first["ext_score"])
        self.assertEqual("42", first["ext_note"])
        self.assertEqual("EX:9", first["ext_related"])
        second = mappings["EX:3"]
        self.assertIs(False, second["ext_flag"])
        self.assertNotIn("ext_count", second)
        self.assertEqual(1.25, second["ext_score"])
        self.assertEqual("a note", second["ext_note"])
        self.assertNotIn("ext_related", second)

    def test_tsv_json_tsv_round_trip(self) -> None:
        """SSSOM/TSV to SSSOM/JSON and back keeps the definitions and the extension values."""
        msdf = parse_sssom_table(io.StringIO(TYPED_EXTENSION_TSV))
        tsv_before = io.StringIO()
        write_table(msdf, tsv_before)

        path = Path(test_out_dir) / "extension_slots_round_trip.sssom.json"
        write_json(msdf, path)
        msdf2 = parse_sssom_json(path)

        self.assertEqual(
            msdf.metadata["extension_definitions"], msdf2.metadata["extension_definitions"]
        )
        for slot in ("ext_set_version", "ext_set_reviewed", "ext_set_label"):
            self.assertEqual(msdf.metadata[slot], msdf2.metadata[slot], slot)

        # Sorted on their property
        extension_columns = ["ext_count", "ext_flag", "ext_note", "ext_related", "ext_score"]
        self.assertEqual(extension_columns, list(msdf2.df.columns[-5:]))
        before = parse_sssom_table(io.StringIO(tsv_before.getvalue())).df
        pd.testing.assert_frame_equal(before, msdf2.df)

        tsv_after = io.StringIO()
        write_table(msdf2, tsv_after)
        self.assertEqual(_header_row(tsv_before.getvalue()), _header_row(tsv_after.getvalue()))
        lines = [
            line
            for line in tsv_before.getvalue().splitlines()
            if line.startswith(("EX:", "# ext_set"))
        ]
        self.assertEqual(5, len(lines), tsv_before.getvalue())
        for line in lines:
            self.assertIn(line, tsv_after.getvalue().splitlines())

    def test_read_spec_style_json(self) -> None:
        """A hand-written SSSOM/JSON set keeps its defined extensions and drops the undefined ones."""
        path = self._write_spec_style_json()
        with self.assertLogs("sssom", level="WARNING") as logs:
            msdf = parse_sssom_json(path)

        self.assertEqual(
            SPEC_STYLE_JSON["extension_definitions"], msdf.metadata["extension_definitions"]
        )
        self.assertTrue(
            all(type(d) is dict for d in msdf.metadata["extension_definitions"]),
            msdf.metadata["extension_definitions"],
        )
        self.assertEqual(79, msdf.metadata["ext_fooability_scale"])
        self.assertNotIn("ext_undefined", msdf.metadata)

        df = msdf.df
        self.assertEqual(
            {"EX:1": "true", "EX:3": "false"}, dict(zip(df["subject_id"], df["ext_fooable"]))
        )
        self.assertEqual(
            {"EX:1": "0.75", "EX:3": ""}, dict(zip(df["subject_id"], df["ext_weight"]))
        )
        self.assertNotIn("ext_undefined", df.columns)

        undefined = [m for m in logs.output if "ext_undefined" in m]
        self.assertEqual(2, len(undefined), logs.output)
        self.assertTrue(any("1 mapping" in m for m in undefined), undefined)

    def test_cli_parse_json(self) -> None:
        """``sssom parse`` reads extension slots from SSSOM/JSON and writes them to SSSOM/TSV."""
        path = self._write_spec_style_json()
        output = Path(test_out_dir) / "extension_slots_spec_style.out.tsv"
        result = CliRunner().invoke(parse, [path.as_posix(), "-I", "json", "-o", output.as_posix()])
        self.assertEqual(0, result.exit_code, result.output)
        written = output.read_text()
        self.assertEqual(["ext_fooable", "ext_weight"], _header_row(written)[-2:])
        self.assertIn("ext_fooability_scale: 79", written)
        self.assertIn("\ttrue\t0.75", written)

    def test_json_round_trip(self) -> None:
        """Reading a hand-written SSSOM/JSON set and writing it again keeps the typed values."""
        msdf = parse_sssom_json(self._write_spec_style_json())
        data = to_json(msdf)
        self.assertEqual(79, data["ext_fooability_scale"])
        self.assertNotIn("ext_undefined", data)
        mappings = _by_subject(data["mappings"])
        self.assertIs(True, mappings["EX:1"]["ext_fooable"])
        self.assertEqual(0.75, mappings["EX:1"]["ext_weight"])
        self.assertIs(False, mappings["EX:3"]["ext_fooable"])
        self.assertNotIn("ext_weight", mappings["EX:3"])
        self.assertNotIn("ext_undefined", mappings["EX:1"])

    def test_composite_values_discarded(self) -> None:
        """Arrays and objects are not valid extension values, so the reader discards them."""
        doc = json.loads(json.dumps(SPEC_STYLE_JSON))
        doc["ext_fooability_scale"] = [79]
        doc["mappings"][0]["ext_weight"] = {"value": 0.75}
        with self.assertLogs("sssom", level="WARNING") as logs:
            msdf = from_sssom_json(doc, prefix_map={"EX": "https://example.org/ex/"})
        self.assertNotIn("ext_fooability_scale", msdf.metadata)
        # The only other value was in the second mapping, which has none
        self.assertNotIn("ext_weight", msdf.df.columns)
        self.assertEqual(["true", "false"], list(msdf.df["ext_fooable"]))
        self.assertTrue(any("ext_fooability_scale" in m for m in logs.output))
        self.assertTrue(any("ext_weight" in m for m in logs.output))

    def test_from_sssom_json_does_not_change_input(self) -> None:
        """Reading a JSON object does not remove the extension keys from the caller's object."""
        doc = json.loads(json.dumps(SPEC_STYLE_JSON))
        from_sssom_json(doc, prefix_map={"EX": "https://example.org/ex/"})
        self.assertEqual(SPEC_STYLE_JSON, doc)

    def test_write_invalid_typed_value(self) -> None:
        """A value that does not fit its type hint is written as a string, with a warning."""
        text = TYPED_EXTENSION_TSV.replace("\t42\t0.5\t", "\tmany\t0.5\t")
        msdf = parse_sssom_table(io.StringIO(text))
        with self.assertLogs("sssom", level="WARNING") as logs:
            data = to_json(msdf)
        self.assertEqual("many", _by_subject(data["mappings"])["EX:1"]["ext_count"])
        self.assertTrue(any("ext_count" in m for m in logs.output), logs.output)


class TestOtherFormats(unittest.TestCase):
    """Formats that do not support extensions yet drop them without failing."""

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
