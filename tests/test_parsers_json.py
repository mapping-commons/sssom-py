"""Tests for the SSSOM/JSON parser."""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from typing import Any, Dict

from sssom.constants import CURIE_MAP, SUBJECT_TYPE
from sssom.parsers import parse_sssom_json, parse_sssom_table
from sssom.util import MappingSetDataFrame
from sssom.writers import write_json, write_table

FOO_URL = "https://example.org/foo/"
BAR_URL = "https://example.org/bar/"


def _make_doc(**extra: Any) -> Dict[str, Any]:
    """Make a minimal SSSOM/JSON document with one FOO to BAR mapping."""
    doc: Dict[str, Any] = {
        "mapping_set_id": "https://example.org/sets/test",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
        "mappings": [
            {
                "subject_id": "FOO:1",
                "predicate_id": "skos:exactMatch",
                "object_id": "BAR:1",
                "mapping_justification": "semapv:ManualMappingCuration",
            }
        ],
    }
    doc.update(extra)
    return doc


class TestParseJSONPrefixes(unittest.TestCase):
    """Test where the SSSOM/JSON parser reads prefix declarations from."""

    def _parse(self, doc: Dict[str, Any]) -> MappingSetDataFrame:
        with TemporaryDirectory() as directory:
            path = Path(directory).joinpath("test.sssom.json")
            path.write_text(json.dumps(doc))
            return parse_sssom_json(path)

    def _assert_foo_bar(self, msdf: MappingSetDataFrame) -> None:
        self.assertEqual(FOO_URL, msdf.converter.bimap["FOO"])
        self.assertEqual(BAR_URL, msdf.converter.bimap["BAR"])
        self.assertEqual(f"{FOO_URL}1", msdf.converter.expand("FOO:1"))
        self.assertNotIn(CURIE_MAP, msdf.metadata)
        self.assertEqual(1, len(msdf.df))

    def test_builtin_prefixes_only(self) -> None:
        """Test a document with neither a curie_map nor a @context."""
        doc = _make_doc()
        doc["mappings"][0]["subject_id"] = "owl:Thing"
        doc["mappings"][0]["object_id"] = "rdfs:Resource"
        msdf = self._parse(doc)
        self.assertEqual(1, len(msdf.df))
        self.assertEqual("owl:Thing", msdf.df["subject_id"][0])

    def test_curie_map_plain(self) -> None:
        """Test a curie_map in the plain prefix name to prefix URL form."""
        msdf = self._parse(_make_doc(curie_map={"FOO": FOO_URL, "BAR": BAR_URL}))
        self._assert_foo_bar(msdf)

    def test_curie_map_verbose(self) -> None:
        """Test a curie_map in the verbose form written by LinkML."""
        curie_map = {
            "FOO": {"prefix_name": "FOO", "prefix_url": FOO_URL},
            "BAR": {"prefix_url": BAR_URL},
        }
        msdf = self._parse(_make_doc(curie_map=curie_map))
        self._assert_foo_bar(msdf)

    def test_curie_map_verbose_list(self) -> None:
        """Test a curie_map given as a list of prefix objects."""
        curie_map = [
            {"prefix_name": "FOO", "prefix_url": FOO_URL},
            {"prefix_name": "BAR", "prefix_url": BAR_URL},
        ]
        msdf = self._parse(_make_doc(curie_map=curie_map))
        self._assert_foo_bar(msdf)

    def test_curie_map_verbose_name_mismatch(self) -> None:
        """Test that a verbose entry whose prefix_name differs from its key is rejected."""
        curie_map = {
            "FOO": {"prefix_name": "XFOO", "prefix_url": FOO_URL},
            "BAR": BAR_URL,
        }
        with self.assertRaises(ValueError):
            self._parse(_make_doc(curie_map=curie_map))

    def test_context_only(self) -> None:
        """Test prefixes declared in the @context only, as sssom-py writes them."""
        context = {"@vocab": "https://w3id.org/sssom/", "FOO": FOO_URL, "BAR": BAR_URL}
        msdf = self._parse(_make_doc(**{"@context": context}))
        self._assert_foo_bar(msdf)

    def test_context_url(self) -> None:
        """Test that a @context given as a URL is not fetched and does not break parsing."""
        doc = _make_doc(curie_map={"FOO": FOO_URL, "BAR": BAR_URL})
        doc["@context"] = "https://w3id.org/sssom/sssom.context.jsonld"
        self._assert_foo_bar(self._parse(doc))

    def test_curie_map_wins_over_context(self) -> None:
        """Test that the curie_map wins, with a warning, when the @context disagrees."""
        context = {"FOO": "https://example.org/other-foo/", "BAR": BAR_URL}
        doc = _make_doc(curie_map={"FOO": FOO_URL, "BAR": BAR_URL}, **{"@context": context})
        with self.assertLogs(level="WARNING") as logs:
            msdf = self._parse(doc)
        self._assert_foo_bar(msdf)
        self.assertTrue(any("FOO" in line and "curie_map" in line for line in logs.output))


class TestParseJSONSetLevelSlots(unittest.TestCase):
    """Test that slots set at mapping set level survive a TSV to JSON to TSV round trip."""

    def test_round_trip_set_level_enum(self) -> None:
        """Test an enum slot (subject_type) given at mapping set level."""
        tsv = dedent("""\
            #curie_map:
            #  FOO: https://example.org/foo/
            #  BAR: https://example.org/bar/
            #mapping_set_id: https://example.org/sets/test
            #license: https://creativecommons.org/publicdomain/zero/1.0/
            #subject_type: owl class
            subject_id\tpredicate_id\tobject_id\tmapping_justification
            FOO:1\tskos:exactMatch\tBAR:1\tsemapv:ManualMappingCuration
            FOO:2\tskos:exactMatch\tBAR:2\tsemapv:ManualMappingCuration
            """)
        msdf = parse_sssom_table(io.StringIO(tsv))
        with TemporaryDirectory() as directory:
            path = Path(directory).joinpath("test.sssom.json")
            with path.open("w") as file:
                write_json(msdf, file)
            unpropagated = parse_sssom_json(path, propagate=False)
            propagated = parse_sssom_json(path)

        self.assertEqual("owl class", unpropagated.metadata[SUBJECT_TYPE])
        self.assertEqual(["owl class", "owl class"], list(propagated.df[SUBJECT_TYPE]))
        self.assertNotIn(SUBJECT_TYPE, propagated.metadata)

        out = io.StringIO()
        write_table(unpropagated, out)
        self.assertIn("subject_type: owl class", out.getvalue())
