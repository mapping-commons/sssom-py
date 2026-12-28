"""Test for filtering MappingSetDataFrame columns."""

import importlib.util
import sys
import tempfile
import unittest
from os.path import join
from pathlib import Path
from typing import Any
from unittest import mock

from click.testing import CliRunner

from sssom.cli import filter as filter_command
from sssom.constants import PREDICATE_MODIFIER
from sssom.io import filter_file, run_sql_query
from sssom.parsers import parse_sssom_table
from tests.constants import data_dir

SMALL_TSV = """\
#curie_map:
#  x: "http://example.org/x/"
#  y: "http://example.org/y/"
#  HP: "http://purl.obolibrary.org/obo/HP_"
#  MP: "http://purl.obolibrary.org/obo/MP_"
#mapping_set_id: https://w3id.org/sssom/mapping/tests/data/small.tsv
#license: "https://creativecommons.org/publicdomain/zero/1.0/"
subject_id\tsubject_label\tpredicate_id\tobject_id\tmapping_justification\tconfidence
HP:0000001\tAll\tskos:exactMatch\tMP:0000001\tsemapv:ManualMappingCuration\t0.9
HP:0000002\tAbnormality of body height\tskos:exactMatch\tMP:0000002\tsemapv:LexicalMatching\t0.5
HP:0000003\tMulticystic kidney dysplasia\tskos:broadMatch\tMP:0000003\tsemapv:LexicalMatching\t
HP:0000010\tRecurrent urinary tract infections\tskos:narrowMatch\tMP:0000010\tsemapv:LexicalMatching\t1.0
x:a\tit's a label\tskos:exactMatch\ty:a\tsemapv:LexicalMatching\t0.8
"""

#: Filter arguments covering wildcards, exact values, case folding,
#: multiple values per column and several columns at once.
FILTER_CASES: list[dict[str, Any]] = [
    {"predicate_id": ("skos:exactMatch",)},
    {"predicate_id": ("SKOS:EXACTMATCH",)},
    {"predicate_id": ("skos:exactMatch", "skos:broadMatch")},
    {"subject_id": ("HP:%",)},
    {"subject_id": ("HP:000000_",)},
    {"subject_id": ("HP:%",), "predicate_id": ("skos:exactMatch",)},
    {"subject_label": ("%kidney%",)},
    {"subject_label": ("%KIDNEY%",)},
    {"confidence": ("0.%",)},
    {"confidence": ("1.0",)},
    {"object_id": ("nothing:%",)},
]


class TestFilter(unittest.TestCase):
    """A test case for filtering msdf columns."""

    def setUp(self) -> None:
        """Test up the test cases with the third basic example."""
        self.input = join(data_dir, "basic.tsv")
        self.prefixes = ["x", "y", "z"]
        self.predicates = ["owl:subClassOf", "skos:exactMatch", "skos:broadMatch"]
        self.validation_file = join(data_dir, "test_filter_sssom.tsv")
        self.directory = tempfile.TemporaryDirectory()
        self.small = Path(self.directory.name).joinpath("small.sssom.tsv")
        self.small.write_text(SMALL_TSV)

    def tearDown(self) -> None:
        """Remove the temporary directory."""
        self.directory.cleanup()

    def _subjects(self, **kwargs: Any) -> list[str]:
        return sorted(filter_file(input=str(self.small), **kwargs).df["subject_id"])

    def test_filter(self) -> None:
        """Test filtering of rows."""
        kwargs: dict[str, Any] = {"subject_id": ("x:%", "y:%"), "object_id": ("y:%", "z:%", "a:%")}
        filtered_msdf = filter_file(input=self.input, **kwargs)
        validation_msdf = parse_sssom_table(self.validation_file)

        # Drop empty columns since read_sssom_table drops them by default.
        filtered_df = filtered_msdf.df.drop(columns=[PREDICATE_MODIFIER])

        self.assertEqual(filtered_msdf.metadata, validation_msdf.metadata)
        self.assertEqual(filtered_msdf.prefix_map, validation_msdf.prefix_map)
        self.assertEqual(len(filtered_df), len(validation_msdf.df))
        self.assertEqual(
            sorted(zip(filtered_df["subject_id"], filtered_df["object_id"])),
            sorted(zip(validation_msdf.df["subject_id"], validation_msdf.df["object_id"])),
        )

    def test_filter_fail(self) -> None:
        """Pass invalid param to see if it fails."""
        kwargs: dict[str, Any] = {"subject_ids": ("x:%", "y:%"), "object_id": ("y:%", "z:%")}
        with self.assertRaises(ValueError):
            filter_file(input=self.input, **kwargs)

    def test_filter_patterns(self) -> None:
        """Test that patterns follow SQL LIKE semantics."""
        exact = ["HP:0000001", "HP:0000002", "x:a"]
        self.assertEqual(exact, self._subjects(predicate_id=("skos:exactMatch",)))
        # LIKE is case-insensitive for ASCII letters
        self.assertEqual(exact, self._subjects(predicate_id=("SKOS:exactmatch",)))
        # Without a wildcard, a pattern only matches the whole value
        self.assertEqual([], self._subjects(predicate_id=("skos:exact",)))
        # _ matches exactly one character
        self.assertEqual(
            ["HP:0000001", "HP:0000002", "HP:0000003"],
            self._subjects(subject_id=("HP:000000_",)),
        )
        # Values of one option are ORed, options are ANDed
        self.assertEqual(
            ["HP:0000001", "HP:0000002", "HP:0000003"],
            self._subjects(
                subject_id=("HP:%",), predicate_id=("skos:exactMatch", "skos:broadMatch")
            ),
        )
        # Regex metacharacters are taken literally
        self.assertEqual([], self._subjects(subject_id=("HP.%",)))
        # A quote in a pattern no longer breaks the generated query
        self.assertEqual(["x:a"], self._subjects(subject_label=("it's%",)))
        # Empty values never match
        self.assertEqual(["HP:0000001", "HP:0000002", "x:a"], self._subjects(confidence=("0.%",)))
        # Empty option tuples, as click passes for unused options, are ignored
        self.assertEqual(exact, self._subjects(predicate_id=("skos:exactMatch",), object_id=()))

    def test_filter_without_pansql(self) -> None:
        """Test that filtering works when the optional pansql module is not installed."""
        with mock.patch.dict(sys.modules, {"pansql": None}):
            msdf = filter_file(input=self.input, predicate_id=("rdfs:subClassOf",))
        self.assertEqual(1, len(msdf.df))

    def test_filter_cli_without_pansql(self) -> None:
        """Test that the filter command works when the optional pansql module is not installed."""
        out = Path(self.directory.name).joinpath("out.sssom.tsv")
        with mock.patch.dict(sys.modules, {"pansql": None}):
            result = CliRunner().invoke(
                filter_command,
                [str(self.small), "-o", str(out), "--predicate_id", "skos:exactMatch"],
            )
        self.assertEqual(0, result.exit_code, msg=result.output)
        self.assertEqual(
            ["HP:0000001", "HP:0000002", "x:a"],
            sorted(parse_sssom_table(out).df["subject_id"]),
        )

    @unittest.skipUnless(importlib.util.find_spec("pansql"), "pansql not installed")
    def test_filter_same_as_sql(self) -> None:
        """Test that filtering gives the same rows as the LIKE query it replaces."""
        for kwargs in FILTER_CASES:
            with self.subTest(kwargs=kwargs):
                where = " AND ".join(
                    "(" + " OR ".join(f"{k} LIKE '{p}'" for p in v) + ")" for k, v in kwargs.items()
                )
                query = f"SELECT * FROM df1 WHERE {where}"  # noqa: S608
                expected = run_sql_query(query, [str(self.small)])
                actual = filter_file(input=str(self.small), **kwargs)
                self.assertEqual(sorted(expected.df["subject_id"]), sorted(actual.df["subject_id"]))
