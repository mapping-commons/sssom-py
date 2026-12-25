"""SSSOM parsers."""

from __future__ import annotations

import copy
import datetime
import gzip
import io
import itertools as itt
import json
import logging as _logging
import os.path
import typing
from collections import ChainMap, Counter
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    TextIO,
    Tuple,
    Union,
    cast,
)
from xml.dom import Node, minidom
from xml.dom.minidom import Document, Element

import curies
import numpy as np
import pandas as pd
import requests
import yaml
from curies import Converter, ReferenceTuple
from curies.dataframe import (
    get_df_curies_index,
    get_df_prefixes_index,
    get_filter_df_by_curies_index,
    get_filter_df_by_prefixes_index,
)
from linkml_runtime.loaders.json_loader import JSONLoader
from pandas.errors import EmptyDataError
from rdflib import Graph
from sssom_schema import EntityTypeEnum, Mapping, MappingSet
from typing_extensions import Literal, TypeAlias

from sssom.constants import (
    CONFIDENCE,
    CURIE_MAP,
    DEFAULT_MAPPING_PROPERTIES,
    EXTENSION_DEFINITIONS,
    LICENSE,
    MAPPING_JUSTIFICATION,
    MAPPING_JUSTIFICATION_UNSPECIFIED,
    MAPPING_SET_ID,
    OBJECT_ID,
    OBJECT_LABEL,
    OBJECT_SOURCE,
    OBJECT_SOURCE_ID,
    OBO_HAS_DB_XREF_URI,
    OWL_EQUIV_CLASS_URI,
    PREDICATE_ID,
    RDF_TYPE,
    RDF_TYPE_URI,
    RDFS_SUBCLASS_OF,
    SKOS_BROAD_MATCH,
    SKOS_BROAD_MATCH_URI,
    SKOS_EXACT_MATCH,
    SKOS_EXACT_MATCH_URI,
    SKOS_NARROW_MATCH,
    SKOS_NARROW_MATCH_URI,
    SUBJECT_ID,
    SUBJECT_LABEL,
    SUBJECT_SOURCE,
    SUBJECT_SOURCE_ID,
    MetadataType,
    PathOrIO,
    _get_sssom_schema_object,
    get_default_metadata,
)

from .context import ConverterHint, _get_built_in_prefix_map, ensure_converter
from .rdf_internal import MappingSetRDFConverter
from .sssom_document import MappingSetDocument
from .util import (
    SSSOM_DEFAULT_RDF_SERIALISATION,
    ExtensionLiteral,
    MappingSetDataFrame,
    _get_defined_extensions,
    get_file_extension,
    get_prefixes_used_in_metadata,
    is_multivalued_slot,
    propagate_condensed_slots,
    raise_for_bad_path,
    safe_compress,
    to_mapping_set_dataframe,
)

logging = _logging.getLogger(__name__)


# * *******************************************************
# Parsers (from file)


def _open_input(p: PathOrIO) -> TextIO:
    """Transform a URL, a filepath (from pathlib), or a string (with file contents) to a StringIO object.

    :param p: A string representing a URL, a filepath, or file contents, or a Path object
        representing a filepath.

    :returns: A StringIO object containing the input data.
    """
    # if we passed an IO object, return it back directly
    if not isinstance(p, (str, Path)):
        return p

    if isinstance(p, str) and (p.startswith("http://") or p.startswith("https://")):
        # It's a URL
        data = requests.get(p, timeout=30).content
        # TODO handle gzipped remote content
        return io.StringIO(data.decode("utf-8"))

    # squash a path to a string so we don't have to duplicate logic below
    if isinstance(p, Path):
        p = p.as_posix()

    if "\n" in p or "\r" in p:
        # It's string data
        return io.StringIO(p)

    if not os.path.exists(p):
        raise FileNotFoundError(f"file does not exist: {p}")

    if p.endswith(".gz"):
        with gzip.open(p, "rt") as file:
            file_content = file.read()
        return io.StringIO(file_content)
    else:
        # It's a local file path
        with open(p, "r") as file:
            file_content = file.read()
        return io.StringIO(file_content)


def _read_pandas_and_metadata(
    file_path: Union[str, Path, TextIO], sep: Optional[str] = None
) -> tuple[pd.DataFrame, MetadataType]:
    """Read a tabular data file by wrapping func:`pd.read_csv` to handles comment lines correctly.

    :param file_path: The file path or stream to read
    :param sep: File separator for pandas

    :returns: A pair of a dataframe and metadata dictionary
    """
    if sep is None:
        sep = _infer_separator(file_path) or "\t"

    if isinstance(file_path, (str, Path)):
        raise_for_bad_path(file_path)

    stream = _open_input(file_path)

    # consume from the top of the stream until there's no more preceding #
    header_yaml = ""
    while (line := stream.readline()).startswith("#"):
        line = line.lstrip("#").rstrip()
        if not line:
            continue
        header_yaml += line + "\n"

    sssom_metadata = yaml.safe_load(header_yaml) if header_yaml else {}

    # The first line that doesn't start with a # is assumed
    # to be the header, so we split it with the inferred separator
    names = line.strip().split(sep)

    try:
        # pandas can keep going and read from the same stream that we already have
        df = pd.read_csv(stream, sep=sep, dtype=str, engine="python", header=None, names=names)
    except EmptyDataError as e:
        logging.warning(f"Seems like the dataframe is empty: {e}")
        df = pd.DataFrame(
            columns=[
                SUBJECT_ID,
                SUBJECT_LABEL,
                PREDICATE_ID,
                OBJECT_ID,
                MAPPING_JUSTIFICATION,
            ]
        )
    else:
        df.fillna("", inplace=True)

    return df, sssom_metadata


EXTENSION_TO_SEP: dict[ExtensionLiteral, str] = {"tsv": "\t", "csv": ","}


def _infer_separator(file: PathOrIO) -> Optional[str]:
    r"""Infer the CSV separator from a file path or IO object.

    :param file: the file path

    :returns: the separator symbols as a string, e.g. '\t'
    """
    extension = get_file_extension(file)
    if extension is None:
        return None
    return EXTENSION_TO_SEP[extension]


def _is_check_valid_extension_slot(slot_name: str, meta: MetadataType) -> bool:
    extension_definitions = meta.get("extension_definitions", [])
    return any(
        "property" in entry and entry.get("slot_name") == slot_name
        for entry in extension_definitions
    )


def _is_irregular_metadata(metadata_list: List[Dict[str, Any]]) -> bool:
    fail_metadata = False
    for m in metadata_list:
        for key in m:
            if key not in _get_sssom_schema_object().mapping_set_slots:
                if not _is_check_valid_extension_slot(key, m):
                    logging.warning(
                        f"Metadata key '{key}' is not a standard SSSOM mapping set metadata field. See "
                        f"https://mapping-commons.github.io/sssom/spec-model/#non-standard-slots on how to "
                        f"specify additional, non-standard fields in a SSSOM file."
                    )
                    fail_metadata = True
    return fail_metadata


def _check_redefined_builtin_prefixes(
    sssom_metadata: MetadataType, meta: MetadataType, prefix_map: ConverterHint | None = None
) -> bool:
    # There are three ways in which prefixes can be communicated, so we will check all of them
    # This is a bit overly draconian, as in the end, only the highest priority one gets picked
    # But since this only constitues a (logging) warning, I think its worth reporting
    builtin_converter = _get_built_in_prefix_map()
    sssom_metadata_converter = _get_converter_pop_replace_curie_map(sssom_metadata)
    meta_converter = _get_converter_pop_replace_curie_map(meta)
    prefix_map_converter = ensure_converter(prefix_map, use_defaults=False)
    is_valid_prefixes = True

    for converter in [sssom_metadata_converter, meta_converter, prefix_map_converter]:
        for builtin_prefix, builtin_uri in builtin_converter.bimap.items():
            if builtin_prefix in converter.bimap:
                if builtin_uri != converter.bimap[builtin_prefix]:
                    logging.warning(
                        f"A built-in prefix ({builtin_prefix}) was provided, "
                        f"but the provided URI expansion ({converter.bimap[builtin_prefix]}) does not correspond "
                        f"to the required URI expansion: {builtin_uri}. The prefix will be ignored."
                    )
                    is_valid_prefixes = False
            # NOTE during refactor replace the following line by https://github.com/biopragmatics/curies/pull/136
            reverse_bimap = {value: key for key, value in builtin_converter.bimap.items()}
            if builtin_uri in reverse_bimap:
                if builtin_prefix != reverse_bimap[builtin_uri]:
                    logging.warning(
                        f"A built-in URI namespace ({builtin_uri}) was used in (one of) the provided prefix map(s), "
                        f"but the provided prefix ({reverse_bimap[builtin_uri]}) does not correspond to the "
                        f"standard prefix: {builtin_prefix}. The prefix will be ignored."
                    )
                    is_valid_prefixes = False
    return is_valid_prefixes


def _fail_in_strict_parsing_mode(is_valid_built_in_prefixes: bool, is_valid_metadata: bool) -> None:
    report = ""
    if not is_valid_built_in_prefixes:
        report += "STRONG WARNING: The prefix map provided contains built-in prefixes that were redefined.+\n"
    if not is_valid_metadata:
        report += (
            "STRONG WARNING: The metadata provided contains non-standard and undefined metadata.+\n"
        )

    if report:
        raise ValueError(report)


def _get_converter_pop_replace_curie_map(sssom_metadata: MetadataType) -> curies.Converter:
    """Pop CURIE_MAP from sssom_metadata, process it, and restore it if it existed.

    :param sssom_metadata: The metadata dictionary.

    :returns: A Converter object created from the CURIE_MAP.
    """
    curie_map = sssom_metadata.pop(CURIE_MAP, {})

    # Process the popped value
    sssom_metadata_converter = Converter.from_prefix_map(curie_map)

    # Reinsert CURIE_MAP if it was present
    if curie_map:
        sssom_metadata[CURIE_MAP] = curie_map

    return sssom_metadata_converter


def parse_sssom_table(
    file_path: PathOrIO,
    prefix_map: ConverterHint | None = None,
    meta: Optional[MetadataType] = None,
    *,
    strict: bool = False,
    sep: Optional[str] = None,
    propagate: bool = True,
    **kwargs: Any,
) -> MappingSetDataFrame:
    """Parse a SSSOM CSV or TSV file.

    :param file_path: A file path, URL, or I/O object that contains SSSOM encoded in TSV
    :param prefix_map: A prefix map or :class:`curies.Converter` used to validate prefixes, CURIEs,
        and IRIs appearing in the SSSOM TSV
    :param meta: Additional document-level metadata for the SSSOM TSV document that is not contained
        within the document itself. For example, this may come from a companion SSSOM YAML file.
    :param strict: If true, fail parsing on redefined built-in prefixes, non-standard metadata,
        mappings without a justification, and mappings that are not well-formed. Otherwise,
        mappings without a justification get ``semapv:UnspecifiedMatching``, mappings that are
        not well-formed are dropped, and both are recorded in
        :attr:`MappingSetDataFrame.parse_problems`.
    :param sep: The seperator. If not given, inferred from file name
    :param propagate: If true, propagate all condensed slots.
    :param kwargs: Additional keyword arguments (unhandled)

    :returns: A parsed dataframe wrapper object
    """
    if kwargs:
        logging.warning("unhandled keyword arguments passed: %s", kwargs)

    df, sssom_metadata = _read_pandas_and_metadata(file_path, sep)
    if meta is None:
        meta = {}

    is_valid_built_in_prefixes = _check_redefined_builtin_prefixes(sssom_metadata, meta, prefix_map)
    is_valid_metadata = not _is_irregular_metadata([sssom_metadata, meta])

    if strict:
        _fail_in_strict_parsing_mode(is_valid_built_in_prefixes, is_valid_metadata)

    # The priority order for combining prefix maps are:
    #  1. Built-in prefix map
    #  2. Internal prefix map inside the document
    #  3. Prefix map passed through this function inside the ``meta``
    #  4. Prefix map passed through this function to ``prefix_map`` (handled with ensure_converter)
    converter = curies.chain(
        [
            _get_built_in_prefix_map(),
            Converter.from_prefix_map(sssom_metadata.pop(CURIE_MAP, {})),
            Converter.from_prefix_map(meta.pop(CURIE_MAP, {})),
            ensure_converter(prefix_map, use_defaults=False),
        ]
    )

    # The priority order for combining metadata is:
    #  1. Metadata appearing in the SSSOM document
    #  2. Metadata passed through ``meta`` to this function
    #  3. Default metadata
    combine_meta = dict(
        ChainMap(
            sssom_metadata,
            meta,
            get_default_metadata(),
        )
    )

    if propagate:
        propagate_condensed_slots(df, combine_meta)

    msdf = from_sssom_dataframe(df, prefix_map=converter, meta=combine_meta)
    if strict and msdf.parse_problems:
        raise ValueError("\n".join(msdf.parse_problems))
    return msdf


def parse_csv(*args: Any, **kwargs: Any) -> MappingSetDataFrame:
    """Parse a SSSOM CSV file, forwarding arguments to :func:`parse_sssom_table`."""
    kwargs["sep"] = ","
    return parse_sssom_table(*args, **kwargs)


def parse_tsv(*args: Any, **kwargs: Any) -> MappingSetDataFrame:
    """Parse a SSSOM TSV file, forwarding arguments to :func:`parse_sssom_table`."""
    kwargs["sep"] = "\t"
    return parse_sssom_table(*args, **kwargs)


def parse_sssom_rdf(
    file_path: Union[str, Path],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    serialisation: str = SSSOM_DEFAULT_RDF_SERIALISATION,
    propagate: bool = True,
    **kwargs: Any,
    # mapping_predicates: Optional[List[str]] = None,
) -> MappingSetDataFrame:
    """Parse a TSV to a :class:`MappingSetDocument` to a :class:`MappingSetDataFrame`."""
    raise_for_bad_path(file_path)

    g = Graph()
    g.parse(file_path, format=serialisation)

    # Initialize meta if it's None
    if meta is None:
        meta = {}

    # The priority order for combining prefix maps are:
    #  1. Built-in prefix map
    #  2. Internal prefix map inside the document
    #  3. Prefix map passed through this function inside the ``meta``
    #  4. Prefix map passed through this function to ``prefix_map`` (handled with ensure_converter)
    converter = curies.chain(
        [
            _get_built_in_prefix_map(),
            Converter.from_rdflib(g),
            Converter.from_prefix_map(meta.pop(CURIE_MAP, {})),
            ensure_converter(prefix_map, use_defaults=False),
        ]
    )
    msdf = from_sssom_rdf(g, prefix_map=converter, meta=meta)
    if propagate:
        msdf.propagate()
    # df: pd.DataFrame = msdf.df
    # if mapping_predicates and not df.empty():
    #     msdf.df = df[df["predicate_id"].isin(mapping_predicates)]
    return msdf


def parse_sssom_json(
    file_path: Union[str, Path],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    propagate: bool = True,
    **kwargs: Any,
) -> MappingSetDataFrame:
    """Parse a TSV to a :class:`MappingSetDocument` to a :class:`MappingSetDataFrame`."""
    raise_for_bad_path(file_path)

    with open(file_path) as json_file:
        jsondoc = json.load(json_file)

    # Initialize meta if it's None
    if meta is None:
        meta = {}

    # The priority order for combining prefix maps are:
    #  1. Built-in prefix map
    #  2. Internal prefix map inside the document
    #  3. Prefix map passed through this function inside the ``meta``
    #  4. Prefix map passed through this function to ``prefix_map`` (handled with ensure_converter)
    converter = curies.chain(
        [
            _get_built_in_prefix_map(),
            Converter.from_jsonld(file_path),
            Converter.from_prefix_map(meta.pop(CURIE_MAP, {})),
            ensure_converter(prefix_map, use_defaults=False),
        ]
    )

    msdf = from_sssom_json(jsondoc=jsondoc, prefix_map=converter, meta=meta)
    if propagate:
        msdf.propagate()
    return msdf


# Import methods from external file formats


def parse_obographs_json(
    file_path: Union[str, Path],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    mapping_predicates: Optional[List[str]] = None,
    propagate: bool = False,
) -> MappingSetDataFrame:
    """Parse an obographs file as a JSON object and translates it into a MappingSetDataFrame.

    :param file_path: The path to the obographs file
    :param prefix_map: an optional prefix map
    :param meta: an optional dictionary of metadata elements
    :param mapping_predicates: an optional list of mapping predicates that should be extracted
    :param propagate: If true, propagate all condensed slots.

    :returns: A SSSOM MappingSetDataFrame
    """
    raise_for_bad_path(file_path)

    converter, meta = _get_prefix_map_and_metadata(prefix_map=prefix_map, meta=meta)

    with open(file_path) as json_file:
        jsondoc = json.load(json_file)

    msdf = from_obographs(
        jsondoc,
        prefix_map=converter,
        meta=meta,
        mapping_predicates=mapping_predicates,
    )
    if propagate:
        msdf.propagate()
    return msdf


def _get_prefix_map_and_metadata(
    prefix_map: ConverterHint = None, meta: Optional[MetadataType] = None
) -> Tuple[Converter, MetadataType]:
    if meta is None:
        meta = get_default_metadata()
    converter = curies.chain(
        [
            _get_built_in_prefix_map(),
            Converter.from_prefix_map(meta.pop(CURIE_MAP, {})),
            ensure_converter(prefix_map, use_defaults=False),
        ]
    )
    return converter, meta


def _address_multivalued_slot(k: str, v: str) -> Union[str, List[str]]:
    if isinstance(v, str) and is_multivalued_slot(k):
        # IF k is multivalued, then v = List[values]
        return [s.strip() for s in v.split("|")]
    else:
        return v


def _init_mapping_set(meta: Optional[MetadataType]) -> MappingSet:
    _metadata = dict(ChainMap(meta or {}, get_default_metadata()))
    mapping_set = MappingSet(mapping_set_id=_metadata[MAPPING_SET_ID], license=_metadata[LICENSE])
    _set_metadata_in_mapping_set(mapping_set=mapping_set, metadata=meta)
    return mapping_set


def _get_mapping_dict(row: pd.Series, mapping_slots: typing.Set[str]) -> Dict[str, Any]:
    """Generate a mapping dictionary from a given row of data, keeping only standard slots."""
    # Populate the mapping dictionary with key-value pairs from the row,
    # only if the value exists, is not NaN, and the key is in the schema's mapping slots.
    # The value could be a string or a list and is handled accordingly via _address_multivalued_slot().

    mdict: dict[str, str | list[str]] = {
        k: _address_multivalued_slot(k, v)
        for k, v in row.to_dict().items()
        if v and pd.notna(v) and k in mapping_slots
    }
    return mdict


def _is_empty_extension_value(value: Any) -> bool:
    if isinstance(value, str):
        return not value
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _format_extension_value(value: Any) -> str:
    """Turn the value of an extension slot into its SSSOM/TSV form."""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        # pandas turns a column of integers with a missing value into floats
        return str(int(value))
    return str(value)


def _is_composite_value(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, dict))


def _get_set_extension_values(
    metadata: MetadataType, extension_slots: typing.Iterable[str]
) -> Dict[str, Any]:
    """Get the values of the set-level extension slots from the metadata of a mapping set.

    Composite values (lists and dictionaries) are not allowed for extension slots, see
    https://mapping-commons.github.io/sssom/spec-model/#restrictions-on-the-values-of-extension-slots,
    so they are discarded with a warning.
    """
    rv: Dict[str, Any] = {}
    for slot in extension_slots:
        value = metadata.get(slot)
        if _is_composite_value(value):
            logging.warning(
                f"Extension slot '{slot}' of the mapping set was discarded: its value is not "
                f"a single value"
            )
        elif not _is_empty_extension_value(value):
            rv[slot] = value
    return rv


def _warn_non_standard_columns(
    df: pd.DataFrame,
    mapping_slots: typing.Set[str],
    extension_slots: typing.Collection[str],
    keep_extensions: bool,
    extension_log_level: int = _logging.WARNING,
) -> None:
    """Log a message for each non-standard column that does not make it into the mapping set.

    Undefined columns are logged as a warning, extension slots at ``extension_log_level``.
    """
    for column in df.columns:
        if column in mapping_slots or (keep_extensions and column in extension_slots):
            continue
        count = sum(not _is_empty_extension_value(value) for value in df[column])
        if column in extension_slots:
            logging.log(
                extension_log_level,
                f"Extension slot '{column}' is left out (non-empty values: {count}): "
                f"Mapping objects, and so JSON schema validation, do not support extension "
                f"slots yet",
            )
        else:
            logging.warning(
                f"Column '{column}' was discarded (non-empty values: {count}): it is neither a "
                f"standard SSSOM slot nor an extension defined in {EXTENSION_DEFINITIONS}"
            )


def parse_alignment_xml(
    file_path: Union[str, Path],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    mapping_predicates: Optional[List[str]] = None,
    propagate: bool = False,
) -> MappingSetDataFrame:
    """Parse a TSV -> MappingSetDocument -> MappingSetDataFrame."""
    raise_for_bad_path(file_path)

    converter, meta = _get_prefix_map_and_metadata(prefix_map=prefix_map, meta=meta)
    logging.info("Loading from alignment API")
    xmldoc = minidom.parse(Path(file_path).resolve().as_posix())
    msdf = from_alignment_minidom(
        xmldoc,
        prefix_map=converter,
        meta=meta,
        mapping_predicates=mapping_predicates,
    )
    if propagate:
        msdf.propagate()
    return msdf


# Readers (from object)


def from_sssom_dataframe(
    df: pd.DataFrame,
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
) -> MappingSetDataFrame:
    """Convert a dataframe to a MappingSetDataFrame.

    Columns for extension slots defined in the ``extension_definitions`` of the metadata are kept,
    after the standard columns. Their values are turned into strings in their SSSOM/TSV form.
    Other non-standard columns are discarded with a warning. Values of defined extension slots
    in the metadata are kept as they are, unless they are lists or dictionaries.

    :param df: A mappings dataframe
    :param prefix_map: A prefix map
    :param meta: A metadata dictionary

    :returns: MappingSetDataFrame
    """
    converter = ensure_converter(prefix_map)

    # Need to revisit this solution.
    # This is to address: A value is trying to be set on a copy of a slice from a DataFrame
    if CONFIDENCE in df.columns:
        df.replace({CONFIDENCE: r"^\s*$"}, np.nan, regex=True, inplace=True)

    problems: List[str] = []
    defined_extensions = _get_defined_extensions(meta or {}, converter)
    extension_slots = [slot for slot in defined_extensions if slot in df.columns]
    extension_values: List[Dict[str, str]] = []
    mapping_set = _get_mapping_set_from_df(
        df=df,
        meta=meta,
        problems=problems,
        extension_slots=extension_slots,
        extension_values=extension_values,
    )
    doc = MappingSetDocument(mapping_set=mapping_set, converter=converter)
    msdf = MappingSetDataFrame.from_mapping_set_document(
        doc, extension_values=pd.DataFrame(extension_values, columns=extension_slots)
    )
    msdf.metadata.update(_get_set_extension_values(meta or {}, defined_extensions))
    msdf.parse_problems = problems
    return msdf


def from_sssom_rdf(
    g: Graph,
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
) -> MappingSetDataFrame:
    """Convert an SSSOM RDF graph into a SSSOM data table.

    :param g: the Graph (rdflib)
    :param prefix_map: A dictionary containing the prefix map, defaults to None
    :param meta: Potentially additional metadata, defaults to None

    :returns: MappingSetDataFrame object
    """
    converter = ensure_converter(prefix_map)

    # The priority order for combining metadata is:
    #  1. Metadata appearing in the SSSOM document
    #  2. Metadata passed through ``meta`` to this function
    #  3. Default metadata

    # We prepare a default dictionary with (2) and (3), which will be
    # automatically combined with the metadata extracted from the RDF
    # graph by the RDF converter.
    combine_meta = dict(
        ChainMap(
            meta or {},
            get_default_metadata(),
        )
    )

    return MappingSetRDFConverter().msdf_from_rdf(g, curie_converter=converter, meta=combine_meta)


def from_sssom_json(
    jsondoc: Union[str, dict[str, Any], TextIO],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
) -> MappingSetDataFrame:
    """Load a mapping set dataframe from a JSON object.

    Extension slots defined in the ``extension_definitions`` of the set are kept, as metadata
    for those on the mapping set and as columns for those on mappings. Other non-standard keys,
    and extension values that are JSON arrays or objects, are discarded with a warning.

    :param jsondoc: JSON document
    :param prefix_map: Prefix map
    :param meta: metadata used to augment the metadata existing in the mapping set

    :returns: MappingSetDataFrame object
    """
    converter = ensure_converter(prefix_map)

    # The loader removes empty values and JSON-LD keys from a dictionary in place
    data = cast(
        Dict[str, Any],
        JSONLoader().load_as_dict(copy.deepcopy(jsondoc) if isinstance(jsondoc, dict) else jsondoc),
    )
    set_metadata = dict(ChainMap({k: v for k, v in data.items() if k != "mappings"}, meta or {}))
    defined_extensions = _get_defined_extensions(set_metadata, converter)
    set_extension_values = _get_set_extension_values(set_metadata, defined_extensions)
    extension_values = _pop_json_extensions(data, defined_extensions)

    mapping_set = cast(MappingSet, JSONLoader().load(source=data, target_class=MappingSet))

    # The priority order for combining metadata is:
    #  1. Metadata appearing in the SSSOM document
    #  2. Metadata passed through ``meta`` to this function
    #  3. Default metadata

    # As the Metadata appearing in the SSSOM document is already parsed by LinkML
    # we only need to overwrite the metadata from 2 and 3 if it is not present
    combine_meta = dict(
        ChainMap(
            meta or {},
            get_default_metadata(),
        )
    )

    _set_metadata_in_mapping_set(mapping_set, metadata=combine_meta, overwrite=False)
    mapping_set_document = MappingSetDocument(mapping_set=mapping_set, converter=converter)
    extension_slots = [
        slot for slot in defined_extensions if any(slot in values for values in extension_values)
    ]
    msdf = MappingSetDataFrame.from_mapping_set_document(
        mapping_set_document,
        extension_values=pd.DataFrame(extension_values, columns=extension_slots),
    )
    if EXTENSION_DEFINITIONS in msdf.metadata:
        # Plain dictionaries, as read from SSSOM/TSV, rather than ExtensionDefinition objects
        msdf.metadata[EXTENSION_DEFINITIONS] = copy.deepcopy(set_metadata[EXTENSION_DEFINITIONS])
    msdf.metadata.update(set_extension_values)
    return msdf


def _pop_json_extensions(
    data: Dict[str, Any], extension_slots: typing.Collection[str]
) -> List[Dict[str, str]]:
    """Remove the non-standard keys from a SSSOM/JSON mapping set and from its mappings.

    Undefined keys, and values of extension slots that are JSON arrays or objects, are discarded
    with a warning.

    :param data: A SSSOM/JSON mapping set, without JSON-LD keys. It is changed in place.
    :param extension_slots: The slot names of the defined extensions.

    :returns: The values of the extension slots of each mapping, in their SSSOM/TSV form, in the
        order of the mappings.
    """
    schema = _get_sssom_schema_object()
    for key in [key for key in data if key not in schema.mapping_set_slots]:
        if key not in extension_slots:
            logging.warning(
                f"Key '{key}' of the mapping set was discarded: it is neither a standard SSSOM "
                f"slot nor an extension defined in {EXTENSION_DEFINITIONS}"
            )
        del data[key]

    mapping_slots = set(schema.mapping_slots)
    undefined: Counter[str] = Counter()
    composite: Counter[str] = Counter()
    extension_values: List[Dict[str, str]] = []
    mappings = data.get("mappings")
    if not isinstance(mappings, list):
        return extension_values
    # The loader drops empty mappings, so drop those that only had non-standard keys here, to
    # keep the extension values in line with the mappings
    kept_mappings = []
    for mapping in mappings:
        if not isinstance(mapping, dict):
            kept_mappings.append(mapping)
            extension_values.append({})
            continue
        values: Dict[str, str] = {}
        for key in [key for key in mapping if key not in mapping_slots]:
            value = mapping.pop(key)
            if key not in extension_slots:
                undefined[key] += 1
            elif _is_composite_value(value):
                composite[key] += 1
            else:
                values[key] = _format_extension_value(value)
        if mapping:
            kept_mappings.append(mapping)
            extension_values.append(values)
    data["mappings"] = kept_mappings
    for key, count in undefined.items():
        logging.warning(
            f"Key '{key}' was discarded from {count} mapping(s): it is neither a standard SSSOM "
            f"slot nor an extension defined in {EXTENSION_DEFINITIONS}"
        )
    for key, count in composite.items():
        logging.warning(
            f"Extension slot '{key}' was discarded from {count} mapping(s): its value is not a "
            f"single value"
        )
    return extension_values


def from_alignment_minidom(
    dom: Document,
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    mapping_predicates: Optional[List[str]] = None,
) -> MappingSetDataFrame:
    """Read a minidom Document object.

    :param dom: XML (minidom) object
    :param prefix_map: A prefix map
    :param meta: Optional meta data
    :param mapping_predicates: Optional list of mapping predicates to extract

    :returns: MappingSetDocument

    :raises ValueError: for alignment format: xml element said, but not set to yes. Only XML is
        supported!
    """
    converter = ensure_converter(prefix_map)
    ms = _init_mapping_set(meta)
    mlist: List[Mapping] = []
    # bad_attrs = {}

    if not mapping_predicates:
        mapping_predicates = DEFAULT_MAPPING_PROPERTIES

    alignments = dom.getElementsByTagName("Alignment")
    for n in alignments:
        for e in n.childNodes:
            if e.nodeType == Node.ELEMENT_NODE:
                node_name = e.nodeName
                if node_name == "map":
                    cell = e.getElementsByTagName("Cell")
                    for c_node in cell:
                        mdict: Dict[str, Any] = _cell_element_values(
                            c_node, converter, mapping_predicates=mapping_predicates
                        )
                        _add_valid_mapping_to_list(mdict, mlist)

                elif node_name == "xml":
                    if e.firstChild.nodeValue != "yes":  # type: ignore[union-attr]
                        raise ValueError(
                            "Alignment format: xml element said, but not set to yes. Only XML is supported!"
                        )
                elif node_name == "onto1":
                    ms[SUBJECT_SOURCE_ID] = e.firstChild.nodeValue  # type: ignore[union-attr]
                elif node_name == "onto2":
                    ms[OBJECT_SOURCE_ID] = e.firstChild.nodeValue  # type: ignore[union-attr]
                elif node_name == "uri1":
                    ms[SUBJECT_SOURCE] = e.firstChild.nodeValue  # type: ignore[union-attr]
                elif node_name == "uri2":
                    ms[OBJECT_SOURCE] = e.firstChild.nodeValue  # type: ignore[union-attr]

    ms.mappings = mlist
    mapping_set_document = MappingSetDocument(mapping_set=ms, converter=converter)
    return to_mapping_set_dataframe(mapping_set_document)


def _get_obographs_predicate_id(obographs_predicate: str) -> str:
    if obographs_predicate == "is_a":
        return RDFS_SUBCLASS_OF
    return obographs_predicate


def from_obographs(
    jsondoc: Dict[str, Any],
    prefix_map: ConverterHint = None,
    meta: Optional[MetadataType] = None,
    mapping_predicates: Optional[List[str]] = None,
) -> MappingSetDataFrame:
    """Convert a obographs json object to an SSSOM data frame.

    :param jsondoc: The JSON object representing the ontology in obographs format
    :param prefix_map: The prefix map to be used
    :param meta: Any additional metadata that needs to be added to the resulting SSSOM data frame,
        defaults to None
    :param mapping_predicates: Optional list of mapping predicates to extract

    :returns: An SSSOM data frame (MappingSetDataFrame)

    :raises Exception: When there is no CURIE
    """
    converter = ensure_converter(prefix_map)
    ms = _init_mapping_set(meta)
    mlist: List[Mapping] = []

    if not mapping_predicates:
        mapping_predicates = DEFAULT_MAPPING_PROPERTIES

    graphs = jsondoc.get("graphs")
    if not graphs:
        raise Exception("No graphs element in obographs file, wrong format?")

    #: A dictionary of node URIs to node labels
    labels: Mapping[str, str] = {
        node["id"]: node.get("lbl")
        for graph in graphs
        for node in graph.get("nodes", [])
        if node.get("lbl")
    }

    for graph in graphs:
        for node in graph.get("nodes", []):
            meta = node.get("meta")
            if not meta:
                continue

            node_uri = node["id"]
            if OBO_HAS_DB_XREF_URI in mapping_predicates:
                for xref in meta.get("xrefs", []):
                    mdict = _make_mdict(
                        node_uri, OBO_HAS_DB_XREF_URI, xref["val"], converter, labels
                    )
                    _add_valid_mapping_to_list(mdict, mlist)

            for value in meta.get("basicPropertyValues", []):
                predicate_uri = value["pred"]
                if predicate_uri not in mapping_predicates:
                    continue
                mdict = _make_mdict(node_uri, predicate_uri, value["val"], converter, labels)
                _add_valid_mapping_to_list(mdict, mlist)

        for edge in graph.get("edges", []):
            predicate_uri = _get_obographs_predicate_id(edge["pred"])
            if predicate_uri not in mapping_predicates:
                continue
            mdict = _make_mdict(edge["sub"], predicate_uri, edge["obj"], converter, labels)
            _add_valid_mapping_to_list(mdict, mlist)

        if OWL_EQUIV_CLASS_URI in mapping_predicates:
            for equivalents in graph.get("equivalentNodesSets", []):
                node_uris = equivalents.get("nodeIds")
                if not node_uris:
                    continue
                for subject_uri, object_uri in itt.product(node_uris, repeat=2):
                    if subject_uri == object_uri:
                        continue
                    mdict = _make_mdict(
                        subject_uri, OWL_EQUIV_CLASS_URI, object_uri, converter, labels
                    )
                    _add_valid_mapping_to_list(mdict, mlist)

    ms.mappings = mlist
    mdoc = MappingSetDocument(mapping_set=ms, converter=converter)
    return to_mapping_set_dataframe(mdoc)


def _make_mdict(
    subject_id: str,
    predicate_id: str,
    object_id: str,
    converter: Converter,
    labels: typing.Mapping[str, str],
) -> dict[str, Any]:
    mdict = {
        MAPPING_JUSTIFICATION: MAPPING_JUSTIFICATION_UNSPECIFIED,
    }
    try:
        subject_curie = safe_compress(subject_id, converter)
    except ValueError as e:
        logging.debug("could not parse subject %s - %s", subject_id, e)
    else:
        mdict[SUBJECT_ID] = subject_curie

    try:
        predicate_curie = safe_compress(predicate_id, converter)
    except ValueError as e:
        logging.debug("could not parse predicate %s - %s", predicate_id, e)
    else:
        mdict[PREDICATE_ID] = predicate_curie

    try:
        object_curie = safe_compress(object_id, converter)
    except ValueError as e:
        logging.debug("could not parse object %s - %s", object_id, e)
    else:
        mdict[OBJECT_ID] = object_curie

    if subject_id in labels:
        mdict[SUBJECT_LABEL] = labels[subject_id]
    if object_id in labels:
        mdict[OBJECT_LABEL] = labels[object_id]
    return mdict


# All from_* take as an input a python object (data frame, json, etc.) and return a MappingSetDataFrame
# All read_* take as an input a file handle and return a MappingSetDataFrame (usually wrapping a from_* method)


PARSING_FUNCTIONS: typing.Mapping[str, Callable[..., MappingSetDataFrame]] = {
    "csv": parse_sssom_table,
    "tsv": parse_sssom_table,
    "obographs-json": parse_obographs_json,
    "alignment-api-xml": parse_alignment_xml,
    "json": parse_sssom_json,
    "rdf": parse_sssom_rdf,
}


def get_parsing_function(
    input_format: Optional[str], filename: str
) -> Callable[..., MappingSetDataFrame]:
    """Return appropriate parser function based on input format of file.

    :param input_format: File format
    :param filename: Filename

    :returns: Appropriate 'read' function

    :raises ValueError: Unknown file format
    """
    if input_format is None:
        input_format = get_file_extension(filename) or "tsv"
    func = PARSING_FUNCTIONS.get(input_format)
    if func is None:
        raise ValueError(f"Unknown input format: {input_format}")
    return func


def _swap_object_subject(mapping: Mapping) -> Mapping:
    members = [
        attr.replace("subject_", "")
        for attr in dir(mapping)
        if not callable(getattr(mapping, attr))
        and not attr.startswith("__")
        and attr.startswith("subject_")
    ]
    for var in members:
        subject_val = getattr(mapping, "subject_" + var)
        object_val = getattr(mapping, "object_" + var)
        setattr(mapping, "subject_" + var, object_val)
        setattr(mapping, "object_" + var, subject_val)
    return mapping


def _set_metadata_in_mapping_set(
    mapping_set: MappingSet, metadata: Optional[MetadataType] = None, overwrite: bool = True
) -> None:
    if metadata is None:
        logging.info("Tried setting metadata but none provided.")
    else:
        for k, v in metadata.items():
            if k != CURIE_MAP:
                if (
                    hasattr(mapping_set, k)
                    and getattr(mapping_set, k) is not None
                    and not overwrite
                ):
                    continue
                mapping_set[k] = _address_multivalued_slot(k, v)


def _cell_element_values(
    cell_node: Element, converter: Converter, mapping_predicates: typing.Collection[str]
) -> Dict[str, Any]:
    mdict: Dict[str, Any] = {}
    for child in cell_node.childNodes:
        if child.nodeType == Node.ELEMENT_NODE:
            try:
                if child.nodeName == "entity1":
                    mdict[SUBJECT_ID] = safe_compress(child.getAttribute("rdf:resource"), converter)
                elif child.nodeName == "entity2":
                    mdict[OBJECT_ID] = safe_compress(child.getAttribute("rdf:resource"), converter)
                elif child.nodeName == "measure":
                    if child.firstChild is None:
                        logging.warning("child has no grandchild")
                    else:
                        mdict[CONFIDENCE] = child.firstChild.nodeValue
                elif child.nodeName == "relation":
                    if child.firstChild is None:
                        logging.warning("child has no grandchild")
                    else:
                        relation = child.firstChild.nodeValue
                        if (relation == "=") and (SKOS_EXACT_MATCH_URI in mapping_predicates):
                            mdict[PREDICATE_ID] = SKOS_EXACT_MATCH
                        elif (relation == "<") and (SKOS_BROAD_MATCH_URI in mapping_predicates):
                            mdict[PREDICATE_ID] = SKOS_BROAD_MATCH
                        elif (relation == ">") and (SKOS_NARROW_MATCH_URI in mapping_predicates):
                            mdict[PREDICATE_ID] = SKOS_NARROW_MATCH
                        # elif (relation == "%") and (SOMETHING in mapping_predicates)
                        #     # Incompatible.
                        #     pass
                        # elif (relation == "HasInstance") and (SOMETHING in mapping_predicates):
                        #     pass
                        elif (relation == "InstanceOf") and (RDF_TYPE_URI in mapping_predicates):
                            mdict[PREDICATE_ID] = RDF_TYPE
                        else:
                            logging.warning(f"{relation} not a recognised relation type.")
                else:
                    logging.warning(f"Unsupported alignment api element: {child.nodeName}")
            except ValueError as e:
                logging.warning(e)

    mdict[MAPPING_JUSTIFICATION] = MAPPING_JUSTIFICATION_UNSPECIFIED
    return mdict


# The following methods dont really belong in the parser package..


def to_mapping_set_document(
    msdf: MappingSetDataFrame,
    *,
    warn_extensions: bool = False,
    extension_values: Optional[List[Dict[str, str]]] = None,
) -> MappingSetDocument:
    """Convert a MappingSetDataFrame to a MappingSetDocument.

    :param msdf: A mapping set dataframe
    :param warn_extensions: Mapping objects cannot hold extension slots, so they are left out,
        unless ``extension_values`` is given. If true, log a warning for each of them, otherwise
        a debug message. Callers whose output loses the extension values, such as the JSON
        schema validation, should set it.
    :param extension_values: If given, the values of the mapping-level extension slots of each
        mapping in the document are appended to it, as a dictionary from slot name to value in
        its SSSOM/TSV form, in the order of the mappings.

    :returns: A mapping set document
    """
    extension_slots = _get_defined_extensions(msdf.metadata, msdf.converter, warn=False)
    ms = _get_mapping_set_from_df(
        df=msdf.df,
        meta=msdf.metadata,
        extension_slots=[slot for slot in extension_slots if slot in msdf.df.columns],
        extension_values=extension_values,
        extension_log_level=_logging.WARNING if warn_extensions else _logging.DEBUG,
    )
    return MappingSetDocument(mapping_set=ms, converter=msdf.converter)


def _get_mapping_set_from_df(
    df: pd.DataFrame,
    meta: Optional[MetadataType] = None,
    problems: Optional[List[str]] = None,
    *,
    extension_slots: typing.Collection[str] = (),
    extension_values: Optional[List[Dict[str, str]]] = None,
    extension_log_level: int = _logging.WARNING,
) -> MappingSet:
    """Build a mapping set from a dataframe.

    :param df: A mappings dataframe
    :param meta: A metadata dictionary
    :param problems: If given, the problems worked around while building the mapping set are
        appended to it: mappings without a justification, and mappings dropped because they are
        not well-formed. Data rows are numbered from 1, not counting the metadata block and
        the header.
    :param extension_slots: The columns of the dataframe that are defined extension slots.
    :param extension_values: If given, the values of the extension slots of each mapping added
        to the mapping set are appended to it, as a dictionary from slot name to value, since
        the mapping objects cannot hold them. If not given, extension slots are left out.
    :param extension_log_level: The level of the message logged for each extension slot that is
        left out.

    :returns: A mapping set
    """
    mapping_set = _init_mapping_set(meta)

    mapping_slots = set(_get_sssom_schema_object().mapping_slots)
    _warn_non_standard_columns(
        df,
        mapping_slots,
        extension_slots,
        keep_extensions=extension_values is not None,
        extension_log_level=extension_log_level,
    )

    has_justification_column = MAPPING_JUSTIFICATION in df.columns
    if problems is not None and not has_justification_column and len(df):
        problems.append(f"The {MAPPING_JUSTIFICATION} column is missing")

    # A loop rather than df.apply(), which calls its function once with an empty row when the
    # dataframe has no rows, and so reported a mapping that does not exist (#707).
    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        mdict = _get_mapping_dict(row, mapping_slots)
        if problems is not None and has_justification_column and MAPPING_JUSTIFICATION not in mdict:
            problems.append(f"Mapping in data row {row_number} has no {MAPPING_JUSTIFICATION}")
        try:
            mapping_set.mappings.append(_mapping_from_dict(mdict))
        except ValueError as e:
            _warn_dropped_mapping(mdict, e)
            if problems is not None:
                problems.append(
                    f"Mapping in data row {row_number} is not well-formed and was dropped: {e}"
                )
            continue
        if extension_values is not None:
            extension_values.append(
                {
                    slot: _format_extension_value(row[slot])
                    for slot in extension_slots
                    if not _is_empty_extension_value(row[slot])
                }
            )

    return mapping_set


SplitMethod: TypeAlias = Literal["disjoint-indexes", "dense-indexes"]


def split_dataframe(
    msdf: MappingSetDataFrame,
    method: SplitMethod | None = None,
) -> Dict[str, MappingSetDataFrame]:
    """Group the mapping set dataframe into several subdataframes by prefix.

    :param msdf: MappingSetDataFrame object

    :returns: Mapping object

    :raises RuntimeError: DataFrame object within MappingSetDataFrame is None
    """
    subject_prefixes = set(msdf.df[SUBJECT_ID].str.split(":", n=1, expand=True)[0])
    object_prefixes = set(msdf.df[OBJECT_ID].str.split(":", n=1, expand=True)[0])
    relations = set(msdf.df[PREDICATE_ID])
    return split_dataframe_by_prefix(
        msdf=msdf,
        subject_prefixes=subject_prefixes,
        object_prefixes=object_prefixes,
        relations=relations,
        method=method,
    )


def _get_split_key(subject_prefix: str, relation_luid: str, object_prefix: str) -> str:
    split = f"{subject_prefix.lower()}_{relation_luid.lower()}_{object_prefix.lower()}"
    return split


def split_dataframe_by_prefix(
    msdf: MappingSetDataFrame,
    subject_prefixes: Iterable[str],
    object_prefixes: Iterable[str],
    relations: Iterable[str],
    *,
    method: SplitMethod | None = None,
) -> Dict[str, MappingSetDataFrame]:
    """Split a mapping set dataframe by prefix.

    :param msdf: An SSSOM MappingSetDataFrame
    :param subject_prefixes: a list of prefixes pertaining to the subject
    :param object_prefixes: a list of prefixes pertaining to the object
    :param relations: a list of relations of interest
    :param method: The method for calculating splits

    :returns: a dict of SSSOM data frame names to MappingSetDataFrame
    """
    if method is None:
        return _split_dataframe_by_prefix_old(
            msdf,
            subject_prefixes=subject_prefixes,
            object_prefixes=object_prefixes,
            relations=relations,
        )

    predicates: List[ReferenceTuple] = []
    for relation in relations:
        if reference_tuple := msdf.converter.parse_curie(relation):
            predicates.append(reference_tuple)
        else:
            logging.warning("invalid relation CURIE for dataframe split: %s", relation)

    rr = _help_split_dataframe_by_prefix(
        msdf.df,
        subject_prefixes=subject_prefixes,
        predicates=predicates,
        object_prefixes=object_prefixes,
        method=method,
    )
    # Intersect with the converter's prefixes so any garbage CURIE-shaped value
    # in the metadata doesn't propagate as an unknown prefix to the subconverter.
    metadata_prefixes = get_prefixes_used_in_metadata(msdf.metadata) & msdf.converter.get_prefixes()
    rv = {}
    for (subject_prefix, relation_t, object_prefix), df in rr:
        subconverter = msdf.converter.get_subconverter(
            [subject_prefix, object_prefix, relation_t.prefix, *metadata_prefixes]
        )
        split = _get_split_key(subject_prefix, relation_t.identifier, object_prefix)
        rv[split] = from_sssom_dataframe(df, prefix_map=subconverter, meta=msdf.metadata)
    return rv


def _split_dataframe_by_prefix_old(
    msdf: MappingSetDataFrame,
    subject_prefixes: Iterable[str],
    object_prefixes: Iterable[str],
    relations: Iterable[str],
) -> Dict[str, MappingSetDataFrame]:
    df = msdf.df
    meta = msdf.metadata
    # Intersect with the converter's prefixes so any garbage CURIE-shaped value
    # in the metadata doesn't propagate as an unknown prefix to the subconverter.
    metadata_prefixes = get_prefixes_used_in_metadata(meta) & msdf.converter.get_prefixes()
    split_to_msdf: Dict[str, MappingSetDataFrame] = {}
    for subject_prefix, object_prefix, relation in itt.product(
        subject_prefixes, object_prefixes, relations
    ):
        relation_prefix, relation_id = relation.split(":")
        split = _get_split_key(subject_prefix, relation_id, object_prefix)
        if subject_prefix not in msdf.converter.bimap:
            logging.warning(f"{split} - missing subject prefix - {subject_prefix}")
            continue
        if object_prefix not in msdf.converter.bimap:
            logging.warning(f"{split} - missing object prefix - {object_prefix}")
            continue
        df_subset = df[
            (df[SUBJECT_ID].str.startswith(subject_prefix + ":"))
            & (df[PREDICATE_ID] == relation)
            & (df[OBJECT_ID].str.startswith(object_prefix + ":"))
        ]
        if 0 == len(df_subset):
            logging.debug(f"No matches ({len(df_subset)} matches found)")
            continue
        subconverter = msdf.converter.get_subconverter(
            [subject_prefix, object_prefix, relation_prefix, *metadata_prefixes]
        )
        split_to_msdf[split] = from_sssom_dataframe(
            df_subset, prefix_map=dict(subconverter.bimap), meta=meta
        )
    return split_to_msdf


def _help_split_dataframe_by_prefix(
    df: pd.DataFrame,
    subject_prefixes: str | Iterable[str],
    predicates: curies.ReferenceTuple | Iterable[curies.ReferenceTuple],
    object_prefixes: str | Iterable[str],
    *,
    method: SplitMethod,
) -> Iterable[tuple[tuple[str, curies.ReferenceTuple, str], pd.DataFrame]]:
    subject_prefixes = _clean_list(subject_prefixes)
    predicates = [predicates] if isinstance(predicates, curies.ReferenceTuple) else list(predicates)
    object_prefixes = _clean_list(object_prefixes)

    if method == "disjoint-indexes":
        s_indexes: dict[str, pd.Series[bool]] = {
            subject_prefix: get_filter_df_by_prefixes_index(
                df, column="subject_id", prefixes=subject_prefix
            )
            for subject_prefix in subject_prefixes
        }
        p_indexes: dict[ReferenceTuple, pd.Series[bool]] = {
            predicate: get_filter_df_by_curies_index(
                df, column="predicate_id", curies=predicate.curie
            )
            for predicate in predicates
        }
        o_indexes: dict[str, pd.Series[bool]] = {
            object_prefix: get_filter_df_by_prefixes_index(
                df, column="object_id", prefixes=object_prefix
            )
            for object_prefix in object_prefixes
        }
        for subject_prefix, predicate, object_prefix in itt.product(
            subject_prefixes, predicates, object_prefixes
        ):
            idx = s_indexes[subject_prefix] & p_indexes[predicate] & o_indexes[object_prefix]
            if not idx.any():
                continue
            yield (subject_prefix, predicate, object_prefix), df[idx]

    elif method == "dense-indexes":
        s_index = get_df_prefixes_index(df, column="subject_id")
        p_index = get_df_curies_index(df, column="predicate_id")
        o_index = get_df_prefixes_index(df, column="object_id")
        for subject_prefix, predicate, object_prefix in itt.product(
            subject_prefixes, predicates, object_prefixes
        ):
            dense_idx: list[int] = sorted(
                set(s_index.get(subject_prefix, []))
                .intersection(p_index.get(predicate.curie, []))
                .intersection(o_index.get(object_prefix, []))
            )
            if not dense_idx:
                continue
            yield (subject_prefix, predicate, object_prefix), df.iloc[dense_idx]

    else:
        raise ValueError(f"invalid split method: {method}")


def _clean_list(item: str | Iterable[str]) -> list[str]:
    return [item] if isinstance(item, str) else list(item)


def _mapping_from_dict(mdict: Dict[str, Any]) -> Mapping:
    """Construct a mapping object, filling in an unspecified justification if there is none.

    :param mdict: A dictionary containing the mapping metadata.

    :returns: A valid Mapping object.

    :raises ValueError: If the mapping is not well-formed.
    """
    mdict.setdefault(MAPPING_JUSTIFICATION, MAPPING_JUSTIFICATION_UNSPECIFIED)
    m = Mapping(**mdict)
    if m.subject_type == EntityTypeEnum(EntityTypeEnum["rdfs literal"]):
        if m.subject_label is None:
            raise ValueError("Missing subject_label")
    elif m.subject_id is None:
        raise ValueError("Missing subject_id")
    if m.object_type == EntityTypeEnum(EntityTypeEnum["rdfs literal"]):
        if m.object_label is None:
            raise ValueError("Missing object_label")
    elif m.object_id is None:
        raise ValueError("Missing object_id")
    return m


def _warn_dropped_mapping(mdict: Dict[str, Any], error: ValueError) -> None:
    logging.warning(
        f"One mapping in the mapping set is not well-formed, "
        f"and therfore not included in the mapping set ({mdict}). Error: {error}"
    )


def _ensure_valid_mapping_from_dict(mdict: Dict[str, Any]) -> Optional[Mapping]:
    """Return a valid mapping object if it can be constructed, else None.

    :param mdict: A dictionary containing the mapping metadata.

    :returns: A valid Mapping object, or None.
    """
    try:
        return _mapping_from_dict(mdict)
    except ValueError as e:
        _warn_dropped_mapping(mdict, e)
        return None


def _add_valid_mapping_to_list(mdict: Dict[str, Any], mlist: List[Mapping]) -> None:
    """Validate the mapping and append to the list if valid.

    Parameters: - mdict (dict): A dictionary containing the mapping metadata. - mlist (list): The
    list to which the valid mapping should be appended.
    """
    mapping = _ensure_valid_mapping_from_dict(mdict)
    if not mapping:
        return None
    mlist.append(mapping)
