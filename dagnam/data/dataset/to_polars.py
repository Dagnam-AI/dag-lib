"""Polars conversion for DagnamDataset."""

from __future__ import annotations

import csv
from pathlib import Path
import re

import polars as pl
from typing_extensions import override

from dagnam.data.dataset._typing import DatasetMixinBase
from dagnam.data.loaders.archive import root_table


def _read_csv_with_detected_separator(data_file: Path) -> pl.DataFrame:
    with open(data_file, encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        separator = dialect.delimiter
    except csv.Error:
        separator = ","

    return _read_delimited(data_file, separator)


def _without_blank_lines(data_file: Path, separator: str) -> Path | bytes:
    """What to hand polars: the file, or its text with the blank lines taken out.

    The platform skips a blank line outside quotes, wherever it is; polars makes a row of
    empty cells of it. A line of separators or of spaces is a row to both. A file the
    platform refuses (not UTF-8, or a quote out of place) is read as it is.
    """
    data = data_file.read_bytes()
    if b"\n\n" not in data and b"\n\r" not in data:
        return data_file
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data_file
    edge = re.escape(separator) + r"\r\n"
    quoted = rf'(?<![^{edge}\ufeff])(?:"[^"]*")+(?![^{edge}])'
    if '"' in re.sub(quoted, "", text):
        return data_file
    kept = re.sub(rf"({quoted})|(?<=\n)(?:\r*\n|\r+\Z)+", r"\1", text)
    return data_file if kept == text else kept.encode("utf-8")


def _read_delimited(data_file: Path, separator: str) -> pl.DataFrame:
    """Read a delimited table, whatever row a column first shows its kind in.

    polars guesses each column's type from the first 100 rows and stops at a later value that
    does not fit: a word, or a decimal, after 100 whole numbers. Such a file is read again with
    types from every row. A column guessed as text stays text, so its type does not depend on
    what another column holds. Blank lines are not rows.
    """
    source = _without_blank_lines(data_file, separator)
    try:
        return pl.read_csv(source, separator=separator)
    except pl.exceptions.ComputeError:
        guessed = pl.scan_csv(source, separator=separator).collect_schema()
        words = {name: pl.String for name, kind in guessed.items() if kind == pl.String}
        return pl.read_csv(
            source, separator=separator, infer_schema_length=None, schema_overrides=words
        )


class PolarsDatasetMixin(DatasetMixinBase):
    """Polars conversion methods."""

    @override
    def to_polars(self) -> pl.DataFrame:
        """Load the dataset as a polars DataFrame.

        The result is cached after the first call.  Supports CSV, TSV,
        JSON, and JSONL formats; a ``json``-declared dataset whose data file
        carries the ``.jsonl`` suffix is read as line-delimited JSON.

        A dataset stored as one ZIP of a table and the pictures its rows name is
        read from the table file at the archive's top level.

        Raises:
            ValueError: If the format is not supported.
            FileNotFoundError: If no matching data file exists in the cache.
        """
        if self._data is not None:
            if isinstance(self._data, pl.DataFrame):
                return self._data
            raise TypeError("Cached dataset payload is not a polars DataFrame")

        fmt = self.format.lower()
        if fmt not in ("csv", "tsv", "json", "jsonl"):
            raise ValueError(f"Cannot load format '{self.format}' as DataFrame")

        try:
            data_file = self._find_data_file()
        except FileNotFoundError:
            # A table stored with its pictures in one ZIP: the table is the one table
            # file at the archive's top level. Looked for only when the folder holds
            # no data file of the format, so a plain file is found exactly as before.
            table = root_table(self._data_dir)
            if table is None:
                raise
            suffix = table.suffix.lower()
            if suffix == ".jsonl":
                self._data = pl.read_ndjson(table)
            elif suffix == ".tsv":
                # The tab, as the platform read it: a guess can pick a comma from the cells.
                self._data = _read_delimited(table, "\t")
            else:
                self._data = _read_csv_with_detected_separator(table)
            return self._data

        if fmt == "csv":
            self._data = _read_csv_with_detected_separator(data_file)
        elif fmt == "tsv":
            self._data = _read_delimited(data_file, "\t")
        elif data_file.suffix == ".jsonl":
            # The one decision point for JSON vs JSONL: a ``json``-declared
            # dataset whose file is ``.jsonl`` is line-delimited all the same.
            self._data = pl.read_ndjson(data_file)
        else:
            # Types from every row: guessed from the first 100, whole numbers there would cut
            # the decimals off every later value.
            self._data = pl.read_json(data_file, infer_schema_length=None)

        return self._data
