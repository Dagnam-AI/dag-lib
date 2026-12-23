"""Polars conversion for DagnamDataset."""

from __future__ import annotations

import csv
from pathlib import Path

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

    return pl.read_csv(data_file, separator=separator)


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
                self._data = pl.read_csv(table, separator="\t")
            else:
                self._data = _read_csv_with_detected_separator(table)
            return self._data

        if fmt == "csv":
            self._data = _read_csv_with_detected_separator(data_file)
        elif fmt == "tsv":
            self._data = pl.read_csv(data_file, separator="\t")
        elif data_file.suffix == ".jsonl":
            # The one decision point for JSON vs JSONL: a ``json``-declared
            # dataset whose file is ``.jsonl`` is line-delimited all the same.
            self._data = pl.read_ndjson(data_file)
        else:
            self._data = pl.read_json(data_file)

        return self._data
