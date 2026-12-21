"""CSV ingestion, schema inspection and local dataset storage."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings

DATASET_ID_RE = re.compile(r"^[a-f0-9]{32}$")
TABLE_NAME = "data"
SAMPLE_CSV_PATH = Path(__file__).resolve().parents[2] / "sample_data" / "retail_sales.csv"
_DATE_NAME_HINTS = ("date", "time", "day", "month", "year", "created", "updated", "timestamp", "order_at")


class DatasetError(ValueError):
    """A user-facing dataset loading error."""


def clean_column_names(columns: list[Any]) -> list[str]:
    cleaned: list[str] = []
    used: set[str] = set()
    for index, raw in enumerate(columns):
        name = str(raw).strip().lower()
        name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
        if not name:
            name = f"column_{index + 1}"
        if name[0].isdigit():
            name = f"col_{name}"
        name = name[:60]
        candidate = name
        suffix = 2
        while candidate in used:
            candidate = f"{name[:56]}_{suffix}"
            suffix += 1
        used.add(candidate)
        cleaned.append(candidate)
    return cleaned


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = clean_column_names(list(df.columns))
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            df[column] = pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")
            continue
        if series.dtype == object:
            numeric = pd.to_numeric(series, errors="coerce")
            non_null = int(series.notna().sum())
            if non_null and int(numeric.notna().sum()) == non_null:
                df[column] = numeric
                continue
            looks_like_date = any(hint in column for hint in _DATE_NAME_HINTS)
            if looks_like_date:
                parsed = pd.to_datetime(series, errors="coerce")
                if non_null and int(parsed.notna().sum()) == non_null:
                    df[column] = parsed.dt.strftime("%Y-%m-%d")
    return df


def _sqlite_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    return "TEXT"


def _python_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


def _json_value(value: Any) -> Any:
    value = _python_value(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _column_profile(series: pd.Series, name: str, sql_type: str) -> dict[str, Any]:
    non_null = series.dropna()
    profile: dict[str, Any] = {
        "name": name,
        "type": sql_type,
        "nullable": bool(series.isna().any()),
        "missing_count": int(series.isna().sum()),
        "distinct_count": int(non_null.nunique()),
        "sample_values": [_json_value(v) for v in non_null.head(3).tolist()],
    }
    if len(non_null):
        if sql_type in {"INTEGER", "REAL"}:
            profile["min"] = _json_value(non_null.min())
            profile["max"] = _json_value(non_null.max())
        else:
            profile["min"] = _json_value(non_null.astype(str).min())
            profile["max"] = _json_value(non_null.astype(str).max())
    return profile


def build_metadata_from_dataframe(df: pd.DataFrame) -> list[dict[str, Any]]:
    columns = []
    for name in df.columns:
        sql_type = _sqlite_type(df[name])
        columns.append(_column_profile(df[name], str(name), sql_type))
    return columns


class DatasetStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.data_dir = Path(settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, dataset_id: str) -> tuple[Path, Path]:
        if not DATASET_ID_RE.fullmatch(dataset_id):
            raise DatasetError("Invalid dataset id.")
        return self.data_dir / f"{dataset_id}.sqlite", self.data_dir / f"{dataset_id}.json"

    def _write_sqlite(self, df: pd.DataFrame, db_path: Path) -> None:
        columns = list(df.columns)
        definitions = ", ".join(f'"{name}" {_sqlite_type(df[name])}' for name in columns)
        with sqlite3.connect(db_path) as conn:
            conn.execute(f'CREATE TABLE "{TABLE_NAME}" ({definitions})')
            placeholders = ",".join("?" for _ in columns)
            rows = []
            for row in df.itertuples(index=False, name=None):
                rows.append(tuple(_python_value(value) for value in row))
            conn.executemany(f'INSERT INTO "{TABLE_NAME}" VALUES ({placeholders})', rows)
            conn.commit()

    def _save(self, df: pd.DataFrame, filename: str, *, source: str) -> dict[str, Any]:
        dataset_id = uuid.uuid4().hex
        db_path, meta_path = self._paths(dataset_id)
        self._write_sqlite(df, db_path)
        columns = build_metadata_from_dataframe(df)
        dataset = {
            "id": dataset_id,
            "filename": filename,
            "source": source,
            "table_name": TABLE_NAME,
            "row_count": int(len(df)),
            "columns": columns,
            "created_at": datetime.now(UTC).isoformat(),
        }
        meta_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return dataset

    def create_from_csv_bytes(self, filename: str, content: bytes) -> dict[str, Any]:
        if not filename.lower().endswith(".csv"):
            raise DatasetError("Please upload a .csv file.")
        if not content:
            raise DatasetError("The uploaded CSV is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise DatasetError(f"CSV is too large. Maximum size is {self.settings.max_upload_mb} MB.")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = content.decode("latin-1")
            except UnicodeDecodeError as exc:
                raise DatasetError("Could not decode the CSV as UTF-8 or Latin-1.") from exc
        if not text.strip():
            raise DatasetError("The uploaded CSV is empty.")
        try:
            df = pd.read_csv(io.StringIO(text), keep_default_na=True)
        except Exception as exc:
            raise DatasetError(f"Could not read CSV: {exc}") from exc
        if df.empty and len(df.columns) == 0:
            raise DatasetError("The CSV has no columns.")
        if len(df.columns) > 200:
            raise DatasetError("CSV has too many columns (maximum 200).")
        if len(df) > self.settings.max_upload_rows:
            raise DatasetError(f"CSV has too many rows (maximum {self.settings.max_upload_rows:,}).")
        if len(df) == 0:
            raise DatasetError("The CSV has a header but no data rows.")
        try:
            df = _normalize_dataframe(df)
            return self._save(df, Path(filename).name[:120] or "upload.csv", source="upload")
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError(f"Could not load CSV: {exc}") from exc

    def create_from_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix == ".csv":
            return self.create_from_csv_bytes(filename, content)
        if suffix not in {".tsv", ".json", ".jsonl", ".xlsx"}:
            raise DatasetError("Unsupported file type. Upload CSV, TSV, JSON, JSONL, or XLSX.")
        if not content:
            raise DatasetError("The uploaded file is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise DatasetError(f"File is too large. Maximum size is {self.settings.max_upload_mb} MB.")
        try:
            if suffix == ".tsv":
                text = content.decode("utf-8-sig")
                df = pd.read_csv(io.StringIO(text), sep="\t", keep_default_na=True)
            elif suffix == ".xlsx":
                df = pd.read_excel(io.BytesIO(content), sheet_name=0, engine="openpyxl")
            else:
                text = content.decode("utf-8-sig")
                if suffix == ".jsonl":
                    records = [json.loads(line) for line in text.splitlines() if line.strip()]
                    if not records:
                        raise DatasetError("The JSONL file has no rows.")
                    df = pd.json_normalize(records)
                else:
                    data = json.loads(text)
                    if isinstance(data, list):
                        df = pd.json_normalize(data)
                    elif isinstance(data, dict) and data and all(isinstance(v, list) for v in data.values()):
                        df = pd.DataFrame(data)
                    else:
                        df = pd.json_normalize([data])
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError(f"Could not read {suffix} file: {exc}") from exc
        if not isinstance(df, pd.DataFrame) or (df.empty and len(df.columns) == 0):
            raise DatasetError("The file has no columns.")
        if len(df.columns) > 200:
            raise DatasetError("File has too many columns (maximum 200).")
        if len(df) > self.settings.max_upload_rows:
            raise DatasetError(f"File has too many rows (maximum {self.settings.max_upload_rows:,}).")
        if len(df) == 0:
            raise DatasetError("The file has a header but no data rows.")
        try:
            df = _normalize_dataframe(df)
            return self._save(df, Path(filename).name[:120] or "upload.csv", source=f"upload:{suffix[1:]}")
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError(f"Could not load uploaded file: {exc}") from exc

    def create_sample(self, sample_csv: Path) -> dict[str, Any]:
        return self.create_from_csv_bytes(sample_csv.name, sample_csv.read_bytes())

    def load_metadata(self, dataset_id: str) -> dict[str, Any]:
        _, meta_path = self._paths(dataset_id)
        if not meta_path.exists():
            raise DatasetError("Dataset not found.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def db_path(self, dataset_id: str) -> Path:
        path, _ = self._paths(dataset_id)
        if not path.exists():
            raise DatasetError("Dataset not found.")
        return path

    def preview(self, dataset_id: str, limit: int = 5) -> dict[str, Any]:
        db_path = self.db_path(dataset_id)
        query = f'SELECT * FROM "{TABLE_NAME}" LIMIT ?'
        with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True) as conn:
            cursor = conn.execute(query, (limit,))
            columns = [item[0] for item in cursor.description or []]
            rows = [list(row) for row in cursor.fetchall()]
        return {"columns": columns, "rows": rows}

    def sample_rows(self, dataset_id: str, limit: int = 4) -> list[dict[str, Any]]:
        preview = self.preview(dataset_id, limit)
        return [dict(zip(preview["columns"], row, strict=True)) for row in preview["rows"]]
