from __future__ import annotations

import pytest

from askdata.config import Settings
from askdata.store import DatasetError, DatasetStore, clean_column_names


@pytest.mark.parametrize(
    "raw,expected",
    [
        (["Total Revenue", "order date"], ["total_revenue", "order_date"]),
        (["Name", "Name", "Name"], ["name", "name_2", "name_3"]),
        (["", "123 abc", "Café %"], ["column_1", "col_123_abc", "caf"]),
        (["A", "a", " a "], ["a", "a_2", "a_3"]),
    ],
)
def test_clean_column_names_are_sql_friendly_and_unique(raw, expected):
    assert clean_column_names(raw) == expected


def test_sample_dataset_loads_with_inferred_types(store, sample_dataset):
    assert sample_dataset["row_count"] == 192
    assert sample_dataset["table_name"] == "data"
    columns = {column["name"]: column for column in sample_dataset["columns"]}
    assert columns["order_date"]["type"] == "TEXT"
    assert columns["units"]["type"] == "INTEGER"
    assert columns["revenue"]["type"] == "REAL"
    assert columns["revenue"]["max"] > columns["revenue"]["min"]
    assert columns["order_date"]["min"].startswith("2024-01-")
    assert columns["order_date"]["max"].startswith("2024-06-")
    assert store.preview(sample_dataset["id"], 2)["rows"].__len__() == 2


def test_csv_type_inference_for_strings_and_dates(store):
    dataset = store.create_from_csv_bytes("types.csv", b"id,amount,event_day,label\n1,10.5,2024-01-02,red\n2,20.0,2024-01-03,blue\n")
    columns = {c["name"]: c["type"] for c in dataset["columns"]}
    assert columns == {"id": "INTEGER", "amount": "REAL", "event_day": "TEXT", "label": "TEXT"}


@pytest.mark.parametrize(
    "filename,content,message",
    [
        ("data.txt", b"a,b\n1,2\n", "csv"),
        ("empty.csv", b"", "empty"),
        ("blank.csv", b" \n", "empty"),
        ("header.csv", b"a,b\n", "no data rows"),
        ("bad.csv", b"a,b\n1\n2,3,4\n", "CSV"),
    ],
)
def test_bad_csv_uploads_raise_dataset_errors(store, filename, content, message):
    with pytest.raises(DatasetError, match=message):
        store.create_from_csv_bytes(filename, content)


def test_upload_size_limit(tmp_path):
    settings = Settings(data_dir=tmp_path, max_upload_mb=1)
    with pytest.raises(DatasetError, match="too large"):
        DatasetStore(settings).create_from_csv_bytes("big.csv", b"a\n" + b"x" * (1024 * 1024 + 2))


def test_dataset_ids_are_validated_against_path_traversal(store):
    with pytest.raises(DatasetError, match="Invalid dataset id"):
        store.load_metadata("../../etc/passwd")
    with pytest.raises(DatasetError, match="not found"):
        store.load_metadata("a" * 32)


def test_missing_and_empty_values_are_serialized_as_null(store):
    dataset = store.create_from_csv_bytes("nulls.csv", b"x,y\n1,a\n,b\n3,\n")
    preview = store.preview(dataset["id"], 10)
    assert preview["rows"][1] == [None, "b"]
    assert preview["rows"][2] == [3, None]
    assert dataset["columns"][0]["missing_count"] == 1


def test_upload_supports_tsv_json_jsonl_and_xlsx(store):
    import io
    import json

    import pandas as pd
    tsv = store.create_from_upload("data.tsv", b"name\tscore\nAda\t10\nGrace\t20\n")
    assert tsv["row_count"] == 2 and [c["name"] for c in tsv["columns"]] == ["name", "score"]
    j = store.create_from_upload("data.json", json.dumps([{"name": "Ada", "score": 10}, {"name": "Grace", "score": 20}]).encode())
    assert j["row_count"] == 2
    jl = store.create_from_upload("data.jsonl", b'{"name":"Ada","score":10}\n{"name":"Grace","score":20}\n')
    assert jl["row_count"] == 2
    buf = io.BytesIO()
    pd.DataFrame([{"name": "Ada", "score": 10}, {"name": "Grace", "score": 20}]).to_excel(buf, index=False)
    x = store.create_from_upload("data.xlsx", buf.getvalue())
    assert x["row_count"] == 2 and [c["name"] for c in x["columns"]] == ["name", "score"]
