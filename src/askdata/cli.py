"""AskData Local command line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import Settings
from .llm import GatewayLLMClient
from .service import AskError, AskService, ConversationStore
from .store import SAMPLE_CSV_PATH, DatasetError, DatasetStore


def _print_result(result: dict[str, Any]) -> None:
    print("\nANSWER")
    print(result["answer"])
    print("\nSQL")
    print(result["sql"])
    result_data = result["result"]
    print(f"\nTABLE · {result_data['row_count']} row(s) · {result_data['execution_ms']} ms")
    print(" | ".join(result_data["columns"]))
    for row in result_data["rows"][:20]:
        print(" | ".join("" if value is None else str(value) for value in row))
    if result_data["truncated"]:
        print("... result truncated")
    if result["assumptions"]:
        print("\nASSUMPTIONS")
        for assumption in result["assumptions"]:
            print("-", assumption)
    print(f"\nchart={result['chart']['type']} attempts={result['attempts']} latency={result['latency_ms']} ms")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(prog="askdata", description="Private local AI analyst for CSV files")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Run the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8010)
    upload = sub.add_parser("upload", help="Upload a CSV and print its dataset id")
    upload.add_argument("csv")
    ask = sub.add_parser("ask", help="Ask a dataset a question")
    ask.add_argument("dataset_id")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--json", action="store_true")
    demo = sub.add_parser("demo", help="Load the sample sales dataset and ask a question")
    demo.add_argument("question", nargs="+")
    demo.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from .main import create_app

        uvicorn.run(create_app(Settings.from_env()), host=args.host, port=args.port, log_level="info")
        return 0

    settings = Settings.from_env()
    store = DatasetStore(settings)
    llm = GatewayLLMClient(settings.gateway_base_url, settings.model, settings.llm_timeout_s)
    service = AskService(store, llm, settings, ConversationStore(settings.max_history_turns))
    try:
        if args.command == "upload":
            dataset = store.create_from_csv_bytes(Path(args.csv).name, Path(args.csv).read_bytes())
            print(json.dumps({"dataset_id": dataset["id"], "filename": dataset["filename"], "rows": dataset["row_count"]}, indent=2))
            return 0
        if args.command == "demo":
            if not SAMPLE_CSV_PATH.exists():
                print("Sample dataset is missing.", file=sys.stderr)
                return 1
            dataset = store.create_sample(SAMPLE_CSV_PATH)
            dataset_id = dataset["id"]
            print(f"Sample dataset loaded: {dataset_id} ({dataset['row_count']} rows)")
            result = service.ask(dataset_id, " ".join(args.question))
        else:
            result = service.ask(args.dataset_id, " ".join(args.question))
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            _print_result(result)
        return 0
    except (DatasetError, AskError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
