"""Command-line interface: ogs ui | example | init | validate | run | predict."""
from __future__ import annotations

import argparse
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

from .config import load_config
from .data import load_dataset
from .errors import OGSError
from .example import make_example
from .runner import load_data, resolve_mode, run, save_result

TEMPLATE = Path(__file__).parent / "templates" / "config.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ogs", description="Outlier-based Gene Selection")
    parser.add_argument("-v", "--verbose", action="store_true", help="show execution details")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("ui", help="open the interface in the browser")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    p.set_defaults(func=_ui)

    p = commands.add_parser("example", help="create synthetic data and a ready-to-use configuration")
    p.add_argument("-o", "--output", default="example")
    p.set_defaults(func=_example)

    p = commands.add_parser("init", help="create a commented configuration file")
    p.add_argument("-o", "--output", default="config.yaml")
    p.set_defaults(func=_init)

    for name, func, text in (("validate", _validate, "check configuration and data, without training"),
                             ("run", _run, "run the method and save the results")):
        p = commands.add_parser(name, help=text)
        p.add_argument("-c", "--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override an option, e.g. --set classifier.name=knn (repeatable)")
        p.set_defaults(func=func)

    p = commands.add_parser("predict", help="classify new samples with a saved model")
    p.add_argument("-m", "--model", required=True, help="model.joblib (only open files from trusted sources)")
    p.add_argument("-i", "--input", required=True, help="matrix in the training format; the class is optional")
    p.add_argument("-o", "--output", default="predictions.csv")
    p.set_defaults(func=_predict)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("ogs").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    try:
        args.func(args)
    except OGSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _ui(args) -> None:
    if importlib.util.find_spec("streamlit") is None:
        raise OGSError('The interface needs Streamlit. Install it with: pip install -e ".[ui]"')
    # Accepts connections from this computer only and sends no usage statistics.
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
               "--server.address", "localhost", "--server.port", str(args.port),
               "--server.headless", str(args.no_browser).lower(), "--server.maxUploadSize", "2000",
               "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"]
    try:
        code = subprocess.call(command)
    except KeyboardInterrupt:
        return
    if code:
        raise OGSError(f"The interface exited with code {code}. Is port {args.port} free? "
                       "Choose another one with --port.")


def _new_file(path: Path) -> Path:
    if path.exists():
        raise OGSError(f"{path} already exists; choose another path with -o.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _example(args) -> None:
    out = Path(args.output)
    config = _new_file(out / "config.yaml")
    train, test = _new_file(out / "train.csv"), _new_file(out / "test.csv")
    for path, sizes, seed, prefix in ((train, (25, 20, 35, 25), 0, "TR"), (test, (12, 10, 15, 12), 1, "TE")):
        X, y = make_example(sizes, seed=seed, sample_prefix=prefix)
        X.insert(0, "subtype", y)
        X.to_csv(path)
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("train: data/train.csv", "train: train.csv").replace("test: null", "test: test.csv")
    text = text.replace("  per_class: {}", "  per_class:\n    ClassC: normal\n    ClassD: normal")
    config.write_text(text, encoding="utf-8")
    print(f"Example created in {out}/. Run: ogs run -c {config}")


def _init(args) -> None:
    path = _new_file(Path(args.output))
    path.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Configuration created in {path}. Edit the 'data' section and run: ogs validate -c {path}")


def _validate(args) -> None:
    config = load_config(args.config, args.set)
    X, y, X_test, y_test = load_data(config)
    for name, data, labels in (("Training", X, y), ("Test", X_test, y_test)):
        if data is None:
            continue
        print(f"{name}: {data.shape[0]} samples x {data.shape[1]} genes, "
              f"{data.isna().to_numpy().mean():.1%} NA, "
              f"values from {data.min().min():.3g} to {data.max().max():.3g}")
        for label, n in labels.value_counts().items():
            print(f"  {label}: {n}")
    print(f"Evaluation mode: {resolve_mode(config)}")
    small = y.value_counts()[lambda counts: counts < 10]
    if len(small):
        print(f"Warning: classes with fewer than 10 training samples: {small.to_dict()}")
    print("Configuration and data are valid.")


def _run(args) -> None:
    config = load_config(args.config, args.set)
    result = run(config)
    out = save_result(result, config)
    print("\nSelected genes")
    for i, layer in enumerate(result.model.layers_, 1):
        genes = ", ".join(layer.genes[:10]) + (" ..." if len(layer.genes) > 10 else "")
        print(f"  Layer {i} ({layer.name}): {len(layer.genes)} of {len(layer.candidates)}: {genes}")
    if result.per_class is not None:
        print(f"\nMetrics per class (evaluation: {result.mode})\n{result.per_class.round(3).to_string()}")
        print(f"\nOverall metrics\n{result.overall.round(3).to_string()}")
        print(f"\nConfusion matrix (rows: actual class)\n{result.confusion.to_string()}")
    print(f"\nResults in {out}")


def _predict(args) -> None:
    if not Path(args.model).is_file():
        raise OGSError(f"Model not found: {args.model}")
    output = _new_file(Path(args.output))
    model = joblib.load(args.model)
    X, _ = load_dataset(args.input, None, model.config.data, require_labels=False)
    table = pd.DataFrame({"predicted": model.predict(X)}, index=X.index)
    table.join(model.predict_scores(X).add_prefix("score_")).to_csv(output)
    print(f"{len(table)} samples classified in {output}")
