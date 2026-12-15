"""Fit local sklearn routing controls from the verified P5 synthetic export."""

import argparse
import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any


def hashed(record: object) -> str:
    raw = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def load_admitted(
    path: Path, *, purpose: str = "objective-routing-weights"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = json.loads(path.read_text("utf-8"))
    rows = source["examples"]
    grant = source["grant"]
    if (
        not source["allow_local_training"]
        or grant["source_sha256"] != source["source_sha256"]
        or grant["dataset_version"] != source["version"]
        or grant["purpose"] != purpose
        or hashed(rows) != source.get("payload_sha256", source["source_sha256"])
        or set(grant["examples"]) != {row["id"] for row in rows}
    ):
        raise ValueError("Training export does not match its authorized corpus.")
    for row in rows:
        key = row["id"]
        identity = hashed(row)
        if (
            row["split"] != "train"
            or grant["examples"].get(key) != identity
            or source["receipts"][key]["example_sha256"] != identity
        ):
            raise ValueError(f"Training export has an unauthorized or unverified record {key}.")
    return rows, grant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, grant = load_admitted(args.training)
    args.output.mkdir(parents=True)
    vectorizers = importlib.import_module("sklearn.feature_extraction.text")
    logistic = importlib.import_module("sklearn.linear_model").LogisticRegression
    neural = importlib.import_module("sklearn.neural_network").MLPClassifier
    psutil = importlib.import_module("psutil")
    fit_rows = []
    families: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        families[row["label"]][row["family"]].append(row)
    for count in (1, 2, 4):
        subset = [
            row
            for groups in families.values()
            for family in sorted(groups)[:count]
            for row in groups[family]
        ]
        vectorizer = vectorizers.TfidfVectorizer(ngram_range=(1, 2))
        x = vectorizer.fit_transform([row["text"] for row in subset])
        y = [row["label"] for row in subset]
        for name, model in (
            ("logistic", logistic(C=3.0, max_iter=400, random_state=17)),
            (
                "neural",
                neural(hidden_layer_sizes=(16,), max_iter=500, random_state=17, solver="lbfgs"),
            ),
        ):
            started = perf_counter()
            model.fit(x, y)
            seconds = perf_counter() - started
            weights = [model.coef_.T] if name == "logistic" else model.coefs_
            biases = [model.intercept_] if name == "logistic" else model.intercepts_
            artifact = {
                "algorithm": name,
                "dataset_version": grant["dataset_version"],
                "training_source_sha256": grant["source_sha256"],
                "authorization_sha256": hashed(grant),
                "classes": model.classes_.tolist(),
                "features": vectorizer.get_feature_names_out().tolist(),
                "idf": vectorizer.idf_.tolist(),
                "weights": [matrix.tolist() for matrix in weights],
                "biases": [vector.tolist() for vector in biases],
                "train_count": len(subset),
                "training_ids": [row["id"] for row in subset],
                "promotion": "experimental",
            }
            path = args.output / f"{name}-{count}.json"
            path.write_text(json.dumps(artifact, separators=(",", ":"), allow_nan=False), "utf-8")
            fit_rows.append(
                {
                    "artifact": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "fit_seconds": seconds,
                    "fitting_process_rss_mib": psutil.Process().memory_info().rss / 2**20,
                    "fit_iterations": int(
                        model.n_iter_.max() if name == "logistic" else model.n_iter_
                    ),
                    "train_accuracy": model.score(x, y),
                    "features": len(artifact["features"]),
                    "training_rows": len(subset),
                    "runtime": "sklearn CPU",
                    "steps": {
                        "ngram_range": [1, 2],
                        "layer_width": 16 if name == "neural" else None,
                        "seed": 17,
                        "C": 3.0 if name == "logistic" else None,
                    },
                }
            )
    (args.output / "fit.json").write_text(json.dumps(fit_rows, indent=2), "utf-8")


if __name__ == "__main__":
    main()
