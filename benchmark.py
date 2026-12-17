"""Reproduce the two offline evaluations without writing model artifacts."""
import hashlib
import json
from pathlib import Path

import anomaly_detection as ad
import ml_classifier as ml

ROOT = Path(__file__).resolve().parent
CSV = ROOT / ad.DEFAULT_CSV


def evaluate():
    data = ml.load_dataset(CSV)
    y = data.pop(ml.TARGET_COLUMN).astype(int)
    train, test, labels, truth = ml.train_test_split(
        data, y, test_size=.2, random_state=42, stratify=y)
    prep, _, _ = ml.build_preprocessor(train)
    x, balanced = ml.apply_smote(prep, train, labels)
    models, tree = ml.make_models()
    metrics = {}
    for name, classifier in models.items():
        classifier.fit(x, balanced)
        pipe = ml.build_pipeline(prep, classifier)
        metrics[name] = ml.evaluate_model(name, pipe, test, truth)
    importance = dict(zip(prep.get_feature_names_out(),
                          models[tree].feature_importances_.tolist()))

    frame = ad.load_dataset(CSV)
    columns = ad.CORE_FEATURE_COLUMNS + [c for c in ad.OPTIONAL_FEATURE_COLUMNS if c in frame]
    target = frame[ad.TARGET_COLUMN].astype(int)
    a, b, c, d = ad.train_test_split(frame[columns], target, test_size=.2,
                                    random_state=ad.RANDOM_STATE, stratify=target)
    assert truth.equals(d)
    scan = []
    for value in ad.CONTAMINATION_VALUES:
        result = ad.evaluate_contamination(value, a[c == 0], b, d)
        result.pop("predictions")
        result["confusion_matrix"] = result["confusion_matrix"].tolist()
        result["false_negatives"] = result["confusion_matrix"][1][0]
        scan.append(result)
    floor = max(r["recall"] for r in scan) - .05
    selected = min((r for r in scan if r["recall"] >= floor),
                   key=lambda r: (r["false_positives"], -r["precision"]))
    return dict(sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(), models=metrics,
                tree=tree, importance=importance, scan=scan, selected=selected["contamination"])


if __name__ == "__main__":
    (ROOT / "benchmark.json").write_text(json.dumps(evaluate(), indent=2), encoding="utf8")
