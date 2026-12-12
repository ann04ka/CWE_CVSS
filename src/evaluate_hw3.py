"""Evaluate frozen B1/B2 checkpoints on validation, without a training path."""

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from baselines.baseline1_tfidf_lr import predict as predict_b1
from baselines.baseline2_bert_separate import BertSingleMetricModel
from baselines.bert_common import CVSSDataset, load_checkpoint, predict_single
from baselines.common import IDX2LABEL, METRICS, load_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/val.jsonl"))
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/modeling"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    files = [args.models_dir / "tfidf_lr.pkl"] + [
        args.models_dir / "bert_separate" / f"metric_{m}.pt" for m in METRICS
    ]
    for path in [args.data, *files]:
        if not path.is_file():
            raise FileNotFoundError(path)
    records = load_jsonl(args.data)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
    loader = DataLoader(CVSSDataset(records, tokenizer, 128), batch_size=64, shuffle=False)
    device = torch.device(args.device)
    with files[0].open("rb") as source:
        models = pickle.load(source)
    predictions = {"B1": predict_b1(models, records), "B2": {}}
    for metric in METRICS:
        model = BertSingleMetricModel(metric).to(device)
        load_checkpoint(model, args.models_dir / "bert_separate" / f"metric_{metric}.pt", device)
        predictions["B2"][metric] = predict_single(model, loader, metric, device)
        del model
        print(f"Validated frozen B2 {metric}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "dataset", "cve_id", "true_vector", "pred_vector"]
        )
        writer.writeheader()
        for name, labels in predictions.items():
            for idx, row in enumerate(records):
                writer.writerow(
                    {
                        "model": name,
                        "dataset": "NVD_validation",
                        "cve_id": row["cve_id"],
                        "true_vector": "/".join(f"{m}:{row['metrics'][m]}" for m in METRICS),
                        "pred_vector": "/".join(
                            f"{m}:{IDX2LABEL[m][labels[m][idx]]}" for m in METRICS
                        ),
                    }
                )
    fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    fingerprints["validation_utf8_lf"] = hashlib.sha256(
        args.data.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    (args.out_dir / "checkpoint_hashes.json").write_text(
        json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
