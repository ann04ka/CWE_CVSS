"""Load the evaluated CVSS models and score descriptions on CPU."""

import hashlib
import json
import pickle
from pathlib import Path

from baselines.common import IDX2LABEL, METRICS, cvss31_score, labels_to_vector_string
from baselines.common import score_to_severity

CHECKPOINT_MANIFEST = Path(__file__).resolve().parents[1] / "docs/modeling/checkpoint_hashes.json"
# DistilBERT snapshot 12040accade4e8a0f71eabdb258fecc2e7e948be used for evaluation.
TOKENIZER_HASHES = {
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
MAX_TOKENS = 128


def verify_files(root, files):
    for name, expected in files.items():
        path = root / name
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


class CvssPredictor:
    def __init__(self, model: str, models_dir: Path, tokenizer_dir: Path | None = None):
        self.model = model
        saved = json.loads(CHECKPOINT_MANIFEST.read_text(encoding="utf-8"))

        if model == "B1":
            weights = {"tfidf_lr.pkl": saved["tfidf_lr.pkl"]}
            verify_files(models_dir, weights)
            # This pickle is loaded only after verification against the repository manifest.
            with (models_dir / "tfidf_lr.pkl").open("rb") as source:
                self.models = pickle.load(source)
            self.classify = self.classify_b1
            version = weights
        elif model == "B2":
            if tokenizer_dir is None:
                raise ValueError("B2 requires a local tokenizer directory")
            weights = {
                f"bert_separate/metric_{metric}.pt": saved[f"metric_{metric}.pt"]
                for metric in METRICS
            }
            verify_files(models_dir, weights)
            verify_files(tokenizer_dir, TOKENIZER_HASHES)
            self.load_b2(models_dir, tokenizer_dir)
            self.classify = self.classify_b2
            version = {"weights": weights, "tokenizer": TOKENIZER_HASHES, "max_tokens": MAX_TOKENS}
        else:
            raise ValueError(f"Unknown model: {model}")

        digest = hashlib.sha256(json.dumps(version, sort_keys=True).encode()).hexdigest()
        self.version = f"{model}-{digest[:16]}"

    def load_b2(self, models_dir, tokenizer_dir):
        import torch
        from transformers import AutoConfig, AutoTokenizer

        from baselines.baseline2_bert_separate import BertSingleMetricModel

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        config = AutoConfig.from_pretrained(tokenizer_dir, local_files_only=True)
        self.models = {}
        for metric in METRICS:
            path = models_dir / "bert_separate" / f"metric_{metric}.pt"
            model = BertSingleMetricModel(metric, config=config)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["model_state"])
            self.models[metric] = model.eval()
            del payload

    def classify_b1(self, description):
        labels, confidence = {}, {}
        for metric in METRICS:
            pipeline = self.models[metric]
            probabilities = pipeline.predict_proba([description])[0]
            best = probabilities.argmax()
            labels[metric] = IDX2LABEL[metric][int(pipeline.classes_[best])]
            confidence[metric] = float(probabilities[best])
        return labels, confidence

    def classify_b2(self, description):
        import torch

        inputs = self.tokenizer(
            description,
            max_length=MAX_TOKENS,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        labels, confidence = {}, {}
        with torch.inference_mode():
            for metric, model in self.models.items():
                logits = model(inputs["input_ids"], inputs["attention_mask"])[0]
                best = int(logits.argmax())
                labels[metric] = IDX2LABEL[metric][best]
                confidence[metric] = float(logits.softmax(dim=0)[best])
        return labels, confidence

    def predict(self, description):
        labels, confidence = self.classify(description)
        score = cvss31_score(labels)
        return {
            "model": self.model,
            "model_version": self.version,
            "vector": labels_to_vector_string(labels),
            "metrics": labels,
            "confidence": confidence,
            "base_score": score,
            "severity": score_to_severity(score),
        }
