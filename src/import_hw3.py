"""Import only public NVD and Red Hat predictions from historical experiment files."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

from baselines.common import METRICS, load_jsonl


def text_group(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/modeling"))
    args = parser.parse_args()
    project = args.project_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    known = set()
    for split in ("train", "val"):
        known.update(
            text_group(r["description"]) for r in load_jsonl(project / "dataset" / f"{split}.jsonl")
        )
    lookup = {r["cve_id"]: r for r in load_jsonl(project / "dataset/test.jsonl")}
    rows = []
    nvd_file = project / "results/final_transfer/predictions_zero_shot.csv.gz"
    rh_file = project / "results/external_domains/redhat/predictions.csv"
    with gzip.open(nvd_file, "rt", encoding="utf-8-sig") as source:
        for r in csv.DictReader(source):
            if r["model_id"] not in ("B1", "B2") or r["eval_dataset"] != "NVD_test":
                continue
            original = lookup[r["cve_id"]]
            truth = "/".join(f"{m}:{original['metrics'][m]}" for m in METRICS)
            if truth != r["true_vector"]:
                raise ValueError(f"NVD label mismatch for {r['cve_id']}")
            group = text_group(original["description"])
            row = dict(
                model=r["model_id"],
                dataset="NVD_test",
                cve_id=r["cve_id"],
                true_vector=truth,
                pred_vector=r["pred_vector"],
                text_group=group,
            )
            rows.append(row)
            dataset = "NVD_test_repeated_text" if group in known else "NVD_test_new_text"
            rows.append(dict(row, dataset=dataset))
    with rh_file.open(encoding="utf-8-sig") as source:
        for r in csv.DictReader(source):
            if r["model"] in ("B1", "B2") and r["dataset"] == "REDHAT_EXTERNAL_ALL_CLEAN":
                rows.append(
                    dict(
                        model=r["model"],
                        dataset="RedHat_2025",
                        cve_id=r["cve_id"],
                        true_vector=r["gt_vector"],
                        pred_vector=r["pred_vector"],
                        text_group=text_group(r["description"]),
                    )
                )
    validation = load_jsonl(project / "dataset/val.jsonl")
    val_groups = {r["cve_id"]: text_group(r["description"]) for r in validation}
    with (out / "validation_predictions.csv").open(encoding="utf-8") as source:
        for r in csv.DictReader(source):
            rows.append(dict(r, text_group=val_groups[r["cve_id"]]))
    with gzip.open(out / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads(
        (project / "results/external_domains/shared/run_manifest.json").read_text(encoding="utf-8")
    )
    redhat_cohort = dict(manifest["audits"]["redhat"])
    redhat_cohort["evaluation"] = {
        "dataset": "RedHat_2025",
        "source_subset": "REDHAT_EXTERNAL_ALL_CLEAN",
        "n": redhat_cohort["clean"],
    }
    redhat_cohort["paired_analysis"] = {
        "n": redhat_cohort.pop("paired_with_nvd"),
        "same_label_n": redhat_cohort.pop("same_label_subset"),
        "reporting_label": redhat_cohort.pop("reporting_label"),
    }
    redhat_cohort.pop("final_n", None)
    public = dict(
        nvd_split_sha256=manifest["nvd_split_sha256"],
        redhat_cohort=redhat_cohort,
        redhat_source=manifest["source_urls"]["redhat"],
        frozen_inference_timestamp=manifest["timestamp"],
        source_files_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (nvd_file, rh_file)
        },
    )
    (out / "provenance.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    for metric in METRICS:
        path = project / "models/bert_separate" / f"history_{metric}.json"
        (out / path.name).write_bytes(path.read_bytes())
    print(f"Imported {len(rows)} public prediction rows")


if __name__ == "__main__":
    main()
