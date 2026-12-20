"""Regenerate data/raw_documents/MANIFEST.csv and data/evaluation/dataset_v1.0.0.json.

The sample corpus is original synthetic text written for this project. Run:
    python scripts/make_sample_data.py
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_documents"
SAMPLE_DIR = RAW_DIR / "sample_corpus"
EVAL_DIR = ROOT / "data" / "evaluation"

DOCS = [
    ("kestrel_observatory_handbook.md", "Kestrel Observatory Operations Handbook"),
    ("helios_test_cell_notes.txt", "Helios Test Cell Safety Notes"),
    ("sample_intake_protocol.md", "Sample Intake Protocol"),
]


def main() -> None:
    doc_ids: dict[str, str] = {}
    manifest_rows = []
    for filename, title in DOCS:
        data = (SAMPLE_DIR / filename).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        doc_ids[filename] = sha[:12]
        manifest_rows.append(
            {
                "filename": filename,
                "title": title,
                "source_url": "local synthetic sample (authored for this project)",
                "licence": "CC0-1.0 (original synthetic text)",
                "sha256": sha,
                "pages": 1,
            }
        )
    manifest_path = RAW_DIR / "MANIFEST.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "title", "source_url", "licence", "sha256", "pages"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    hb = doc_ids["kestrel_observatory_handbook.md"]
    tx = doc_ids["helios_test_cell_notes.txt"]
    ip = doc_ids["sample_intake_protocol.md"]

    def ev(doc_id: str, quote: str) -> dict[str, object]:
        return {"doc_id": doc_id, "page": None, "quote": quote}

    questions = [
        {
            "id": "q-001",
            "question": "What time does the main telescope dome open on a clear night?",
            "category": "factoid",
            "answerable": True,
            "split": "dev",
            "expected_answer": "20:30 UTC",
            "expected_doc_ids": [hb],
            "evidence": [ev(hb, "The main telescope dome opens at 20:30 UTC every clear night.")],
        },
        {
            "id": "q-002",
            "question": "How long are raw spectral files kept?",
            "category": "factoid",
            "answerable": True,
            "split": "test",
            "expected_answer": "18 months",
            "expected_doc_ids": [hb],
            "evidence": [ev(hb, "Raw spectral files are kept for 18 months.")],
        },
        {
            "id": "q-003",
            "question": "What is the nominal pressure of the cooling loop?",
            "category": "factoid",
            "answerable": True,
            "split": "test",
            "expected_answer": "2.4 bar",
            "expected_doc_ids": [tx],
            "evidence": [ev(tx, "The cooling loop nominal pressure is 2.4 bar.")],
        },
        {
            "id": "q-004",
            "question": "What format do sample identifiers use?",
            "category": "factoid",
            "answerable": True,
            "split": "test",
            "expected_answer": "K-YYYY-NNNN",
            "expected_doc_ids": [ip],
            "evidence": [ev(ip, "Sample identifiers use the format K-YYYY-NNNN.")],
        },
        {
            "id": "q-005",
            "question": "Which weather conditions close the observatory dome?",
            "category": "explanatory",
            "answerable": True,
            "split": "test",
            "expected_answer": "Wind above 45 km/h or lightning within 20 km.",
            "expected_doc_ids": [hb],
            "evidence": [
                ev(hb, "The dome closes automatically when wind speed exceeds 45 km/h."),
                ev(hb, "Lightning within 20 km also closes the dome."),
            ],
        },
        {
            "id": "q-006",
            "question": "How many kWh does the backup battery bank store?",
            "category": "numerical",
            "answerable": True,
            "split": "test",
            "expected_answer": "120 kWh",
            "expected_doc_ids": [tx],
            "evidence": [ev(tx, "The backup battery bank stores 120 kWh.")],
        },
        {
            "id": "q-007",
            "question": "Within how many seconds does the diesel generator start after mains power fails?",
            "category": "numerical",
            "answerable": True,
            "split": "test",
            "expected_answer": "12 seconds",
            "expected_doc_ids": [tx],
            "evidence": [
                ev(
                    tx,
                    "When mains power fails, the diesel generator starts within 12 seconds "
                    "and carries the full test cell load.",
                )
            ],
        },
        {
            "id": "q-008",
            "question": "How long are intake records and raw spectral files retained?",
            "category": "multi_hop",
            "answerable": True,
            "split": "test",
            "expected_answer": "Intake records: seven years; raw spectral files: 18 months.",
            "expected_doc_ids": [ip, hb],
            "evidence": [
                ev(ip, "Intake records are retained for seven years."),
                ev(hb, "Raw spectral files are kept for 18 months."),
            ],
        },
        {
            "id": "q-009",
            "question": "When must the Lead Analyst review the shift logs?",
            "category": "explanatory",
            "answerable": True,
            "split": "dev",
            "expected_answer": "Within 48 hours of each observing night.",
            "expected_doc_ids": [hb],
            "evidence": [
                ev(hb, "The Lead Analyst reviews the shift logs within 48 hours of each observing night.")
            ],
        },
        {
            "id": "q-010",
            "question": "How often is the cooling loop checked?",
            "category": "ambiguous",
            "answerable": True,
            "split": "test",
            "expected_answer": "Every 14 days.",
            "expected_doc_ids": [tx],
            "evidence": [ev(tx, "The cooling loop receives a visual inspection every 14 days.")],
        },
        {
            "id": "q-011",
            "question": "What is the phone number of the observatory director?",
            "category": "unanswerable",
            "answerable": False,
            "split": "test",
            "expected_answer": None,
            "expected_doc_ids": [],
            "evidence": [],
        },
        {
            "id": "q-012",
            "question": "Which company manufactured the diesel generator?",
            "category": "unanswerable",
            "answerable": False,
            "split": "test",
            "expected_answer": None,
            "expected_doc_ids": [],
            "evidence": [],
        },
    ]

    dataset = {
        "dataset_version": "1.0.0",
        "corpus_manifest_sha256": manifest_sha,
        "created_at": date(2026, 12, 17).isoformat(),
        "questions": questions,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / "dataset_v1.0.0.json"
    out.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} and {out}")
    for filename, doc_id in doc_ids.items():
        print(f"  {filename}: doc_id={doc_id}")


if __name__ == "__main__":
    main()
