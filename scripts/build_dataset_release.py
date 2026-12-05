#!/usr/bin/env python3
"""Build the public dataset Rzoro/legal-rag-suite in a local folder. Uploads nothing.

Usage:
    python3 -I scripts/build_dataset_release.py OUT_DIR
    python3 -I scripts/build_dataset_release.py manifest REVISION OUT_JSON

manifest writes the data manifest of the public release (the public repo's data_manifest.json):
the released files with the hashes of the private manifest (the same bytes), pinned to REVISION
of Rzoro/legal-rag-suite. scripts/fetch_data.py fetch reads it unchanged.

Takes the files of the private working dataset listed in data_manifest.json, keeps the release
scope (docs/decisions.md, Release scope, 2026-12-04), copies them from $PC_DATA, and checks each
copy's SHA-256 against the manifest, so the public files are byte for byte the ones the paper
used. Writes a dataset card (README.md) in place of the private README.

Released: the US Code XML download, the section table, the search indexes, the items (train,
dev, test, Title 42 test), and the fine-tuning trajectories. Not released: run logs (runs/),
the item pre-screen judge outputs, drafts, the pilot set, and the review sheets (*.md).
"""
import fnmatch
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "Rzoro/legal-rag-suite"
CODE = "https://github.com/m-np/pocket-counsel-release"
EXCLUDE = ["runs/*", "*.md", "items/handcheck/*", "*draft*", "items/pilot_v0.jsonl"]
NOTICE = ("Section text was downloaded from the United States Code website "
          "(https://uscode.house.gov/), OLRC release point 119-136. It is not the official "
          "version of the law. The Office of the Law Revision Counsel does not endorse this "
          "study and did not participate in it.")


def released(path):
    return not any(fnmatch.fnmatch(path, pat) for pat in EXCLUDE)


def select(manifest_files):
    return sorted(p for p in manifest_files if released(p))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def card(counts_main, counts_t42):
    def row(split, counts):
        return " | ".join(str(counts.get(f"{split} {t}", "--")) for t in ["T1", "T2", "T3", "T4", "T5A", "T5B"])
    main_test = sum(v for k, v in counts_main.items() if k.startswith("test") and k != "test T1")
    t42 = sum(counts_t42.values())
    L = ["---", "license: cc-by-4.0", "language:", "- en", "pretty_name: Pocket Counsel legal RAG suite",
         "task_categories:", "- question-answering", "- text-generation",
         "tags:", "- legal", "- agentic-rag", "- tool-use", "- us-code", "- citations",
         "size_categories:", "- 1K<n<10K",
         "configs:",
         "- config_name: test", "  data_files: items/test_t2_t5_v0.jsonl",
         "- config_name: test_t1", "  data_files: items/test_t1_v0.jsonl",
         "- config_name: dev", "  data_files: items/dev_t2_t5_v0.jsonl",
         "- config_name: test_t42", "  data_files: t42/items/test_t42_v1.jsonl",
         "- config_name: train_trajectories", "  data_files: finetune/train_v1.jsonl",
         "---", "",
         "# Pocket Counsel: legal RAG suite", "",
         "Task suite, corpus, and training trajectories for the Pocket Counsel study "
         "(\"How Small Can a Statute-Citing Agent Be?\"). An agent answers questions about US federal "
         "statutes with four tools (`search`, `read_section`, `answer_with_citations`, `abstain`) and "
         "must cite the sections it read. Every item has a programmatic gold label and a deterministic "
         "check; no LLM judge decides the score.", "",
         f"Code (environment, checkers, item builders, training, evaluation): {CODE}", "",
         "**Research data, not legal advice.**", "",
         "## Task types and counts", "",
         "T1 format and routing, T2 single-hop, T3 multi-hop, T4 exceptions, T5 abstention "
         "(A: topic absent from the corpus; B: topic present, detail absent).", "",
         "| Split | T1 | T2 | T3 | T4 | T5A | T5B |", "|---|---|---|---|---|---|---|",
         f"| dev | {row('dev', counts_main)} |", f"| test | {row('test', counts_main)} |",
         f"| test, Title 42 | {row('test', counts_t42)} |", "",
         f"The main test has {main_test} agent items (T2 to T5) and 200 T1 items; the Title 42 test has "
         f"{t42} items. Test sets are frozen: per-item SHA-256 hashes are in the code repository "
         "(`eval/test_manifest_v0.json`, `eval/test_manifest_t42_v1.json`).", "",
         "## Layout", "",
         "| Path | What |", "|---|---|",
         "| `raw/xml_uscAll@119-136.zip` | OLRC bulk USLM XML, release point 119-136 |",
         "| `sections/` | Section table for Titles 15, 18, 29, split units (chapters), slot table, outside-corpus sections for T5A |",
         "| `index/bge-base-v0/`, `index/bge-base-t42/` | Search indexes (chunks, embeddings, manifest) for the main corpus and the four-title Title 42 corpus |",
         "| `retrieval/` | Retriever check questions |",
         "| `items/` | Items by type and split; `test_*` and `dev_*` are the evaluation sets; `train_*` the training items and subsets |",
         "| `finetune/` | Gold trajectories for fine-tuning (`train_v1.jsonl` trains the main sweep; `dev_v0.jsonl` for early stopping; `train_v0`, `train_p2` earlier and ablation versions) |",
         "| `t42/` | Title 42 transfer test: four-title section table and test items |", "",
         "Download with `scripts/fetch_data.py fetch` from the code repository; it checks every file's SHA-256.", "",
         "## How the data was made", "",
         "Items come from templates filled with slots extracted from the statute text by rules. "
         "Splits are by chapter, never by item, and 30% of question templates are held out for test. "
         "Part of the T4 (exception) dev and test items, and the paraphrased subjects of the T2 para items, "
         "were drafted by an LLM (Claude) from the statute text. A script checks that every T4 quote occurs in its "
         "section, and all dev and test items went through the two-stage hand-check described in the paper. Training trajectories are programmatic: a scripted "
         "policy searches, reads, and answers or abstains. No proprietary model output is in the training data.", "",
         "## License and source", "",
         "Items, trajectories, and indexes: CC BY 4.0. The statute text is a work of the US Government and "
         "is not subject to copyright (17 U.S.C. 105).", "",
         NOTICE, "",
         "## Citation", "",
         "Mandar Narendra Parab. *Pocket Counsel: How Small Can a Statute-Citing Agent Be?* (arXiv link to be added).", ""]
    return "\n".join(L)


def build(out, data=None, manifest=None):
    data = Path(data or os.environ.get("PC_DATA") or sys.exit("set PC_DATA"))
    manifest = manifest or json.loads((ROOT / "data_manifest.json").read_text())
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    files = [p for p in select(manifest["files"]) if p != "README.md"]
    for p in files:
        dst = out / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data / p, dst)
        if sha256(dst) != manifest["files"][p]["sha256"]:
            raise SystemExit(f"{p}: SHA-256 differs from data_manifest.json")
    counts_main = json.loads((ROOT / "eval" / "test_manifest_v0.json").read_text())["counts"]
    counts_t42 = json.loads((ROOT / "eval" / "test_manifest_t42_v1.json").read_text())["counts"]
    (out / "README.md").write_text(card(counts_main, counts_t42))
    return files


def public_manifest(revision, manifest=None):
    manifest = manifest or json.loads((ROOT / "data_manifest.json").read_text())
    files = {p: manifest["files"][p] for p in select(manifest["files"]) if p != "README.md"}
    return {"repo_id": REPO_ID, "repo_type": "dataset", "revision": revision, "files": files,
            "xml": manifest["xml"]}


def main(argv):
    if len(argv) >= 4 and argv[1] == "manifest":
        Path(argv[3]).write_text(json.dumps(public_manifest(argv[2]), indent=1) + "\n")
        print(f"wrote {argv[3]} for {REPO_ID} revision {argv[2]}")
        return 0
    if len(argv) < 2:
        print(__doc__)
        return 2
    files = build(argv[1])
    size = sum((Path(argv[1]) / p).stat().st_size for p in files)
    print(f"{len(files)} files, {size / 1e6:.1f} MB, plus README.md, in {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
