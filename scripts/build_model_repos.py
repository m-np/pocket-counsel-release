#!/usr/bin/env python3
"""Build the 17 public adapter repos (one per base model) in a local folder. Uploads nothing.

Usage:
    python3 -I scripts/build_model_repos.py licenses LICENSE_DIR
    python3 -I scripts/build_model_repos.py verify SRC_DIR
    python3 -I scripts/build_model_repos.py build SRC_DIR LICENSE_DIR OUT_DIR

SRC_DIR is a download of the private repo Rzoro/pocket-counsel-adapters with m3/<job>/adapter/.
Release scope (docs/decisions.md, Release scope, 2026-12-04): main-sweep adapters only, seeds
s0 to s2 as subfolders. Not released: ablation adapters, full fine-tunes, lr/gate/pilot runs,
train_log.jsonl.

licenses  downloads each base model's LICENSE file at its pinned revision, where the base repo
          has one (small text files; needs an HF token with access to the gated repos).
          Falcon-H1 repos have none: their license_link page is saved by hand as
          LICENSE_DIR/tiiuae__<model>.LICENSE (see the header of that file).
verify    checks each downloaded adapter against the SHA-256 that Hugging Face stores for it at
          the adapter revision recorded in results/m3/runs.jsonl (the file the paper scored).
build     writes OUT_DIR/<repo name>/ with README.md (model card), the license file, and
          s0/ s1/ s2/ holding adapter_config.json and adapter_model.safetensors. The PEFT
          auto-generated README is dropped. Scores come from results/ext/summary.json, the
          file behind the paper's main table.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from adapters import MODEL_REVISIONS  # noqa: E402

PRIVATE_REPO = "Rzoro/pocket-counsel-adapters"
OWNER = "Rzoro"
DATASET = "Rzoro/legal-rag-suite"
CODE = "https://github.com/m-np/pocket-counsel-release"
KEEP = ["adapter_config.json", "adapter_model.safetensors"]
SEEDS = [0, 1, 2]

FAIR_NC = {"license": "other", "license_name": "fair-noncommercial-research-license",
           "gated": True, "summary": "FAIR Noncommercial Research License v1 (noncommercial research only)"}
FALCON = {"license": "other", "license_name": "falcon-llm-license",
          "license_link": "https://falconllm.tii.ae/falcon-terms-and-conditions.html",
          "gated": False, "summary": "Falcon-LLM License (with its Acceptable Use Policy)",
          # TII Falcon License: section 4 (copy of the license; use restrictions passed on),
          # section 5 (Acceptable Use Policy), section 6 (publication statement).
          "card_note": "These adapters are built using artificial intelligence technology from "
                       "the Technology Innovation Institute.",
          "use_policy": "Use must comply with the Falcon Acceptable Use Policy hosted at "
                        "https://falconllm.tii.ae (TII Falcon License, section 5)."}
APACHE = {"license": "apache-2.0", "license_link": "https://www.apache.org/licenses/LICENSE-2.0", "gated": False, "summary": "Apache License 2.0"}
GEMMA = {"license": "gemma", "license_link": "https://ai.google.dev/gemma/terms", "gated": False,
         "summary": "Gemma Terms of Use (with the Gemma Prohibited Use Policy)",
         "notice": "Gemma is provided under and subject to the Gemma Terms of Use found at "
                   "ai.google.dev/gemma/terms",
         # Gemma Terms 3.1: pass on the use restrictions; ship the notice in a NOTICE file.
         "use_policy": "Use is subject to the Gemma Prohibited Use Policy: "
                       "https://ai.google.dev/gemma/prohibited_use_policy"}
QWEN_RESEARCH = {"license": "other", "license_name": "qwen-research",
                 "license_link": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE",
                 "gated": True, "summary": "Qwen Research License (noncommercial research only)",
                 # Qwen Research License 3c (NOTICE file) and 4b ("Built with Qwen" in the docs).
                 "notice": "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, "
                           "Copyright (c) Alibaba Cloud. All Rights Reserved",
                 "card_note": "Built with Qwen."}


def license_for(model_id):
    if model_id.startswith("facebook/MobileLLM-R1-"):
        return dict(FAIR_NC, license_link=f"https://huggingface.co/{model_id}/blob/main/LICENSE")
    if model_id.startswith("tiiuae/Falcon-H1-"):
        return dict(FALCON)
    if model_id.startswith("google/gemma-3-"):
        return dict(GEMMA)
    if model_id == "Qwen/Qwen2.5-3B-Instruct":
        return dict(QWEN_RESEARCH)
    if model_id.startswith(("Qwen/Qwen2.5-", "HuggingFaceTB/SmolLM2-")):
        return dict(APACHE)
    raise KeyError(f"no license rule for {model_id}")


def repo_name(model_id):
    return f"{OWNER}/pocket-counsel-{model_id.split('/', 1)[1].lower()}-lora"


def load_runs(path=ROOT / "results" / "m3" / "runs.jsonl"):
    """Main-sweep job rows grouped by base model: {model_id: {seed: row}}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["model_id"], {})[r["seed"]] = r
    return out


def check_runs(runs, summary_models):
    """Every summarized model has exactly seeds 0-2 and a pinned base revision."""
    assert sorted(runs) == sorted(summary_models), (sorted(runs), sorted(summary_models))
    for mid, seeds in runs.items():
        assert sorted(seeds) == SEEDS, (mid, sorted(seeds))
        assert all(r["revision"] == MODEL_REVISIONS[mid] for r in seeds.values()), mid


def num(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def front_matter(model_id, lic):
    lines = ["---", f"base_model: {model_id}", "base_model_relation: adapter", "library_name: peft",
             f"license: {lic['license']}"]
    if lic.get("license_name"):
        lines.append(f"license_name: {lic['license_name']}")
    if lic.get("license_link"):
        lines.append(f"license_link: {lic['license_link']}")
    lines += ["language:", "- en", f"datasets:", f"- {DATASET}", "pipeline_tag: text-generation",
              "tags:", "- lora", "- legal", "- agentic-rag", "- tool-use", "- pocket-counsel"]
    if lic["gated"]:
        lines += ["extra_gated_prompt: >-",
                  f"  This adapter is a derivative of {model_id} and is shared under the base",
                  f"  model's license ({lic['summary']}). You must accept that license to download it.",
                  "extra_gated_fields:",
                  "  I accept the base model's license and will use this adapter for noncommercial research only: checkbox"]
    return lines + ["---", ""]


def model_card(model_id, seeds, summary, lic):
    """README.md text for one base model's repo."""
    p, ci = summary["point"], summary["ci95"]["score"]
    short = model_id.split("/", 1)[1]
    cfg = seeds[0].get("lora") or {}
    L = front_matter(model_id, lic)
    L += [f"# Pocket Counsel LoRA adapters for {short}", ""]
    if lic.get("card_note"):
        L += [f"**{lic['card_note']}**", ""]
    L += [
          f"LoRA adapters that fine-tune [{model_id}](https://huggingface.co/{model_id}) "
          "to run an agentic retrieval loop over US statutes: search the US Code, read sections, "
          "and answer with citations to the sections it read, or abstain. They come from the "
          "main size sweep of the Pocket Counsel study (\"How Small Can a Statute-Citing Agent Be?\").", "",
          "**Research artifact, not legal advice.** The adapters were trained and tested on US Code "
          "Titles 15, 18, and 29 (OLRC release point 119-136). Do not rely on their answers for any legal matter.", "",
          "## Contents", "",
          "One adapter per training seed, each in its own folder. The three seeds share the data, recipe, "
          "and learning rate; they differ only in the random seed.", "",
          "| Folder | Seed | Learning rate | Best epoch | Base model revision |",
          "|---|---|---|---|---|"]
    for s in SEEDS:
        r = seeds[s]
        L.append(f"| `s{s}/` | {s} | {r['lr']:.0e} | {r['best_epoch']} | `{r['revision'][:12]}` |")
    L += ["", "## Results (main test, mean over the three seeds)", "",
          "Primary metric: `success_recovered`, the share of items the agent solves, scored by "
          "deterministic checks (no LLM judge). Score is the mean over task types T2 to T5; the "
          "interval is a 95% cluster bootstrap over split units. Same numbers as the paper's main table.", "",
          "| Score [95% CI] | T1 | T2 | T3 | T4 | T5 | Citation support |", "|---|---|---|---|---|---|---|",
          f"| {p['score']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {num(p.get('T1'))} | {num(p.get('T2'))} | "
          f"{num(p.get('T3'))} | {num(p.get('T4'))} | {num(p.get('T5'))} | {num(p.get('citation support'))} |", "",
          "T1 format and routing, T2 single-hop, T3 multi-hop, T4 exceptions, T5 abstention.", "",
          "## Use", "",
          "The adapters expect the study's agent environment: its system prompt, its four tools "
          "(`search`, `read_section`, `answer_with_citations`, `abstain`), the section table, and "
          f"the search index. The environment and the evaluation script are in the code repository: {CODE} "
          "(`scripts/eval_lora.py`). Load the base model at the revision in the table above.", "",
          "```python",
          "from transformers import AutoModelForCausalLM, AutoTokenizer",
          "from peft import PeftModel", "",
          f'base = AutoModelForCausalLM.from_pretrained("{model_id}", revision="{seeds[0]["revision"]}")',
          f'tok = AutoTokenizer.from_pretrained("{model_id}", revision="{seeds[0]["revision"]}")',
          f'model = PeftModel.from_pretrained(base, "{repo_name(model_id)}", subfolder="s0")',
          "```", "",
          "## Training", "",
          f"LoRA rank {cfg.get('r', '--')}, alpha {cfg.get('lora_alpha', '--')}, on the attention and MLP "
          "projections (the exact modules are in each adapter_config.json), trained on programmatic gold trajectories only (no output of a proprietary model). "
          f"Training data: [{DATASET}](https://huggingface.co/datasets/{DATASET}). The learning rate was chosen "
          "per model on the dev set, and training stopped early on dev loss. Full recipe in the paper and the code repository.", "",
          "## License", "",
          f"This adapter is a derivative of {model_id} and is released under the base model's license: "
          f"{lic['summary']}. See the LICENSE file in this repository."]
    if lic.get("notice"):
        L += ["", lic["notice"] + "."]
    if lic.get("use_policy"):
        L += ["", lic["use_policy"]]
    L += ["", "## Limitations", "",
          "One corpus (three titles of the US Code), English only, items built from templates. "
          "Exceptions (T4) and paraphrased questions remain hard for every size. "
          "See the paper's limitations section.", "",
          "## Citation", "",
          "Paper: Mandar Narendra Parab. *Pocket Counsel: How Small Can a Statute-Citing Agent Be?* "
          "(arXiv link to be added).", ""]
    return "\n".join(L)


def license_text(model_id, lic, license_dir):
    """(file name, text) of the license file to ship with the adapter."""
    f = Path(license_dir) / (model_id.replace("/", "__") + ".LICENSE")
    if f.exists():
        return "LICENSE", f.read_text()
    lines = [f"# License", "", f"These adapters are derivatives of {model_id} and are released under "
             f"the base model's license: {lic['summary']}."]
    if lic.get("license_link"):
        lines += ["", f"Full text: {lic['license_link']}"]
    if lic.get("use_policy"):
        lines += ["", lic["use_policy"]]
    return "LICENSE.md", "\n".join(lines) + "\n"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def adapter_dir(src, job):
    return Path(src) / "m3" / job / "adapter"


def build(src, license_dir, out, runs=None, summary=None):
    runs = runs or load_runs()
    summary = summary or json.loads((ROOT / "results" / "ext" / "summary.json").read_text())["models"]
    check_runs(runs, summary)
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    made = []
    for mid in sorted(runs):
        lic = license_for(mid)
        repo = out / repo_name(mid).split("/", 1)[1]
        seeds = runs[mid]
        cfg = json.loads((adapter_dir(src, seeds[0]["job"]) / "adapter_config.json").read_text())
        seeds[0] = dict(seeds[0], lora=cfg)
        for s in SEEDS:
            a = adapter_dir(src, seeds[s]["job"])
            c = json.loads((a / "adapter_config.json").read_text())
            assert c["base_model_name_or_path"] == mid, (a, c["base_model_name_or_path"])
            (repo / f"s{s}").mkdir(parents=True)
            for name in KEEP:
                shutil.copy2(a / name, repo / f"s{s}" / name)
        (repo / "README.md").write_text(model_card(mid, seeds, summary[mid], lic))
        name, text = license_text(mid, lic, license_dir)
        (repo / name).write_text(text)
        if lic.get("notice"):
            (repo / "NOTICE").write_text(lic["notice"] + ".\n")
        made.append((repo_name(mid), lic["gated"]))
    return made


def fetch_licenses(license_dir, runs=None):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    d = Path(license_dir)
    d.mkdir(parents=True, exist_ok=True)
    for mid in sorted(runs or load_runs()):
        try:
            p = hf_hub_download(mid, "LICENSE", revision=MODEL_REVISIONS[mid])
        except EntryNotFoundError:
            print(f"{mid}: no LICENSE file; the card links the terms")
            continue
        shutil.copy(p, d / (mid.replace("/", "__") + ".LICENSE"))
        print(f"{mid}: LICENSE saved")


def verify(src, runs=None):
    """Compare each local adapter file with the LFS SHA-256 at its recorded adapter revision."""
    from huggingface_hub import HfApi
    api, bad = HfApi(), []
    for mid, seeds in sorted((runs or load_runs()).items()):
        for s, r in sorted(seeds.items()):
            path = f"m3/{r['job']}/adapter/adapter_model.safetensors"
            info = api.get_paths_info(PRIVATE_REPO, [path], revision=r["adapter_revision"])[0]
            ok = info.lfs.sha256 == sha256(Path(src) / path)
            bad += [] if ok else [r["job"]]
            print(f"{'ok ' if ok else 'BAD'} {r['job']}")
    return bad


def main(argv):
    if len(argv) >= 3 and argv[1] == "licenses":
        fetch_licenses(argv[2])
        return 0
    if len(argv) >= 3 and argv[1] == "verify":
        bad = verify(argv[2])
        print(f"{len(bad)} mismatches")
        return 1 if bad else 0
    if len(argv) >= 5 and argv[1] == "build":
        for repo, gated in build(argv[2], argv[3], argv[4]):
            print(repo, "(gated)" if gated else "")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
