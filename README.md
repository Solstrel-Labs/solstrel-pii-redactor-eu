# Solstrel PII Redactor EU (`v1.1.0`)

**~~Large~~ Language Models** — Compact (`10.5–82.0 MB`), Apache-2.0, CPU-first multilingual PII & secrets pseudonymisation models covering **6 European languages** (`en`, `de`, `fr`, `es`, `it`, `nl`). Works drop-in with standard `transformers.pipeline("token-classification", ...)` or zero-PyTorch ONNX Runtime (`solstrel_pii`) with optional Split-Graph L4 Early-Exit (`~2.8×` faster on clean enterprise documents).

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Solstrel--Labs-yellow.svg)](https://huggingface.co/Solstrel-Labs)
[![Interactive Explorer](https://img.shields.io/badge/HF_Space-Interactive_Explorer-emerald.svg)](https://huggingface.co/spaces/Solstrel-Labs/solstrel-pii-redactor-eu-demo)
[![Compliance](https://img.shields.io/badge/Compliance-GDPR%20%7C%20HIPAA%20%7C%20PCI--DSS-green.svg)](#enterprise-compliance-bundle)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/quickstart_cpu.ipynb)
[![Localize & Retrain](https://img.shields.io/badge/Colab-Localize_%26_Retrain_(5_min)-orange.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/localize_and_finetune.ipynb)

### Evaluate on Your Own Data (Zero GPU)
- **Benchmark on My Data (CPU Speed, Size & Accuracy):** [![Benchmark on My Data](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/benchmark_my_data.ipynb) (`notebooks/benchmark_my_data.ipynb`)
- **Interactive Explorer Space (Browser, Zero Setup):** [`Solstrel-Labs/solstrel-pii-redactor-eu-demo`](https://huggingface.co/spaces/Solstrel-Labs/solstrel-pii-redactor-eu-demo)
- **CPU Quickstart & Pseudonymisation Demo:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/quickstart_cpu.ipynb) (`notebooks/quickstart_cpu.ipynb`)
- **5-Minute Localize & Retrain to Your Jurisdiction/Company:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/localize_and_finetune.ipynb) (`notebooks/localize_and_finetune.ipynb`)
- **CLI Custom Fine-Tune & ONNX Export Script:** [`scripts/finetune_custom_pii.py`](scripts/finetune_custom_pii.py)
- **Companion Prompt-Injection Guard:** [`Solstrel-Labs/solstrel-mcp-guard`](https://github.com/Solstrel-Labs/solstrel-mcp-guard) (OWASP ASI01/ASI02)

---

## Quickstart

### Standard `transformers` Pipeline (Drop-In)

```python
from transformers import pipeline

pii = pipeline(
    "token-classification",
    model="Solstrel-Labs/solstrel-pii-redactor-eu-small",
    aggregation_strategy="simple",
)
print(pii("Wire 412.50 EUR to Lukas Bergmann (DE89 3704 0044 0532 0130 00), l.bergmann@t-online.de."))
```

### Zero-PyTorch CPU ONNX Runtime (`solstrel-pii`)

```bash
pip install solstrel-pii
```

```python
from solstrel_pii import PIIRedactor, RedactionPolicy

# 1. Load directly from Hugging Face Hub (zero PyTorch!)
redactor = PIIRedactor.from_pretrained("small")  # "pro", "small", or "nano"
text = "Wire 412.50 EUR to Lukas Bergmann (DE89 3704 0044 0532 0130 00), l.bergmann@t-online.de."

masked, restore_map = redactor.pseudonymize(text)
print(masked)
# -> Wire 412.50 EUR to <PERSON_1> (<BANK_ACCOUNT_1>), <EMAIL_1>.

# 2. Zero-retrain jurisdiction/company policy (no GPU needed)
policy = RedactionPolicy(
    mode="regulatory",                                # boosts recall on ambiguous tokens
    exclude_entities={"ORGANIZATION", "DATE"},        # avoid over-redacting B2B orgs/dates
    custom_patterns={"NZ_IRD": r"\b\d{2,3}-\d{3}-\d{3}\b"},
)
spans = redactor.detect(text, policy=policy)
```

---

## Model Selection & Benchmarks

*`ai4privacy/pii-masking-300k` (validation split, canonical 29-entity map) is strictly unseen zero-shot — zero rows from any split of `ai4privacy` were used in training. `google-research-datasets/mbpp` is evaluated on the held-out `test` split (250 Python functions, zero overlap with the `train` split code negatives).*

| Model | ONNX Size | Params | `L=64` CPU | Blind 6-Lang Crit Recall | **0-Shot `ai4privacy` F2 / Typed F1** | **Python Code FPR** *(`mbpp` test, 250 fns)* | **Enterprise Probes** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`solstrel-pii-redactor-eu-pro`**](https://huggingface.co/Solstrel-Labs/solstrel-pii-redactor-eu-pro) | **82.0 MB** | `85.4M` | `~19 ms` (`~8 ms` L4 exit) | **`99.4%`** | **`77.3%`** / `65.9%` | **`0.00%`** (`0/250`) | **`37/37`** (`0` decoy FP) |
| [**`solstrel-pii-redactor-eu-small`**](https://huggingface.co/Solstrel-Labs/solstrel-pii-redactor-eu-small) | **34.4 MB** | `35.6M` | **`10.4 ms`** (`~3.6 ms` L4 exit) | **`98.0%`** | `71.9%` / **`67.7%`** | **`0.00%`** (`0/250`) | `36/37` (`0` decoy FP) |
| [**`solstrel-pii-redactor-eu-nano`**](https://huggingface.co/Solstrel-Labs/solstrel-pii-redactor-eu-nano) | **10.5 MB** | `10.8M` | **`3.5 ms`** | `93.5%` | `65.8%` / `61.4%` | **`0.00%`** (`0/250`) | `35/37` (`0` decoy FP) |
| *`iiiorg/piiranha-v1` (CC-BY-NC-ND)* | *1,120 MB* | *280M* | *~180 ms* | *—* | *64.7%* / *—* | *3.20% (8/250)* | *25/37 (1 decoy FP)* |

---

## Where It Fits & Where It Loses

- **Pseudonymisation vs. Anonymisation (EDPB Guidelines 01/2025):** Whenever output is paired with a `restore_map`, the transformed text remains **pseudonymised personal data** under GDPR, not legal anonymisation. Apply the same access control and retention policy to the restore map as to raw personal data.
- **Language Scope:** Trained and evaluated on **6 European languages** (`en`, `de`, `fr`, `es`, `it`, `nl`). Other European and non-Latin languages are not yet validated on this checkpoint.
- **Zero-Shot Custom Schemas:** Outside the 29 canonical entities, larger zero-shot NER models (e.g., GLiNER) can tag arbitrary custom entity names without fine-tuning. For organization-specific identifiers, use `RedactionPolicy` regex rules or the 5-minute custom fine-tune notebook.
- **Long Documents:** Single-window inference truncates at 384 tokens; use stride-128 sliding-window chunking (default in `solstrel_pii`) for longer documents.

---

## Localize & Retrain to Your Jurisdiction or Company

Different jurisdictions and organizations define PII differently (e.g., NZ IRD/NHI, German Steuer-ID, French NIR, internal patient/case IDs, or whether `ORGANIZATION` / `DATE` count as PII). Two localization paths are supported:

1. **Zero-Retrain Runtime Policy (`RedactionPolicy`):** Toggle `regulatory` vs `balanced` mode, exclude non-sensitive entity types, or register custom regex/validator patterns in Python.
2. **5-Minute Custom Fine-Tuning & Re-Export to `QUInt8` ONNX:** Add arbitrary country- or company-specific entity labels from JSONL using [`scripts/finetune_custom_pii.py`](scripts/finetune_custom_pii.py) or [`notebooks/localize_and_finetune.ipynb`](https://colab.research.google.com/github/Solstrel-Labs/solstrel-pii-redactor-eu/blob/main/notebooks/localize_and_finetune.ipynb).

---

## How It Works

1. **Zero-`<unk>` UTF-8 Byte-Fallback Vocab Slicing:** Standard multilingual encoders spend ~70% of parameters on oversized embedding tables, while naive vocab trimming collapses European proper nouns and IBANs to `<unk>`. Native UTF-8 byte-fallback slicing (`32k` Pro/Small, `8k` Nano) cuts disk size up to **98%** with zero `<unk>` collapse and standard `tokenizer.json` compatibility.
2. **Hybrid Checksum Safety Net + Sliding-Window Union Merge:** Combines contextual neural span detection with deterministic Luhn (credit cards), SEPA IBAN mod-97, EU VAT, and high-entropy secret validators (`sk_live_`, `ghp_`, AWS/JWT tokens), plus stride-128 sliding windows for long enterprise documents.
3. **Standard `transformers` + `QUInt8` ONNX + Split-Graph L4 Early-Exit:** Ships native `ModernBertForTokenClassification` weights (`model.safetensors`), standard `onnx/model_quantized.onnx` (Optimum / `transformers.js`), root `model.onnx`, and optional Split-Graph L4 early-exit files (`onnx/stage1_l4_quantized.onnx`, `onnx/stage2_l5_12_quantized.onnx`) for ~2.8× faster CPU screening of clean documents.

---

## 29 Supported Entities

`ACCOUNT_ID`, `AGE`, `BANK_ACCOUNT`, `COORDINATE`, `CREDIT_CARD`, `CREDIT_CARD_CVV`, `DATE`, `DATE_OF_BIRTH`, `DEVICE_ID`, `DRIVER_LICENSE`, `EMAIL`, `IP_ADDRESS`, `LICENSE_NUMBER`, `LOCATION`, `MAC_ADDRESS`, `MEDICAL_ID`, `NATIONAL_ID`, `ORGANIZATION`, `PASSPORT`, `PASSWORD`, `PERSON`, `PHONE`, `POSTCODE`, `SECRET`, `STREET_ADDRESS`, `TAX_ID`, `URL`, `USERNAME`, `VEHICLE_ID`

---

## Enterprise Compliance Bundle

Every Hugging Face model repository includes a 6-file audit-ready `compliance/` bundle:
- `compliance/AI_BOM.json` — Software & commercially permissive training data lineage (`CC-BY-4.0`, `Apache-2.0`, `CC0-1.0`; zero `CC-BY-NC`/`NC-ND`)
- `compliance/EVAL_REPORT.json` — Structured per-suite recall, F2, F1, and source-code FPR metrics
- `compliance/SECURITY_AUDIT.md` — Threat model, checksum verification, and failure-mode controls
- `compliance/DEPLOYMENT_GUIDE.md` — CPU sizing, sliding-window chunking, and air-gapped deployment guide
- `compliance/REGULATORY_MAPPING.md` — GDPR Art. 4/25/32, HIPAA Safe Harbor, and PCI-DSS mapping
- `compliance/SHA256SUMS.txt` — Cryptographic checksums for `config.json`, `tokenizer.json`, `model.safetensors`, and ONNX artifacts

## Citation

```bibtex
@misc{solstrel2026piiredactor,
  title  = {Solstrel PII Redactor EU v1.1: Compact 10-82 MB Apache-2.0 CPU Multilingual PII Pseudonymisation Models},
  author = {Solstrel Labs},
  year   = {2026},
  url    = {https://github.com/Solstrel-Labs/solstrel-pii-redactor-eu}
}
```
