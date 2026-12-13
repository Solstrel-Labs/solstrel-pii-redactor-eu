"""Localize & Retrain Solstrel PII Redactor on Your Country or Company Entity Schema (<5 min on T4 / laptop GPU).

Input JSONL format (one JSON object per line):
  {"text": "Patient Kiwi-9921 (IRD 123-456-789) called from Auckland.",
   "spans": [{"start": 8, "end": 17, "label": "INTERNAL_PATIENT_ID"}, {"start": 23, "end": 34, "label": "NZ_IRD"}]}

Exports a zero-PyTorch QUInt8 ONNX model + tokenizer ready for `PIIRedactor(onnx_path, tokenizer_path)`.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoModel, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True, help="Path to your custom char-span JSONL dataset")
    ap.add_argument("--base_model", default="jhu-clsp/mmBERT-small", help="Base Apache-2.0 backbone")
    ap.add_argument("--layers", type=int, default=12, help="Number of transformer layers (4=Nano, 12=Small/Pro)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--recall_weight", type=float, default=3.5, help="FN penalty multiplier on PII tokens vs O")
    ap.add_argument("--out_dir", default="custom_pii_onnx")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    entities = sorted({s["label"] for r in rows for s in r.get("spans", [])})
    labels = ["O"] + [f"{p}-{e}" for e in entities for p in ("B", "I")]
    label2id = {l: i for i, l in enumerate(labels)}
    print(f"[LOCALIZE] {len(rows)} docs | {len(entities)} custom entities: {entities}")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    cfg = AutoConfig.from_pretrained(args.base_model)
    cfg.reference_compile = False
    enc = AutoModel.from_pretrained(args.base_model, config=cfg)
    enc.layers = nn.ModuleList(list(enc.layers)[:args.layers])
    enc.config.num_hidden_layers = args.layers

    class CustomPII(nn.Module):
        def __init__(self, encoder, hidden, num_labels):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(hidden, num_labels)
        def forward(self, input_ids, attention_mask):
            return self.head(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomPII(enc, cfg.hidden_size, len(labels)).to(device)
    cls_w = torch.tensor([1.0] + [args.recall_weight] * (len(labels) - 1), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Encode examples
    encoded = []
    for r in rows:
        e = tok(r["text"], truncation=True, max_length=384, return_offsets_mapping=True)
        y = [-100 if (s == 0 and en == 0) else 0 for s, en in e["offset_mapping"]]
        for sp in r.get("spans", []):
            first = True
            for ti, (ts, te) in enumerate(e["offset_mapping"]):
                if ts == 0 and te == 0: continue
                if max(ts, sp["start"]) < min(te, sp["end"]):
                    y[ti] = label2id[f"{'B' if first else 'I'}-{sp['label']}"]
                    first = False
        encoded.append((e["input_ids"], y))

    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for ids, y in encoded:
            ids_t = torch.tensor([ids], device=device)
            msk_t = torch.ones_like(ids_t)
            y_t = torch.tensor([y], device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids_t, msk_t).view(-1, len(labels)), y_t.view(-1), weight=cls_w, ignore_index=-100)
            loss.backward(); opt.step(); tot += loss.item()
        print(f"  ep {ep}/{args.epochs} | loss={tot/max(len(encoded),1):.4f}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / "model_fp32.onnx"; q8 = out_dir / "model.onnx"
    model.cpu().eval()
    dummy = torch.ones((1, 32), dtype=torch.long)
    torch.onnx.export(model, (dummy, dummy), str(fp32), input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17, dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logits": {0: "b", 1: "t"}})
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QUInt8)
    fp32.unlink(missing_ok=True)
    tok.save_pretrained(str(out_dir))
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"[DONE] Localized QUInt8 ONNX saved -> {q8} ({q8.stat().st_size/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
