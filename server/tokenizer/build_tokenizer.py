"""Build a tokenizer.json for TildeOpen-30b that matches the sentencepiece (slow) tokenizer exactly.

    python build_tokenizer.py MODEL_DIR OUT_DIR CORPUS.txt

MODEL_DIR holds the stock tokenizer files, CORPUS.txt any mixed-language text to compare on. Both mismatch
counts it prints should be 0. Then gzip OUT_DIR/tokenizer.json into this folder. See docs/ENGINEERING.md.
"""
import sys, json, os, shutil
from transformers import AutoTokenizer, LlamaTokenizerFast
d, out, corpus = sys.argv[1], sys.argv[2], sys.argv[3]
slow = AutoTokenizer.from_pretrained(d, use_fast=False)
j = json.loads(LlamaTokenizerFast.from_pretrained(d, from_slow=True).backend_tokenizer.to_str())
# 1. literal-space user symbols must not pre-split raw text (sentencepiece matches them after escaping)
j["added_tokens"] = [a for a in j["added_tokens"] if not (a["content"] and a["content"].strip(" ") == "")]
# 2. dummy prefix only at the very start of the text, not after every \n / \t added token
j["normalizer"] = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
j["pre_tokenizer"] = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False}
os.makedirs(out, exist_ok=True)
for fn in ["tokenizer.model", "special_tokens_map.json"]:
    shutil.copy(os.path.join(d, fn), out)
cfg = json.load(open(os.path.join(d, "tokenizer_config.json")))
cfg.pop("add_prefix_space", None)  # its presence makes transformers ignore tokenizer.json and reconvert (buggy)
cfg["tokenizer_class"] = "PreTrainedTokenizerFast"  # transformers 5 rebuilds LlamaTokenizer pipelines in code; the generic class loads tokenizer.json verbatim
json.dump(cfg, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=2)
open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8").write(json.dumps(j, ensure_ascii=False))

fast = AutoTokenizer.from_pretrained(out)
print(type(fast).__name__)
texts = open(corpus, encoding="utf-8").read()
samples = [texts[i:i+700] for i in range(0, len(texts), 700)]
samples += ["Geçen hafta Kadıköy'deki küçük bir kahvecide eski bir arkadaşımla buluştum.\n\nYıllardır görüşmemiştik ve",
            "  leading spaces\tand\ttabs\n\n\nmultiple newlines  ", "İĞÜŞÖÇığüşöç 2026 € ₺ 😀 漢字", " Merhaba", "Merhaba",
            "a  b   c    d        e\n    indented code\n\tx = 1", "Sayın Yönetim Kurulu,\n\n2026 yılı üçüncü çeyrek raporu ekte sunulmuştur.",
            "\nstarts with newline", "ends with space ", "x" * 50 + " " * 40 + "y"]
bad = [s for s in samples if fast.encode(s) != slow.encode(s)]
print("encode mismatches", len(bad), "/", len(samples))
for s in bad[:3]:
    a, b = slow.encode(s), fast.encode(s)
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    print(" ", repr(s[:40]), "\n   slow", slow.convert_ids_to_tokens(a[max(0,k-2):k+4]), "\n   fast", fast.convert_ids_to_tokens(b[max(0,k-2):k+4]))
dbad = [s for s in samples if fast.decode(slow.encode(s)) != slow.decode(slow.encode(s))]
print("decode mismatches", len(dbad))
for s in dbad[:2]:
    ids = slow.encode(s); print("  slow", repr(slow.decode(ids)[:70])); print("  fast", repr(fast.decode(ids)[:70]))
