"""Builds data.csv (text, label, split) from the official AfriSenti Twi files.
Usage: git clone https://github.com/afrisenti-semeval/afrisent-semeval-2023
       python prepare_data.py afrisent-semeval-2023/data/twi data.csv
Labels: positive -> 0, neutral -> 1, negative -> 2 (the numeric ids of the Hugging Face copy)."""
import sys, os, pandas as pd
src, out = sys.argv[1], sys.argv[2]
d = pd.concat([pd.read_csv(os.path.join(src, f + ".tsv"), sep="\t").assign(split=s) for f, s in [("train", "train"), ("dev", "validation"), ("test", "test")]])
d = d.rename(columns={"tweet": "text"}); d["label"] = d["label"].map({"positive": 0, "neutral": 1, "negative": 2})
assert d.label.notna().all() and list(d.split.value_counts()[["train", "validation", "test"]]) == [3481, 388, 949], "unexpected input files"
d[["text", "label", "split"]].to_csv(out, index=False, encoding="utf-8"); print("wrote", len(d), "tweets to", out)
