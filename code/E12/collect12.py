"""E12 · collect training results: merge each language's model_L*.json, in selection order, into results/model.json,
and train_L*.json into results/train_meta.json.

Usage: python collect12.py DIR   # DIR holds the json files extracted from Kaggle results.zip
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = sys.argv[1]
    langs = json.load(open(os.path.join(HERE, "langs.json")))
    model, meta, missing = [], [], []
    for L in langs:
        p, q = os.path.join(src, f"model_L{L}.json"), os.path.join(src, f"train_L{L}.json")
        if not (os.path.exists(p) and os.path.exists(q)):
            missing.append(L)
            continue
        model.append(json.load(open(p)))
        meta.append(json.load(open(q)))
    if missing:
        raise SystemExit(f"missing {len(missing)} languages: {missing}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(model, open(os.path.join(HERE, "results", "model.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(HERE, "results", "train_meta.json"), "w"), indent=1)
    devs = sorted({m["device"] for m in meta})
    steps = sorted({m["steps"] for m in meta})
    seeds = sorted({tuple(m["seeds"]) for m in meta})
    print(f"{len(model)} languages; device {devs}; steps {steps}; seeds {seeds}")
    print("median training seconds (25 runs per language)", sorted(m["train_seconds"] for m in meta)[len(meta) // 2])


if __name__ == "__main__":
    main()
