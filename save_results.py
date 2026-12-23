"""Save the numbers behind the Performance and Dataset pages, so the online app needs no full dataset.
Run once on a computer that has the FULL data in data/train and data/test:  python save_results.py
Writes results/test_slices.csv (every test slice) and results/dataset_stats.csv (every training mask).
The calculations are the same as run_patient() and dataset_stats() in app.py."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image

import config
from data import find_pair_folders, list_pairs, make_lookup, train_val_pairs
from predict import device, load_model

S = config.IMG_SIZE
OUT = config.ROOT / "results"


def test_slices(model, lookup):
    found = find_pair_folders(config.TEST_DIR)
    rows = []
    for folder, (img_dir, mask_dir) in sorted(found.items(), key=lambda kv: int(kv[0].name[1:])):
        pairs = list_pairs(img_dir, mask_dir)
        print(f"{folder.name}: {len(pairs)} slices")
        for start in range(0, len(pairs), config.BATCH_SIZE):
            part = pairs[start:start + config.BATCH_SIZE]
            greys = [Image.open(i).convert("L") for i, _ in part]
            images = np.array([np.array(g.resize((S, S), Image.Resampling.BILINEAR)) for g in greys])
            x = torch.from_numpy(images / 255.0).float()[:, None].to(device)
            with torch.no_grad():
                preds = model(x).argmax(1).cpu().numpy()
            for k, (grey, pred, (_, mask_path)) in enumerate(zip(greys, preds, part)):
                liver = np.array(grey.resize((S, S))) > 0
                true = lookup[np.array(Image.open(mask_path).convert("L").resize((S, S), Image.Resampling.NEAREST))]
                p, t = pred == 1, true == 1
                rows.append({"patient": folder.name, "slice": start + k, "liver": int(liver.sum()),
                             "pred": int(p.sum()), "true": int(t.sum()), "inter": int((p & t).sum())})
    return pd.DataFrame(rows)


def dataset_stats():
    def tumor_share(pair):
        return (np.array(Image.open(pair[1]).convert("L")) > 0).mean() * 100

    parts = []
    with ThreadPoolExecutor(8) as pool:
        for split, pairs in zip(("Training", "Validation"), train_val_pairs()):
            parts.append(pd.DataFrame({"Split": split, "Tumor %": list(pool.map(tumor_share, pairs))}))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    model, info = load_model()
    test_slices(model, make_lookup(info["values"])).to_csv(OUT / "test_slices.csv", index=False)
    dataset_stats().to_csv(OUT / "dataset_stats.csv", index=False, float_format="%.5f")
    print("saved to", OUT)
