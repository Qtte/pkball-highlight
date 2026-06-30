import argparse
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build manifest.csv from dataset/hit and dataset/noise folders."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory that contains hit/ and noise/ folders.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output manifest path. Default: <dataset-dir>/manifest.csv",
    )
    parser.add_argument("--hit-folder", default="hit")
    parser.add_argument("--noise-folder", default="noise")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=9)
    return parser.parse_args()


def source_group_from_name(path):
    name = path.stem
    if "__" in name:
        return name.split("__", 1)[0]
    return name


def assign_group_splits(groups, val_ratio, test_ratio, seed):
    unique_groups = list(dict.fromkeys(groups))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)
    num_groups = len(unique_groups)
    if num_groups == 0:
        return {}
    if num_groups < 3:
        return {group: "train" for group in unique_groups}

    num_test = max(1, int(round(num_groups * test_ratio)))
    num_val = max(1, int(round(num_groups * val_ratio)))

    while num_test + num_val > num_groups - 1:
        if num_val >= num_test and num_val > 1:
            num_val -= 1
        elif num_test > 1:
            num_test -= 1
        else:
            break

    test_groups = set(unique_groups[:num_test])
    val_groups = set(unique_groups[num_test : num_test + num_val])

    mapping = {}
    for group in unique_groups:
        if group in test_groups:
            mapping[group] = "test"
        elif group in val_groups:
            mapping[group] = "val"
        else:
            mapping[group] = "train"
    return mapping


def assign_stratified_file_splits(labels, val_ratio, test_ratio, seed):
    total_ratio = val_ratio + test_ratio
    indices = list(range(len(labels)))
    if len(indices) == 0:
        return {}
    if total_ratio <= 0:
        return {idx: "train" for idx in indices}
    if total_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be < 1")

    stratify_all = labels if len(set(labels)) > 1 else None
    try:
        train_idx, holdout_idx = train_test_split(
            indices,
            test_size=total_ratio,
            random_state=seed,
            stratify=stratify_all,
        )
    except ValueError:
        train_idx, holdout_idx = train_test_split(
            indices,
            test_size=total_ratio,
            random_state=seed,
        )

    split_by_index = {idx: "train" for idx in train_idx}
    if val_ratio == 0:
        for idx in holdout_idx:
            split_by_index[idx] = "test"
        return split_by_index
    if test_ratio == 0:
        for idx in holdout_idx:
            split_by_index[idx] = "val"
        return split_by_index

    test_share_in_holdout = test_ratio / total_ratio
    holdout_labels = [labels[idx] for idx in holdout_idx]
    stratify_holdout = holdout_labels if len(set(holdout_labels)) > 1 else None
    try:
        val_idx, test_idx = train_test_split(
            holdout_idx,
            test_size=test_share_in_holdout,
            random_state=seed,
            stratify=stratify_holdout,
        )
    except ValueError:
        val_idx, test_idx = train_test_split(
            holdout_idx,
            test_size=test_share_in_holdout,
            random_state=seed,
        )

    for idx in val_idx:
        split_by_index[idx] = "val"
    for idx in test_idx:
        split_by_index[idx] = "test"
    return split_by_index


def split_missing_labels(dataframe):
    all_labels = set(dataframe["label"].unique().tolist())
    for split_name in dataframe["split"].unique().tolist():
        split_labels = set(
            dataframe.loc[dataframe["split"] == split_name, "label"].unique().tolist()
        )
        if split_labels != all_labels:
            return True
    return False


def collect_wavs(folder):
    return sorted(path for path in folder.glob("*.wav") if path.is_file())


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    hit_dir = dataset_dir / args.hit_folder
    noise_dir = dataset_dir / args.noise_folder
    output = Path(args.output) if args.output else dataset_dir / "manifest.csv"

    if not hit_dir.exists():
        raise FileNotFoundError(f"Missing folder: {hit_dir}")
    if not noise_dir.exists():
        raise FileNotFoundError(f"Missing folder: {noise_dir}")

    hit_files = collect_wavs(hit_dir)
    noise_files = collect_wavs(noise_dir)
    if not hit_files:
        raise RuntimeError(f"No .wav files found in {hit_dir}")
    if not noise_files:
        raise RuntimeError(f"No .wav files found in {noise_dir}")

    rows = []
    for path in hit_files:
        group_id = source_group_from_name(path)
        rows.append(
            {
                "clip_path": path.relative_to(dataset_dir).as_posix(),
                "label": 1,
                "group_id": group_id,
            }
        )
    for path in noise_files:
        group_id = source_group_from_name(path)
        rows.append(
            {
                "clip_path": path.relative_to(dataset_dir).as_posix(),
                "label": 0,
                "group_id": group_id,
            }
        )

    df = pd.DataFrame(rows)
    group_to_split = assign_group_splits(
        groups=df["group_id"].tolist(),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    df["split"] = df["group_id"].map(group_to_split)
    if split_missing_labels(df):
        split_by_index = assign_stratified_file_splits(
            labels=df["label"].tolist(),
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        df["split"] = df.index.map(split_by_index)
        print(
            "Group split produced label-missing splits; "
            "fell back to stratified file-level split."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(f"Saved manifest: {output}")
    print("Split summary (columns: label 0=noise, 1=hit):")
    print(summary)


if __name__ == "__main__":
    main()
