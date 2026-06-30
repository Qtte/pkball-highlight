import argparse

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import src.params as params
from src.data import HitBinaryData
from src.engine import YAMNetEngine, trivial_collate_fn
from src.logger import YamnetLogger
from src.model import YAMNet


def parse_args():
    parser = argparse.ArgumentParser(description="Train a binary hit/non_hit detector.")
    parser.add_argument("manifest_path", help="Path to dataset manifest.csv")
    parser.add_argument("log_path", help="Path to training log file")
    parser.add_argument("checkpoint_path", help="Path to save model weights (.pt)")
    parser.add_argument("--num-epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--tt-chunk-size", type=int, default=params.CHUNK_SIZE)
    parser.add_argument(
        "--v3-backbone",
        action="store_true",
        help="Use MobileNetV3 backbone variant.",
    )
    parser.add_argument(
        "--pretrained-ckpt",
        default=None,
        help=(
            "Optional checkpoint path for transfer learning. "
            "Only compatible parameter shapes are loaded."
        ),
    )
    return parser.parse_args()


def random_split_indices(dataframe, val_size, seed):
    all_indices = list(range(len(dataframe)))
    stratify = dataframe["label"] if dataframe["label"].nunique() > 1 else None
    try:
        train_indices, val_indices = train_test_split(
            all_indices,
            test_size=val_size,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError:
        train_indices, val_indices = train_test_split(
            all_indices,
            test_size=val_size,
            random_state=seed,
        )
    return train_indices, val_indices


def split_indices(dataframe, train_split, val_split, val_size, seed):
    if "split" not in dataframe.columns:
        return random_split_indices(dataframe, val_size=val_size, seed=seed), "random"

    train_indices = dataframe.index[dataframe["split"] == train_split].tolist()
    val_indices = dataframe.index[dataframe["split"] == val_split].tolist()
    if len(train_indices) == 0 or len(val_indices) == 0:
        return random_split_indices(dataframe, val_size=val_size, seed=seed), "random"
    return (train_indices, val_indices), "manifest"


def ensure_binary_labels(dataframe):
    labels = sorted(dataframe["label"].unique().tolist())
    if labels != [0, 1]:
        raise ValueError(
            f"Expected binary labels [0, 1] in manifest.csv, but got {labels}"
        )


def ensure_split_non_empty(indices, split_name):
    if len(indices) == 0:
        raise ValueError(f"'{split_name}' split is empty.")


def split_label_set(dataframe, indices):
    return set(dataframe.iloc[indices]["label"].tolist())


def maybe_unwrap_state_dict(payload):
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        if isinstance(state_dict, dict):
            return state_dict
    return payload


def load_compatible_pretrained_weights(model, checkpoint_path, logger):
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    state_dict = maybe_unwrap_state_dict(payload)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Checkpoint at {checkpoint_path} does not contain a valid state_dict."
        )

    target_state = model.state_dict()
    compatible = {}
    skipped_shape = []
    skipped_missing = []
    for name, weight in state_dict.items():
        if name not in target_state:
            skipped_missing.append(name)
            continue
        if target_state[name].shape != weight.shape:
            skipped_shape.append(name)
            continue
        compatible[name] = weight

    missing_keys, unexpected_keys = model.load_state_dict(compatible, strict=False)
    logger.info(
        "Loaded transfer checkpoint "
        f"'{checkpoint_path}' | loaded={len(compatible)} "
        f"| skipped_missing={len(skipped_missing)} "
        f"| skipped_shape={len(skipped_shape)} "
        f"| missing_after_load={len(missing_keys)} "
        f"| unexpected_after_load={len(unexpected_keys)}"
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    log = YamnetLogger(args.log_path)
    dataset = HitBinaryData(args.manifest_path)
    manifest_df = dataset.annotations.reset_index(drop=True)

    ensure_binary_labels(manifest_df)
    (train_indices, val_indices), split_mode = split_indices(
        manifest_df,
        train_split=args.train_split,
        val_split=args.val_split,
        val_size=args.val_size,
        seed=args.seed,
    )
    ensure_split_non_empty(train_indices, "train")
    ensure_split_non_empty(val_indices, "val")

    train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)

    # YAMNetEngine currently expects per-sample handling inside a list.
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=trivial_collate_fn,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=val_sampler,
        num_workers=args.num_workers,
        collate_fn=trivial_collate_fn,
    )

    train_counts = manifest_df.iloc[train_indices]["label"].value_counts().to_dict()
    val_counts = manifest_df.iloc[val_indices]["label"].value_counts().to_dict()
    train_label_set = split_label_set(manifest_df, train_indices)
    val_label_set = split_label_set(manifest_df, val_indices)
    log.info(
        f"Using {split_mode} split | train={len(train_indices)} {train_counts} | "
        f"val={len(val_indices)} {val_counts}"
    )
    if train_label_set != {0, 1}:
        log.info(
            "Warning: train split does not include both labels 0 and 1. "
            "Training quality may be poor."
        )
    if val_label_set != {0, 1}:
        log.info(
            "Warning: val split does not include both labels 0 and 1. "
            "Validation metrics may be unstable."
        )

    backbone_model = YAMNet(v3=args.v3_backbone, num_classes=2)
    if args.pretrained_ckpt:
        load_compatible_pretrained_weights(backbone_model, args.pretrained_ckpt, log)

    model = YAMNetEngine(
        model=backbone_model,
        tt_chunk_size=args.tt_chunk_size,
        logger=log,
    )
    model.train_yamnet(
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=args.checkpoint_path,
        num_labels=2,
        num_epochs=args.num_epochs,
    )


if __name__ == "__main__":
    main()
