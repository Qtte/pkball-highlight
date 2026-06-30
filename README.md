# PyTorch YAMNet

This repository implements the YAMNet model for audio classification in PyTorch. YAMNet was originally released in TensorFlow by Google. This implementation is adapted from [Torch AudioSet](https://github.com/w-hc/torch_audioset), which only supports inference using pretrained weights. In contrast, this version adds full support for training from scratch. It also adds support for an enhanced version of YAMNet which replaces the MobileNetV1 backbone with MobileNetV3.

![architecture](https://github.com/user-attachments/assets/03ab628b-8bdc-4574-b92d-0a61683805a2)

## Usage

[example.py](example.py) contains example code training YAMNet on the ESC50 dataset. The project contains dataloaders and scripts for downloading the ESC50 and FSD50K datasets for audio classification. Training YAMNet on ESC50 is as simple as the following:

```bash
pip install -r requirements.txt
./download_esc50.sh
python3 example.py ./ESC-50-master ./log.txt ./ckpt.pt
```

## Binary Hit Detection (Pickleball)

You can build a custom binary dataset (`hit` vs `non_hit`) from your own match audio.

### 1) Prepare hit timestamps

Create a CSV with at least these columns:

```csv
audio_file,hit_time_sec
match01.wav,12.384
match01.wav,13.912
match02.wav,8.157
```

Optional: add a grouping column such as `match_id` to split train/val/test by match.

### 2) Build clips + manifest

```bash
python scripts/build_hit_dataset.py \
  --audio-dir ./raw_audio \
  --hits-csv ./hits.csv \
  --output-dir ./pickleball_hit_data \
  --group-column match_id \
  --clip-seconds 1.0 \
  --hit-pre-seconds 0.2 \
  --negative-ratio 2.0
```

Outputs:
- `pickleball_hit_data/clips/hit/*.wav`
- `pickleball_hit_data/clips/non_hit/*.wav`
- `pickleball_hit_data/manifest.csv` (includes `label` where `1=hit`, `0=non_hit`, and `split`)

### 3) Train binary classifier

```bash
python train_hit_detector.py \
  ./pickleball_hit_data/manifest.csv \
  ./hit_train.log \
  ./hit_ckpt.pt \
  --num-epochs 30
```

The training script uses `split=train/val` from `manifest.csv` when available; otherwise it falls back to a random split.

## Auto Clip Mining + Manual Labeling

If hand-cutting clips is too slow, use this pipeline:

1. Automatically cut 1-second candidate clips around energy spikes.
2. Quickly drag clips into `hit/` or `noise/`.
3. Build `manifest.csv`.
4. Train the binary detector.

### 1) Auto extract candidates from mp4/wav

Requires `ffmpeg` in PATH when input is not `.wav`.

```bash
python scripts/extract_peak_clips.py \
  --input ./videos \
  --output-dir ./dataset \
  --recursive \
  --pre-seconds 0.5 \
  --post-seconds 0.5 \
  --highpass-hz 1800 \
  --score-mode hybrid \
  --threshold-quantile 0.997
```

This creates:
- `dataset/candidates/*.wav` (auto-cut clips)
- `dataset/hit/` (empty, for true hit clips)
- `dataset/noise/` (empty, for non-hit clips)
- `dataset/candidates.csv` (peak metadata)

If extracted clips are dominated by crowd cheering, tighten transient settings:

```bash
python scripts/extract_peak_clips.py \
  --input ./videos \
  --output-dir ./dataset \
  --recursive \
  --highpass-hz 2200 \
  --score-mode onset \
  --threshold-quantile 0.999 \
  --min-gap-seconds 0.08 \
  --max-region-ms 80
```

### 2) Manual sorting

Listen to `dataset/candidates/*.wav` and move each clip to:
- `dataset/hit/` for real pickleball hit sounds
- `dataset/noise/` for commentary, footsteps, racket bumps, and other noise

### 3) Build manifest from sorted folders

```bash
python scripts/build_manifest_from_folders.py \
  --dataset-dir ./dataset
```

This generates `dataset/manifest.csv` with labels and train/val/test split.

### 4) Train

```bash
python train_hit_detector.py \
  ./dataset/manifest.csv \
  ./hit_train.log \
  ./hit_ckpt.pt \
  --num-epochs 30
```
