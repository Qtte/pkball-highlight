import os
import torch
import pandas as pd
import torchaudio


def _safe_torchaudio_load(audio_file_path):
    try:
        return torchaudio.load(audio_file_path)
    except RuntimeError as exc:
        if "Couldn't find appropriate backend" in str(exc):
            raise RuntimeError(
                "No torchaudio backend is available. Install soundfile "
                "(pip install soundfile) and retry."
            ) from exc
        raise


class ESC50Data(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        data_dir = data_dir if data_dir.endswith('/') else data_dir + '/'
        self.annotations = pd.read_csv(data_dir + "meta/esc50.csv")
        self.audio_dir = data_dir + "audio/"
    
    def __len__(self):
        return len(self.annotations)
    
    def get_labels(self):
        return torch.Tensor(self.annotations['target'].unique().tolist())
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx): idx = idx.tolist()
        
        audio_file_path = self.audio_dir + self.annotations.iloc[idx, 0]
        label = int(self.annotations.iloc[idx, 2])
        
        wav, sr = _safe_torchaudio_load(audio_file_path)
        
        return {
            "id": str(idx),
            "data": wav,
            "sr": sr,
            "label": label
        }


class FSD50KData(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        data_dir = data_dir if data_dir.endswith('/') else data_dir + '/'
        self.annotations = pd.read_csv(data_dir + "FSD50K.metadata/collection/collection_dev.csv")
        self.audio_dir = data_dir

        self.annotations['labels'] = self.annotations['labels'].str.split(',').str[0]

        unique_labels = self.annotations['labels'].unique()
        label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
        self.annotations['label_id'] = self.annotations['labels'].map(lambda x: label_to_id[x])

    def __len__(self):
        return len(self.annotations)
    
    def get_labels(self):
        return torch.Tensor(self.annotations['label_id'].unique().tolist())
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx): idx = idx.tolist()
        
        audio_path = self.audio_dir + str(self.annotations.iloc[idx, 0]) + ".wav"
        label = int(self.annotations.iloc[idx, 3])

        wav, sr = _safe_torchaudio_load(audio_path)
    
        return {
            'id': str(idx),
            'data': wav,
            'sr': sr,
            'label': label
        }


class HitBinaryData(torch.utils.data.Dataset):
    def __init__(self, manifest_csv, root_dir=None):
        self.annotations = pd.read_csv(manifest_csv)
        expected_columns = {"clip_path", "label"}
        missing_columns = expected_columns - set(self.annotations.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns in manifest: {missing_columns}")

        if root_dir is None:
            root_dir = os.path.dirname(os.path.abspath(manifest_csv))
        self.root_dir = root_dir

    def __len__(self):
        return len(self.annotations)

    def get_labels(self):
        labels = sorted(self.annotations["label"].unique().tolist())
        return torch.tensor(labels, dtype=torch.int64)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        clip_path = str(self.annotations.iloc[idx]["clip_path"])
        if os.path.isabs(clip_path):
            audio_file_path = clip_path
        else:
            audio_file_path = os.path.join(self.root_dir, clip_path)
        label = int(self.annotations.iloc[idx]["label"])

        wav, sr = _safe_torchaudio_load(audio_file_path)

        return {
            "id": str(idx),
            "data": wav,
            "sr": sr,
            "label": label,
        }
        
