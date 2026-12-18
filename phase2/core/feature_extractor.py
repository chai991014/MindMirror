from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import opensmile
import soundfile as sf
import torch
from transformers import AutoModel, AutoTokenizer

ACOUSTIC_DIM = 88
LINGUISTIC_DIM = 768
DEFAULT_E5_MODEL = "intfloat/multilingual-e5-base"


@dataclass
class ExtractedFeatures:

    u_a: np.ndarray  # (88,) float32 eGeMAPSv02 functionals
    u_l: np.ndarray  # (768,) float32 L2-normalized mean-pooled E5 embedding
    t_feat_ms: float
    audio_duration_sec: float


def _sanitize_vector(vec: np.ndarray, expected_dim: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[0] == expected_dim:
        return arr
    out = np.zeros(expected_dim, dtype=np.float32)
    n = min(arr.shape[0], expected_dim)
    out[:n] = arr[:n]
    return out


def _load_mono_audio(audio_source: Union[str, Path, bytes, np.ndarray, None]) -> Tuple[np.ndarray, int]:
    if audio_source is None:
        return np.zeros(0, dtype=np.float32), 16000

    if isinstance(audio_source, np.ndarray):
        samples = np.asarray(audio_source, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=-1)
        return np.nan_to_num(samples.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), 16000

    if isinstance(audio_source, (bytes, bytearray)):
        if len(audio_source) == 0:
            return np.zeros(0, dtype=np.float32), 16000
        # Treat raw bytes as 16 kHz mono PCM16 unless a WAV header is present.
        if audio_source[:4] == b"RIFF":
            import io

            data, sr = sf.read(io.BytesIO(audio_source), dtype="float32", always_2d=False)
        else:
            data = np.frombuffer(audio_source, dtype=np.int16).astype(np.float32) / 32768.0
            sr = 16000
        if isinstance(data, np.ndarray) and data.ndim > 1:
            data = data.mean(axis=-1)
        return np.nan_to_num(np.asarray(data, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), int(sr)

    path = Path(audio_source)
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros(0, dtype=np.float32), 16000

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if isinstance(data, np.ndarray) and data.ndim > 1:
        data = data.mean(axis=-1)
    return np.nan_to_num(np.asarray(data, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), int(sr)


class MultimodalFeatureExtractor:
    def __init__(
        self,
        model_name: str = DEFAULT_E5_MODEL,
        device: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self._smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._text_model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._text_model.eval()
        for param in self._text_model.parameters():
            param.requires_grad_(False)

        self._lock = threading.Lock()

    def extract_acoustic(self, audio_source: Union[str, Path, bytes, np.ndarray, None]) -> Tuple[np.ndarray, float]:
        samples, sr = _load_mono_audio(audio_source)
        duration_sec = float(samples.shape[0] / sr) if (samples.size > 0 and sr > 0) else 0.0
        if samples.size == 0:
            return np.zeros(ACOUSTIC_DIM, dtype=np.float32), 0.0

        with self._lock:
            feats = self._smile.process_signal(samples, sr)
        values = feats.to_numpy().astype(np.float32)
        u_a = _sanitize_vector(values[0] if values.ndim > 1 else values, ACOUSTIC_DIM)
        return u_a, duration_sec

    def extract_linguistic(self, transcript: Optional[str]) -> np.ndarray:
        text = (transcript or "").strip()
        if not text:
            return np.zeros(LINGUISTIC_DIM, dtype=np.float32)

        prefixed = f"passage: {text}"
        encoded = self._tokenizer(
            prefixed,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = self._text_model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

        vec = normalized.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return _sanitize_vector(vec, LINGUISTIC_DIM)

    def extract_bundle(
        self,
        audio_source: Union[str, Path, bytes, np.ndarray, None],
        transcript: Optional[str],
    ) -> ExtractedFeatures:
        t0 = time.perf_counter()
        u_a, duration_sec = self.extract_acoustic(audio_source)
        u_l = self.extract_linguistic(transcript)
        t_feat_ms = (time.perf_counter() - t0) * 1000.0
        return ExtractedFeatures(
            u_a=u_a,
            u_l=u_l,
            t_feat_ms=float(t_feat_ms),
            audio_duration_sec=float(duration_sec),
        )

    def extract(
        self,
        audio_source: Union[str, Path, bytes, np.ndarray, None],
        transcript: Optional[str],
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        bundle = self.extract_bundle(audio_source, transcript)
        return bundle.u_a, bundle.u_l, bundle.t_feat_ms, bundle.audio_duration_sec


_DEFAULT_EXTRACTOR: Optional[MultimodalFeatureExtractor] = None
_SINGLETON_LOCK = threading.Lock()


def get_feature_extractor(
    model_name: str = DEFAULT_E5_MODEL,
    device: Optional[str] = None,
) -> MultimodalFeatureExtractor:
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        with _SINGLETON_LOCK:
            if _DEFAULT_EXTRACTOR is None:
                _DEFAULT_EXTRACTOR = MultimodalFeatureExtractor(model_name=model_name, device=device)
    return _DEFAULT_EXTRACTOR
