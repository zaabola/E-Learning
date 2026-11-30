from __future__ import annotations

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[str(PROJECT_ROOT / ".env"), ".env"],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    educast_host: str = "127.0.0.1"
    educast_port: int = 8000
    educast_data_dir: str = str(PROJECT_ROOT / "data")

    # Qwen LLM & Qwen2.5-VL (Default: Local Ollama; also supports NVIDIA NIM / OpenRouter / DashScope)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:3b"

    vlm_base_url: str = "http://localhost:11434/v1"
    vlm_api_key: str = "ollama"
    vlm_model: str = "qwen2.5vl:3b"

    # Native Audio-Multimodal Model (Google Gemma 4 E2B — USM Conformer, direct waveform input)
    audio_llm_base_url: str = "http://localhost:11434/v1"
    audio_llm_api_key: str = "ollama"
    audio_llm_model: str = "gemma4:e2b"
    audio_chunk_max_sec: float = 28.0

    # Stage 1: Video Keyframes (GTX 1650 Ti 4GB tuned)
    keyframe_scene_threshold: float = 0.35
    keyframe_min_interval_sec: float = 4.0
    keyframe_max_per_video: int = 24

    # Stage 2 & 4: Embeddings & Multilingual NLI
    embedding_model: str = "BAAI/bge-m3"
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    model_device: str = "auto"
    sequential_unload: bool = True

    # Stage 2 Fusion Hyperparameters
    fusion_alpha_semantic: float = 0.60
    fusion_beta_proximity: float = 0.25
    fusion_gamma_lexical: float = 0.15
    fusion_align_threshold: float = 0.58
    fusion_dedup_threshold: float = 0.84
    fusion_novel_threshold: float = 0.78
    fusion_contradiction_threshold: float = 0.70

    # Stage 4 Critic Hyperparameters
    critic_accept_threshold: float = 0.75
    critic_max_retries: int = 2

    # Stage 5 TTS
    tts_provider: str = "edge_tts"

    @property
    def data_path(self) -> Path:
        p = Path(self.educast_data_dir)
        if not p.is_absolute():
            p = (PROJECT_ROOT / "backend" / p).resolve()
        return p

    @property
    def uploads_dir(self) -> Path:
        d = self.data_path / "uploads"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def artifacts_dir(self) -> Path:
        d = self.data_path / "artifacts"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def audio_dir(self) -> Path:
        d = self.data_path / "audio"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def chroma_dir(self) -> Path:
        d = self.data_path / "chroma"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def sqlite_path(self) -> Path:
        self.data_path.mkdir(parents=True, exist_ok=True)
        return self.data_path / "educast.db"

    def resolve_vlm_api_key(self) -> str:
        return self.vlm_api_key or self.llm_api_key

    def resolve_vlm_base_url(self) -> str:
        return self.vlm_base_url or self.llm_base_url

    def resolve_audio_llm_api_key(self) -> str:
        return self.audio_llm_api_key or self.llm_api_key

    def resolve_audio_llm_base_url(self) -> str:
        return self.audio_llm_base_url or self.llm_base_url

    def resolve_torch_device(self) -> str:
        if self.model_device != "auto":
            return self.model_device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


settings = Settings()
