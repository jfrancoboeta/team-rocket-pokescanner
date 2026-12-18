"""
PokéScanner — CLIP Encoder (Stage 3 of Recognition Pipeline)

Encodes a captured card image into a 512-dim embedding using CLIP ViT-B/32.
Supports both PyTorch (3-5ms) and TensorRT (<1ms) backends.
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import Optional

import torch
import open_clip
from PIL import Image

from pokescanner.recognition.preprocess import downscale_for_clip

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class CLIPEncoder:
    """CLIP image encoder with PyTorch and optional TensorRT backends."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        use_tensorrt: bool = False,
        tensorrt_engine_path: Optional[Path] = None,
        fast_resize: bool = False,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_tensorrt = use_tensorrt and self.device == "cuda"
        # Live scanner only: area-downscale large frames before open_clip's slow PIL resize.
        # Index builders keep the original preprocessing so the stored embeddings don't change.
        self.fast_resize = fast_resize

        if self.use_tensorrt and tensorrt_engine_path and tensorrt_engine_path.exists():
            self._load_tensorrt(tensorrt_engine_path)
        else:
            self._load_pytorch(model_name, pretrained)

        # Warm up the model (first inference is always slow)
        self._warmup()

    def _load_pytorch(self, model_name: str, pretrained: str):
        """Load CLIP model via PyTorch."""
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device).eval()

        if self.device == "cuda":
            self.model = self.model.half()

        self.backend = "pytorch"
        self.embedding_dim = self.model.visual.output_dim
        size = self.model.visual.image_size
        self.input_size = size[0] if isinstance(size, (tuple, list)) else int(size)

    def _load_tensorrt(self, engine_path: Path):
        """Load TensorRT-compiled CLIP visual encoder."""
        try:
            import tensorrt as trt
            from torch2trt import TRTModule

            self.trt_model = TRTModule()
            self.trt_model.load_state_dict(torch.load(str(engine_path)))
            self.backend = "tensorrt"
            self.embedding_dim = 512  # ViT-B/32 output dim
            self.input_size = 224

            # Still need preprocess from open_clip
            _, _, self.preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
        except ImportError:
            print("  ⚠ TensorRT not available, falling back to PyTorch")
            self._load_pytorch("ViT-B-32", "openai")

    def _warmup(self):
        """Run a dummy inference to warm up GPU kernels."""
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        if self.device == "cuda" and self.backend == "pytorch":
            dummy = dummy.half()

        with torch.no_grad():
            if self.backend == "tensorrt":
                _ = self.trt_model(dummy)
            else:
                _ = self.model.encode_image(dummy)

        if self.device == "cuda":
            torch.cuda.synchronize()

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess a captured frame (numpy BGR array) for CLIP.
        Returns a batched tensor ready for encoding.
        """
        if self.fast_resize:
            image = downscale_for_clip(image, self.input_size)

        # Convert BGR (OpenCV) to RGB PIL
        if image.ndim == 3 and image.shape[2] == 3:
            rgb = image[:, :, ::-1]  # BGR → RGB
        else:
            rgb = image

        pil_image = Image.fromarray(rgb)
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        if self.device == "cuda" and self.backend == "pytorch":
            tensor = tensor.half()

        return tensor

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode a single card image into a normalized embedding vector.

        Args:
            image: numpy array (H, W, 3) in BGR or RGB format

        Returns:
            1D numpy array of shape (embedding_dim,), L2-normalized
        """
        tensor = self.preprocess_image(image)

        with torch.no_grad():
            if self.backend == "tensorrt":
                embedding = self.trt_model(tensor)
            else:
                embedding = self.model.encode_image(tensor)

            # L2 normalize
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        if self.device == "cuda":
            torch.cuda.synchronize()

        return embedding.cpu().float().numpy().flatten()

    def encode_batch(self, images: list[np.ndarray]) -> np.ndarray:
        """Encode multiple images at once for higher throughput."""
        tensors = []
        for img in images:
            tensors.append(self.preprocess_image(img).squeeze(0))

        batch = torch.stack(tensors).to(self.device)
        if self.device == "cuda" and self.backend == "pytorch":
            batch = batch.half()

        with torch.no_grad():
            embeddings = self.model.encode_image(batch)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        if self.device == "cuda":
            torch.cuda.synchronize()

        return embeddings.cpu().float().numpy()

    def benchmark(self, n_iterations: int = 100) -> dict:
        """Measure encoding latency."""
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        if self.device == "cuda" and self.backend == "pytorch":
            dummy = dummy.half()

        # Warm up
        for _ in range(10):
            with torch.no_grad():
                self.model.encode_image(dummy)
        torch.cuda.synchronize()

        times = []
        for _ in range(n_iterations):
            start = time.perf_counter()
            with torch.no_grad():
                self.model.encode_image(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

        return {
            "backend": self.backend,
            "device": str(self.device),
            "mean_ms": np.mean(times),
            "median_ms": np.median(times),
            "p99_ms": np.percentile(times, 99),
            "min_ms": np.min(times),
        }
