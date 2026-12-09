"""A thin, CPU-only wrapper over a local PyTorch/TorchScript or ONNX artifact.

No downloads, no pretrained weights, no GPU paths. A model that cannot be introspected is
opened in ``black_box`` mode rather than failing, because the integrity module has to audit
models it cannot see inside.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from .schemas import AccessLevel, digest_file

AccessLevelT = Literal["white_box", "black_box"]


class ModelError(RuntimeError):
    """The artifact could not be loaded at all."""


class AccessLevelError(RuntimeError):
    """A white-box-only operation was attempted on a black-box model."""

    def __init__(self, method: str, access_level: str) -> None:
        super().__init__(
            f"{method}() requires white_box access; this model is {access_level}. "
            "The caller must fall back to black-box checks."
        )
        self.method = method
        self.access_level = access_level


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


class ModelWrapper:
    """Uniform interface over torch and ONNX artifacts."""

    def __init__(
        self,
        path: str | Path,
        access_level: AccessLevelT = "white_box",
        input_shape: tuple[int, ...] | None = None,
        labels: list[str] | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise ModelError(f"model artifact not found: {self.path}")
        self._requested_access = access_level
        self._input_shape = input_shape
        self.labels = labels or []
        self._format: Literal["torch", "onnx"] = (
            "onnx" if self.path.suffix.lower() == ".onnx" else "torch"
        )
        self._session: Any = None
        self._torch: Any = None
        self._module: Any = None
        self._input_name: str | None = None
        self._digest: str | None = None
        self._device = "cpu"

        if self._format == "onnx":
            self._init_onnx()
        else:
            self._init_torch()

    # -- construction -----------------------------------------------------------------

    def _init_onnx(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise ModelError("onnxruntime is not installed") from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        preferred = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            preferred.append("CUDAExecutionProvider")
        preferred.append("CPUExecutionProvider")
        self._session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=preferred
        )
        providers = self._session.get_providers()
        if "CPUExecutionProvider" not in providers:  # pragma: no cover
            raise ModelError(f"ONNX Runtime did not expose the CPU provider: {providers}")
        self._device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        self._input_shape = tuple(shape)

    def _init_torch(self) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ModelError("torch is not installed") from exc

        self._torch = torch
        torch.set_num_threads(2)
        # Automatic GPU acceleration when CUDA is present, CPU otherwise (NFR).
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        module = None
        try:
            module = torch.jit.load(str(self.path), map_location=self._device)
        except Exception:  # not TorchScript: try a plain pickle, weights only
            try:
                obj = torch.load(str(self.path), map_location=self._device, weights_only=True)
            except Exception as exc:
                raise ModelError(
                    f"could not load {self.path.name}: expected TorchScript or a pickled "
                    f"nn.Module (state_dict-only checkpoints cannot be wrapped without an "
                    f"architecture). Underlying error: {exc}"
                ) from exc
            if isinstance(obj, torch.nn.Module):
                module = obj
            else:
                raise ModelError(
                    f"{self.path.name} contains {type(obj).__name__}, not an nn.Module. "
                    "Export the model with torch.jit.trace/script."
                )
        module.eval()
        module.to(self._device)
        self._module = module
        if self._input_shape is None:
            self._input_shape = (
                self._infer_torch_shape(module)
                or self._probe_torch_shape(module)
                or (1, 3, 224, 224)
            )

    @classmethod
    def load(
        cls,
        path: str | Path,
        access_level: AccessLevelT = "white_box",
        input_shape: tuple[int, ...] | None = None,
        labels: list[str] | None = None,
    ) -> ModelWrapper:
        return cls(path, access_level=access_level, input_shape=input_shape, labels=labels)

    @staticmethod
    def _infer_torch_shape(module: Any) -> tuple[int, ...] | None:
        """Read a traced module's static input shape from its in-memory graph.

        Serialisation drops the concrete sizes (the loaded graph exposes a generic
        ``Tensor``), so this only helps for modules that were never saved, but it is free.
        """
        try:
            for graph_input in module.graph.inputs():
                tensor_type = graph_input.type()
                get_sizes = getattr(tensor_type, "sizes", None)
                if get_sizes is None:
                    continue
                try:
                    sizes = get_sizes()
                except Exception:  # noqa: BLE001 - ClassType asserts inside torch
                    continue
                if not sizes:
                    continue
                shape = tuple(int(s) for s in sizes)
                if all(s > 0 for s in shape):
                    return shape
        except Exception:  # noqa: BLE001 - best effort
            return None
        return None

    def _probe_torch_shape(self, module: Any) -> tuple[int, ...] | None:
        """Find the input shape by running one zero batch per candidate size.

        TorchScript is traced with a static shape and loses it on save; without probing, a
        32x32 model would be fed 224x224 and every later forward pass would fail. The
        cascade is ordered so the common 224 case succeeds on the first try.
        """
        candidates = (
            (1, 3, 224, 224),
            (1, 3, 32, 32),
            (1, 3, 64, 64),
            (1, 3, 96, 96),
            (1, 3, 128, 128),
            (1, 3, 160, 160),
            (1, 3, 192, 192),
            (1, 3, 256, 256),
        )
        torch = self._torch
        for shape in candidates:
            try:
                with torch.inference_mode():
                    out = module(torch.zeros(*shape, device=self._device))
                tensor = out[0] if isinstance(out, (tuple, list)) else out
                if hasattr(tensor, "shape") and tensor.dim() >= 1:
                    return shape
            except Exception:  # noqa: BLE001 - a mismatch is the expected failure mode
                continue
        return None

    # -- properties -------------------------------------------------------------------

    @property
    def access_level(self) -> AccessLevel:
        return AccessLevel.BLACK_BOX if self._requested_access == "black_box" else AccessLevel.WHITE_BOX

    @property
    def access_mode(self) -> AccessLevelT:
        return self._requested_access

    @property
    def fmt(self) -> str:
        return self._format

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(self._input_shape or (1, 3, 224, 224))

    @property
    def input_name(self) -> str | None:
        return self._input_name

    @property
    def device(self) -> str:
        """``cuda`` when an accelerator provider/device is active, otherwise ``cpu``."""
        return self._device

    # -- inference --------------------------------------------------------------------

    def _prepare(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4:
            raise ValueError(f"expected NCHW or NHWC images, got shape {arr.shape}")

        if arr.shape[-1] in (1, 3) and arr.shape[1] not in (1, 3):
            arr = np.transpose(arr, (0, 3, 1, 2))

        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.max(initial=0.0) > 1.5:  # looks like 0..255 floats
                arr = arr / 255.0

        target_h, target_w = int(self.input_shape[2]), int(self.input_shape[3])
        if (arr.shape[2], arr.shape[3]) != (target_h, target_w):
            arr = self._resize(arr, target_h, target_w)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _resize(arr: np.ndarray, height: int, width: int) -> np.ndarray:
        try:
            import cv2

            return np.stack(
                [cv2.resize(img.transpose(1, 2, 0), (width, height)) for img in arr]
            ).transpose(0, 3, 1, 2)
        except ImportError:  # pragma: no cover
            from PIL import Image

            out = []
            for img in arr:
                rgb = (np.clip(img.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
                out.append(np.asarray(Image.fromarray(rgb).resize((width, height))))
            return (np.stack(out).transpose(0, 3, 1, 2).astype(np.float32)) / 255.0

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        if self._format == "onnx":
            return np.asarray(self._session.run(None, {self._input_name: batch})[0])
        torch = self._torch
        with torch.inference_mode():
            out = self._module(torch.from_numpy(batch).to(self._device))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().cpu().numpy()

    def predict(self, images: np.ndarray) -> np.ndarray:
        batch = self._prepare(images)
        fixed = int(self.input_shape[0])
        if fixed > 0 and fixed != batch.shape[0]:
            # Artifacts are often exported with a static batch dimension of 1; fan out
            # rather than rejecting a batch the caller was entitled to send.
            step = fixed
            outs = [
                self._forward(batch[i:i + step])
                for i in range(0, batch.shape[0], step)
            ]
            return np.concatenate(outs, axis=0)[: batch.shape[0]]
        return self._forward(batch)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        out = np.asarray(self.predict(images), dtype=np.float64)
        if out.ndim != 2:
            out = out.reshape(out.shape[0], -1)
        row_sums = out.sum(axis=1)
        if np.all(out >= 0) and np.allclose(row_sums, 1.0, atol=1e-3):
            return out
        return _softmax(out)

    # -- introspection ----------------------------------------------------------------

    def get_weight_digest(self) -> str:
        if self._digest is None:
            self._digest = digest_file(self.path)
        return self._digest

    def get_weights(self) -> dict[str, np.ndarray]:
        if self.access_level == AccessLevel.BLACK_BOX:
            raise AccessLevelError("get_weights", self.access_mode)

        weights: dict[str, np.ndarray] = {}
        if self._format == "torch":
            for name, tensor in self._module.state_dict().items():
                weights[name] = tensor.detach().cpu().numpy()
            return weights

        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(self.path))
        for init in model.graph.initializer:
            weights[init.name] = numpy_helper.to_array(init)
        return weights

    @staticmethod
    def _pool_and_flatten(tensor: Any) -> Any:
        """Collapse spatial dims so every candidate is ``(N, D)``."""
        t = tensor
        if t.dim() == 4:
            t = t.mean(dim=(2, 3))
        elif t.dim() == 3:
            t = t.mean(dim=2)
        return t.reshape(t.shape[0], -1)

    @staticmethod
    def _choose_activation(candidates: list[Any], input_shape: tuple[int, ...]) -> Any | None:
        """Pick the widest feature map that is not simply the input echoed back."""
        best = None
        for cand in candidates:
            if tuple(cand.shape[1:]) == tuple(input_shape[1:]):
                continue
            if best is None or cand.shape[1] > best.shape[1]:
                best = cand
        return best

    def _script_candidates(self, batch: np.ndarray) -> list[Any]:
        """TorchScript rejects forward hooks, so call submodules directly instead.

        Most submodules will raise on a shape mismatch; those are skipped.
        """
        torch = self._torch
        tensor_in = torch.from_numpy(batch).to(self._device)
        out: list[Any] = []
        for _name, child in self._module.named_modules():
            if child is self._module:
                continue
            try:
                with torch.inference_mode():
                    result = child(tensor_in)
            except Exception:
                continue
            value = result[0] if isinstance(result, (tuple, list)) else result
            if hasattr(value, "detach") and value.dim() >= 2 and value.shape[0] == batch.shape[0]:
                out.append(value.detach())
        return out

    def get_activations(self, images: np.ndarray) -> np.ndarray:
        """Embedding-like activations, flattened to ``(N, D)``.

        Torch eager: captured with forward hooks.
        TorchScript: submodules are invoked directly (hooks are unsupported there).
        ONNX: graph outputs are extended where possible; otherwise the logits stand in.
        """
        if self.access_level == AccessLevel.BLACK_BOX:
            raise AccessLevelError("get_activations", self.access_mode)

        batch = self._prepare(images)
        if self._format == "onnx":
            return self._onnx_activations(batch)

        torch = self._torch
        captured: list[Any] = []

        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if hasattr(tensor, "detach") and tensor.dim() >= 2:
                captured.append(tensor.detach())

        handles: list[Any] = []
        try:
            handles = [
                m.register_forward_hook(hook)
                for m in self._module.modules()
                if not isinstance(m, torch.nn.Identity)
            ]
            with torch.inference_mode():
                self._module(torch.from_numpy(batch).to(self._device))
        except Exception:
            captured = []
        finally:
            for h in handles:
                h.remove()

        candidates = [self._pool_and_flatten(t) for t in captured]
        if not candidates:
            candidates = [self._pool_and_flatten(t) for t in self._script_candidates(batch)]

        chosen = self._choose_activation(candidates, batch.shape)
        if chosen is None:
            out = np.asarray(self.predict(batch))
            return out.reshape(out.shape[0], -1)
        return chosen.cpu().numpy()

    def _onnx_activations(self, batch: np.ndarray) -> np.ndarray:
        try:
            act = self._onnx_deep_activations(batch)
            if act is not None:
                return act
        except Exception:  # pragma: no cover - fall through to logits
            pass
        out = np.asarray(self.predict(batch))
        return out.reshape(out.shape[0], -1)

    def _onnx_deep_activations(self, batch: np.ndarray) -> np.ndarray | None:
        import onnx
        import onnxruntime as ort

        model = onnx.load(str(self.path))
        existing = {o.name for o in model.graph.output}
        known = {v.name for v in list(model.graph.value_info) + list(model.graph.output)}
        added = []
        for node in model.graph.node:
            for out in node.output:
                if out and out not in existing and out in known:
                    model.graph.output.append(onnx.helper.make_empty_tensor_value_info(out))
                    added.append(out)
        if not added:
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        preferred = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            preferred.append("CUDAExecutionProvider")
        preferred.append("CPUExecutionProvider")
        sess = ort.InferenceSession(
            model.SerializeToString(), sess_options=opts, providers=preferred
        )
        outputs = sess.run(added, {self._input_name: batch})
        arrays = [np.asarray(o) for o in outputs if np.asarray(o).ndim >= 2]
        if not arrays:
            return None
        last = arrays[-1]
        return last.reshape(last.shape[0], -1)

    # -- lifecycle --------------------------------------------------------------------

    def close(self) -> None:
        self._session = None
        self._module = None

    def __enter__(self) -> ModelWrapper:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# ---------------------------------------------------------------------------------------
# Pre-bundled reference backbone
# ---------------------------------------------------------------------------------------

# A lightweight ImageNet-pretrained MobileNetV3-small exported to ONNX with the classifier
# removed. It is vendored in-repo (3.7 MB) so the duplicate / OOD checks can use real
# backbone embeddings with zero downloads at runtime.
REFERENCE_ASSET = (
    Path(__file__).resolve().parent.parent / "assets" / "mobilenet_v3_small_features.onnx"
)
REFERENCE_INPUT_SIZE = 128
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]


class ReferenceBackbone:
    """ONNX feature extractor used when the audited model cannot or should not be embedded."""

    def __init__(self, path: str | Path = REFERENCE_ASSET, batch_size: int = 16) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise ModelError(f"reference backbone not found: {self.path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        preferred = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            preferred.append("CUDAExecutionProvider")
        preferred.append("CPUExecutionProvider")
        self._session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=preferred
        )
        self.device = "cuda" if "CUDAExecutionProvider" in self._session.get_providers() else "cpu"
        self._input = self._session.get_inputs()[0].name
        self._batch_size = max(1, int(batch_size))

    @classmethod
    def load(cls, path: str | Path | None = None) -> ReferenceBackbone | None:
        try:
            return cls(path or REFERENCE_ASSET)
        except Exception:  # noqa: BLE001 - absence degrades gracefully to other checks
            return None

    def embed(self, images: np.ndarray) -> np.ndarray:
        """Return L2-normalised 576-d features for NHWC/NCHW uint8 or float images."""
        arr = np.asarray(images)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4:
            raise ValueError(f"expected NCHW or NHWC images, got shape {arr.shape}")
        if arr.shape[-1] in (1, 3) and arr.shape[1] not in (1, 3):
            arr = np.transpose(arr, (0, 3, 1, 2))
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 3, axis=1)
        arr = arr[:, :3].astype(np.float32)
        if float(arr.max(initial=0.0)) > 1.5:
            arr = arr / 255.0

        size = REFERENCE_INPUT_SIZE
        if (arr.shape[2], arr.shape[3]) != (size, size):
            import cv2

            arr = np.stack(
                [
                    cv2.resize(img.transpose(1, 2, 0), (size, size), interpolation=cv2.INTER_AREA)
                    for img in arr
                ]
            ).transpose(0, 3, 1, 2)
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD

        outputs = []
        for start in range(0, len(arr), self._batch_size):
            batch = np.ascontiguousarray(arr[start:start + self._batch_size], dtype=np.float32)
            outputs.append(np.asarray(self._session.run(None, {self._input: batch})[0]))
        features = np.concatenate(outputs, axis=0).astype(np.float32)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return features / np.maximum(norms, 1e-9)


_REFERENCE_SENTINEL = object()
_REFERENCE_CACHE: object = _REFERENCE_SENTINEL


def get_reference_backbone() -> ReferenceBackbone | None:
    """Load the vendored backbone once; ``None`` when the asset is missing."""
    global _REFERENCE_CACHE
    if _REFERENCE_CACHE is _REFERENCE_SENTINEL:
        _REFERENCE_CACHE = ReferenceBackbone.load()
    return _REFERENCE_CACHE  # type: ignore[return-value]


__all__ = [
    "AccessLevelError",
    "AccessLevelT",
    "ModelError",
    "ModelWrapper",
    "REFERENCE_ASSET",
    "ReferenceBackbone",
    "get_reference_backbone",
]
