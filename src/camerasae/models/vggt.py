from contextlib import nullcontext
from pathlib import Path
from threading import RLock

import torch
from safetensors.torch import save
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


class VGGTModel(nn.Module):
    """Run VGGT camera inference and capture one token per frame at selected modules."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        *,
        model_id: str | Path = "facebook/VGGT-1B",
        local_files_only: bool = False,
    ) -> None:
        """Load the VGGT aggregator and camera head for inference.

        Args:
            device: Torch device, defaulting to CUDA when available.
            model_id: Hugging Face model ID or local model directory.
            local_files_only: Restrict loading to files already on disk.
        """
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = VGGT.from_pretrained(
            str(model_id),
            enable_point=False,
            enable_depth=False,
            enable_track=False,
            local_files_only=local_files_only,
        ).to(device)
        # Hooks collect camera tokens directly. Only the head needs a full layer.
        self.model.aggregator.cached_layer_indices = {self.model.aggregator.depth - 1}
        self.eval()

        self._lock = RLock()
        self._hooks: dict[str, RemovableHandle] = {}
        self._capture: tuple[tuple[int, int], dict[str, Tensor]] | None = None
        self._camera_tokens: dict[str, Tensor] = {}

    def register_hook(self, module_name: str = "camera_head") -> None:
        """Capture the head input or the output of a frame or global attention block.

        Args:
            module_name: Camera head or a named VGGT frame/global block.
        """
        is_head = module_name == "camera_head"
        if not is_head and module_name.rpartition(".")[0] not in {
            "aggregator.frame_blocks",
            "aggregator.global_blocks",
        }:
            raise ValueError(f"Unsupported camera-token hook point: {module_name}")

        def capture(_module, inputs, output=None):
            if self._capture is None:
                return
            (batch, frames), tokens = self._capture
            if is_head:
                camera_tokens = inputs[0][-1][:, :, 0]
            else:
                # Both block layouts flatten the frames and tokens in the same order.
                camera_tokens = output.reshape(batch, frames, -1, output.shape[-1])[:, :, 0]
            tokens[module_name] = camera_tokens.detach().to(
                device="cpu", copy=True, memory_format=torch.contiguous_format
            )

        with self._lock:
            if module_name in self._hooks:
                return
            module = self.model.get_submodule(module_name)
            if is_head:
                self._hooks[module_name] = module.register_forward_pre_hook(capture)
            else:
                self._hooks[module_name] = module.register_forward_hook(capture)

    def remove_hooks(self, *module_names: str) -> None:
        """Remove camera hooks.

        Args:
            module_names: Modules to detach, defaulting to all registered hooks.
        """
        with self._lock:
            for name in module_names or tuple(self._hooks):
                handle = self._hooks.pop(name, None)
                if handle is not None:
                    handle.remove()

    def camera_tokens(self) -> dict[str, Tensor]:
        """Return the latest CPU captures [B, S, D] keyed by module name."""
        with self._lock:
            if not self._camera_tokens:
                raise RuntimeError("Run a forward pass with at least one camera-token hook registered.")
            return self._camera_tokens.copy()

    def save_camera_tokens(self, path: str | Path | None = None) -> bytes:
        """Serialize the latest forward capture.

        Args:
            path: Optional output file.
        Returns:
            SafeTensors bytes containing the captured camera tokens.
        """
        payload = save(self.camera_tokens())
        if path is not None:
            Path(path).write_bytes(payload)
        return payload

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        """Predict cameras for complete scenes.

        Args:
            images: RGB in [0, 1], shaped [S, 3, H, W] or [B, S, 3, H, W].
        Returns:
            Pose encodings, extrinsics and intrinsics from the final head.
        """
        with self._lock:
            self._camera_tokens = {}
            if images.ndim == 4:
                images = images.unsqueeze(0)
            if images.ndim != 5 or images.shape[2] != 3 or any(size == 0 for size in images.shape):
                raise ValueError("images must have shape [S, 3, H, W] or [B, S, 3, H, W] with nonempty dimensions.")
            if not images.is_floating_point():
                raise ValueError("images must be floating point RGB values in [0, 1].")

            height, width = images.shape[-2:]
            patch_size = self.model.aggregator.patch_size
            if height % patch_size or width % patch_size:
                raise ValueError(f"Image height and width must be multiples of VGGT's patch size ({patch_size}).")

            weights = self.model.aggregator.camera_token
            images = images.to(device=weights.device, dtype=weights.dtype)
            autocast = nullcontext()
            if weights.is_cuda:
                major, _ = torch.cuda.get_device_capability(weights.device)
                autocast = torch.autocast("cuda", dtype=torch.bfloat16 if major >= 8 else torch.float16)

            captured_tokens: dict[str, Tensor] = {}
            self._capture = (images.shape[:2], captured_tokens)
            try:
                with autocast:
                    aggregated_tokens, _ = self.model.aggregator(images)
                final_camera_tokens = aggregated_tokens[-1][:, :, 0].contiguous()
                del aggregated_tokens
                predictions = self.predict_camera(final_camera_tokens, (height, width))
            finally:
                self._capture = None

            self._camera_tokens = captured_tokens
            return predictions

    @torch.no_grad()
    def predict_camera(
        self, camera_tokens: Tensor, image_size_hw: tuple[int, int]
    ) -> dict[str, Tensor]:
        """Run the head on final camera tokens, including saved tokens.

        Args:
            camera_tokens: Concatenated frame and global tokens [B, S, D].
            image_size_hw: Input height and width in pixels.
        Returns:
            Pose encodings [B, S, 9], OpenCV extrinsics [B, S, 3, 4]
            and pixel intrinsics [B, S, 3, 3].
        """
        with self._lock:
            head = self.model.camera_head
            weights = head.token_norm.weight
            if camera_tokens.ndim != 3 or camera_tokens.shape[-1] != weights.numel():
                raise ValueError(f"Camera head input must have shape [B, S, {weights.numel()}].")

            # The head reads only token zero from the final aggregation layer.
            tokens = camera_tokens.to(device=weights.device, dtype=weights.dtype).unsqueeze(2)
            with torch.autocast(weights.device.type, enabled=False):
                pose_enc = head([tokens])[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, image_size_hw)
            return {"pose_enc": pose_enc, "extrinsic": extrinsic, "intrinsic": intrinsic}
