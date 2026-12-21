# Derived from LIBAD; see LICENSE.LIBAD and provenance.json.
# Local path/model loader adapter only; input and output conversion retained.
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoBackbone
from transformers import DINOv3ViTBackbone as HFDINOv3ViTBackbone

class DINOv3ViTBackbone(nn.Module):
    def __init__(
            self,
            variant="base",
            precision="bf16",
            normalize="processor",
            l2_normalize=False,
            freeze=True,
            local_files_only=False,
            drop_cls_token=True,
            drop_register_tokens=True,
            dino_version="v3",
            use_registers=False,
            weights_dir=None,
    ):
        super().__init__()

        if precision not in ["fp32", "fp16", "bf16"]:
            raise ValueError("precision must be 'fp32', 'fp16', or 'bf16'.")

        if normalize not in ["processor", "none"]:
            raise ValueError("normalize must be 'processor' or 'none'.")

        if not torch.cuda.is_available():
            raise RuntimeError("DINOv3ViTBackbone requires CUDA.")

        if dino_version != "v3" or variant != "small" or weights_dir is None:
            raise ValueError("This release supports only explicit local DINOv3 ViT-S/16")
        model_info = dict(model_name=str(weights_dir), patch_size=16, num_register_tokens=4, loader="automodel")

        self.variant = variant
        self.dino_version = dino_version
        self.use_registers = use_registers
        self.model_name = model_info["model_name"]
        self.model_loader = model_info["loader"]

        local_files_only = True

        self.precision = precision
        self.normalize = normalize
        self.l2_normalize = l2_normalize
        self.last_grid_size = None
        self.drop_cls_token = drop_cls_token
        self.drop_register_tokens = drop_register_tokens

        self.device = torch.device("cuda")
        self.patch_size = model_info["patch_size"]
        self.num_register_tokens = model_info["num_register_tokens"]

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )

        if self.model_loader == "autobackbone":
            ### 绕过之前报错的自动加载入口
            loader = (
                HFDINOv3ViTBackbone
                if self.dino_version == "v3"
                else AutoBackbone
            )
            ###
            self.backbone = loader.from_pretrained(
                self.model_name,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
        elif self.model_loader == "automodel":
            self.backbone = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
        else:
            raise ValueError(f"Unsupported model loader: {self.model_loader}")

        self.backbone.to(self.device)
        self.backbone.eval()

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        mean = getattr(self.processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(self.processor, "image_std", [0.229, 0.224, 0.225])

        self.image_mean = torch.tensor(mean).float().view(1, 3, 1, 1).to(self.device)
        self.image_std = torch.tensor(std).float().view(1, 3, 1, 1).to(self.device)

    def get_autocast_dtype(self):
        if self.precision == "fp16":
            return torch.float16
        if self.precision == "bf16":
            return torch.bfloat16
        return None

    def prepare_input(self, x):
        # Accept [H, W], [B, H, W], [B, 1, H, W], [B, 2, H, W], or [B, 3, H, W].
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() == 4:
            pass
        else:
            raise ValueError(f"Unsupported input shape: {tuple(x.shape)}")

        x = x.float()

        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 2:
            avg = x.mean(dim=1, keepdim=True)
            x = torch.cat([x, avg], dim=1)
        elif x.shape[1] == 3:
            pass
        else:
            raise ValueError(f"Unsupported channel number: {x.shape[1]}")

        h, w = x.shape[-2], x.shape[-1]
        new_h = h - (h % self.patch_size)
        new_w = w - (w % self.patch_size)

        if new_h <= 0 or new_w <= 0:
            raise ValueError(f"Input size is too small for patch size {self.patch_size}: {(h, w)}")

        if new_h != h or new_w != w:
            # Match ViT patch-size behavior explicitly.
            # For your normal 640x512 setting this branch will not be used.
            x = x[:, :, :new_h, :new_w]

        x = x.to(self.device, non_blocking=True)

        if self.normalize == "processor":
            mean = self.image_mean.to(dtype=x.dtype)
            std = self.image_std.to(dtype=x.dtype)
            x = (x - mean) / std

        if self.dino_version == "v1":
            x = F.interpolate(x, (224, 224), mode="bicubic", align_corners=False)

        return x

    def outputs_to_patch_tokens(self, outputs, input_h, input_w):
        # AutoModel-style output: [B, total_tokens, C].
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            tokens = outputs.last_hidden_state
            return self.select_patch_tokens(
                tokens=tokens,
                input_h=input_h,
                input_w=input_w,
            )

        # Hidden states from transformer output: [B, total_tokens, C].
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            tokens = outputs.hidden_states[-1]
            return self.select_patch_tokens(
                tokens=tokens,
                input_h=input_h,
                input_w=input_w,
            )

        # AutoBackbone-style output.
        if hasattr(outputs, "feature_maps") and outputs.feature_maps is not None:
            feat = outputs.feature_maps[-1]

            # Some backbones return token features: [B, N, C].
            if feat.dim() == 3:
                return self.select_patch_tokens(
                    tokens=feat,
                    input_h=input_h,
                    input_w=input_w,
                )

            # AutoBackbone often returns spatial feature maps: [B, C, H, W].
            # In this case class/register tokens have already been removed.
            if feat.dim() == 4:
                b, c, h, w = feat.shape
                self.last_grid_size = (h, w)

                patch_tokens = feat.flatten(2).transpose(1, 2).contiguous().float()

                if self.l2_normalize:
                    patch_tokens = F.normalize(patch_tokens, p=2, dim=2)

                return patch_tokens

        output_keys = []
        if hasattr(outputs, "keys"):
            output_keys = list(outputs.keys())

        raise RuntimeError(
            f"Unsupported backbone output. Available keys: {output_keys}. "
            "Expected last_hidden_state, hidden_states, or feature_maps."
        )

    def select_patch_tokens(self, tokens, input_h, input_w):
        b, total_tokens, c = tokens.shape

        start = 0

        if self.drop_cls_token:
            start += 1

        if self.drop_register_tokens and self.num_register_tokens > 0:
            start += self.num_register_tokens

        patch_tokens = tokens[:, start:, :]

        grid_h = input_h // self.patch_size
        grid_w = input_w // self.patch_size
        expected_tokens = grid_h * grid_w

        if patch_tokens.shape[1] > expected_tokens:
            patch_tokens = patch_tokens[:, :expected_tokens, :]

        if patch_tokens.shape[1] != expected_tokens:
            raise RuntimeError(
                f"Patch token count mismatch. "
                f"Got {patch_tokens.shape[1]}, expected {expected_tokens}. "
                f"Input size: {(input_h, input_w)}, total tokens: {total_tokens}."
            )

        patch_tokens = patch_tokens.contiguous().float()

        if self.l2_normalize:
            patch_tokens = F.normalize(patch_tokens, p=2, dim=2)

        self.last_grid_size = (grid_h, grid_w)

        return patch_tokens

    def forward(self, x, return_all=False):
        x = self.prepare_input(x)
        input_h, input_w = x.shape[-2], x.shape[-1]
        autocast_dtype = self.get_autocast_dtype()

        with torch.no_grad():
            if autocast_dtype is None:
                outputs = self.backbone(
                    pixel_values=x,
                    return_dict=True,
                )
            else:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = self.backbone(
                        pixel_values=x,
                        return_dict=True,
                    )

        patch_tokens = self.outputs_to_patch_tokens(
            outputs=outputs,
            input_h=input_h,
            input_w=input_w,
        )

        if not return_all:
            return patch_tokens

        global_feature = patch_tokens.mean(dim=1)

        output_keys = []
        if hasattr(outputs, "keys"):
            output_keys = list(outputs.keys())

        return {
            "patch_tokens": patch_tokens,
            "global_feature": global_feature,
            "grid_size": self.last_grid_size,
            "input_shape": tuple(x.shape),
            "patch_token_shape": tuple(patch_tokens.shape),
            "model_name": self.model_name,
            "dino_version": self.dino_version,
            "use_registers": self.use_registers,
            "model_loader": self.model_loader,
            "processor_mean": self.image_mean.detach().cpu().flatten().tolist(),
            "processor_std": self.image_std.detach().cpu().flatten().tolist(),
            "normalize": self.normalize,
            "precision": self.precision,
            "patch_size": self.patch_size,
            "drop_cls_token": self.drop_cls_token,
            "drop_register_tokens": self.drop_register_tokens,
            "output_keys": output_keys,
        }
