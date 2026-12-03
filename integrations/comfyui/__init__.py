# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""ComfyUI-Manager entry for the LiteCa FLUX.1 patch."""

from liteca import AnchorSteps, LiteCaConfig, apply_comfyui_patch


class LiteCaPatch:
    CATEGORY = "model_patches"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "gate_rank": ("INT", {"default": 1, "min": 0}),
                "warmup_steps": ("INT", {"default": 3, "min": 1}),
                "refresh_interval": ("INT", {"default": 6, "min": 1}),
                "forecast": (["taylor", "hermite", "ema", "reuse"],),
                "correction": (["ttc", "fixed"],),
            },
            "optional": {
                "anchor_steps": ("STRING", {"default": "", "placeholder": "0,1,4,8"})
            },
        }

    def patch(
        self,
        model,
        gate_rank,
        warmup_steps,
        refresh_interval,
        forecast,
        correction,
        anchor_steps="",
    ):
        config = LiteCaConfig(
            gate_rank=gate_rank,
            warmup_steps=warmup_steps,
            refresh_interval=refresh_interval,
            forecast=forecast,
            correction=correction,
            cache_precision="model",
        )
        schedule = (
            AnchorSteps(tuple(int(step) for step in anchor_steps.split(",")))
            if anchor_steps.strip()
            else None
        )
        return (apply_comfyui_patch(model, config, schedule=schedule),)


NODE_CLASS_MAPPINGS = {"LiteCaPatch": LiteCaPatch}
NODE_DISPLAY_NAME_MAPPINGS = {"LiteCaPatch": "LiteCa Patch (FLUX.1)"}
