# ComfyUI-QwenVL-Mod — unified HF/GGUF vision-language node.
# One node selects between Transformers (HF) and llama.cpp (GGUF) backends via a
# backend dropdown and a prefixed model list. Old separate nodes are kept for
# backward compatibility.

import torch

import AILab_QwenVL as _hf
import AILab_QwenVL_GGUF as _gguf
from qwenvl_presets import (
    DURATION_OPTIONS, DEFAULT_DURATION,
    TEXT_STYLE_NAMES, TEXT_PROMPTS, resolve_text_style,
)


HF_VL_MODELS = getattr(_hf, "HF_VL_MODELS", {})
GGUF_VL_CATALOG = getattr(_gguf, "GGUF_VL_CATALOG", {})
PRESET_PROMPTS = getattr(_hf, "PRESET_PROMPTS") or ["Describe this image in detail."]
Quantization = _hf.Quantization
ATTENTION_MODES = _hf.ATTENTION_MODES
CAMERA_TAG_OPTIONS = _hf.CAMERA_TAG_OPTIONS
CAMERA_TAG_TOOLTIP = _hf.CAMERA_TAG_TOOLTIP
STYLE_TAG_OPTIONS = _hf.STYLE_TAG_OPTIONS
STYLE_TAG_TOOLTIP = _hf.STYLE_TAG_TOOLTIP
STYLE_TAG_DESCRIPTIONS = _hf.STYLE_TAG_DESCRIPTIONS
TOOLTIPS = _hf.TOOLTIPS


HF_PREFIX = "HF: "
GGUF_PREFIX = "GGUF: "
TEXT_PREFIX = "Text › "


def _combined_prompts():
    prompts = list(PRESET_PROMPTS)
    prompts += [f"{TEXT_PREFIX}{s}" for s in TEXT_STYLE_NAMES]
    return prompts


def _resolve_face_prompt(preset_prompt, duration):
    """'Text › X' selects a text-enhancement style: resolve it to its system
    prompt so the VL backend treats it as an inline template (passthrough)."""
    if preset_prompt.startswith(TEXT_PREFIX):
        _, key = resolve_text_style(preset_prompt[len(TEXT_PREFIX):], duration)
        return TEXT_PROMPTS.get(key, preset_prompt)
    return preset_prompt


def _apply_style_tag(prompt, style_tag):
    tag = (style_tag or "").strip().upper().strip("[]")
    desc = STYLE_TAG_DESCRIPTIONS.get(tag)
    if not desc:
        return prompt
    directive = f"[{tag}] {desc}"
    return f"{directive}\n\n{prompt.strip()}" if prompt and prompt.strip() else directive


def _duration_seconds(duration):
    try:
        return float(str(duration).rstrip("s"))
    except (TypeError, ValueError):
        return float(DEFAULT_DURATION.rstrip("s"))


def _with_ui(result, duration=None):
    text = result[0] if isinstance(result, (list, tuple)) else result
    out = result if isinstance(result, (list, tuple)) else (result,)
    if duration is not None:
        out = tuple(out) + (_duration_seconds(duration),)
    return {"ui": {"text": [text]}, "result": out}


def _combined_model_list():
    hf_models = sorted(HF_VL_MODELS.keys())
    gguf_all = GGUF_VL_CATALOG.get("models") or {}
    gguf_models = sorted([k for k, e in gguf_all.items() if (e or {}).get("mmproj_filename")])
    models = []
    if gguf_models:
        models.extend([f"{GGUF_PREFIX}{m}" for m in gguf_models])
    if hf_models:
        models.extend([f"{HF_PREFIX}{m}" for m in hf_models])
    if not models:
        models = ["(no models found)"]
    return models


PREFERRED_GGUF_DEFAULT = "heretic-forge-Q6_K"


def _default_model():
    models = _combined_model_list()
    for m in models:
        if m.startswith(GGUF_PREFIX) and PREFERRED_GGUF_DEFAULT in m:
            return m
    for m in models:
        if m.startswith(GGUF_PREFIX):
            return m
    return models[0]


class QwenVL_Unified:
    """Single node that runs a Qwen-VL model on HF Transformers or GGUF."""

    def __init__(self):
        self._hf = _hf.AILab_QwenVL_Advanced()
        self._gguf = _gguf.AILab_QwenVL_GGUF_Advanced()

    @classmethod
    def INPUT_TYPES(cls):
        prompts = _combined_prompts()
        preferred = "IMG › Detailed"
        default_prompt = preferred if preferred in prompts else prompts[0]
        return {
            "required": {
                "model_name": (_combined_model_list(), {"default": _default_model(), "tooltip": "HF models are prefixed with 'HF: ', GGUF models with 'GGUF: '. The prefix selects the backend."}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS.get("preset_prompt", "")}),
                "camera_tag": (CAMERA_TAG_OPTIONS, {"default": "None", "tooltip": CAMERA_TAG_TOOLTIP}),
                "style_tag": (STYLE_TAG_OPTIONS, {"default": "None", "tooltip": STYLE_TAG_TOOLTIP}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS.get("prompt", "")}),
                "max_tokens": ("INT", {"default": 8192, "min": 64, "max": 8192, "tooltip": TOOLTIPS.get("max_tokens", "")}),
                "keep_model_loaded": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS.get("seed", "")}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt directly."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "First reference image (single image). For R2VA this is Picture 1 — subject (S1)."}),
                "image2": ("IMAGE", {"tooltip": "Second reference image (single image). For R2VA this is Picture 2 — subject (S2)."}),
                "image3": ("IMAGE", {"tooltip": "Third reference image (single image). For R2VA this is Picture 3 — subject (S3)."}),
                "video": ("IMAGE", {"tooltip": "Video frames input. Use frame_count to control how many frames are sampled."}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": TOOLTIPS.get("frame_count", "")}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware presets (MiniMax/LTX/Wan). Ignored by image presets."}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("PROMPT", "duration")
    FUNCTION = "process"
    CATEGORY = "⚒️ QwenVL-Mod"

    def process(
        self,
        model_name,
        preset_prompt,
        camera_tag,
        style_tag,
        prompt,
        max_tokens,
        keep_model_loaded,
        seed,
        keep_last_prompt,
        passthrough=False,
        image=None,
        image2=None,
        image3=None,
        video=None,
        frame_count=16,
        duration=DEFAULT_DURATION,
        **kwargs,
    ):
        preset_prompt = _resolve_face_prompt(preset_prompt, duration)
        prompt = _apply_style_tag(prompt, style_tag)
        extra_images = [kwargs[f"image{i}"] for i in range(4, 10) if kwargs.get(f"image{i}") is not None]
        if model_name.startswith(GGUF_PREFIX):
            m = model_name[len(GGUF_PREFIX):]
            return _with_ui(self._gguf.process(
                model_name=m,
                device="auto",
                preset_prompt=preset_prompt,
                camera_tag=camera_tag,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.25,
                top_p=0.9,
                repetition_penalty=1.0,
                frame_count=frame_count,
                ctx=32768,
                n_batch=512,
                gpu_layers=-1,
                image_max_tokens=4096,
                top_k=20,
                pool_size=4194304,
                keep_model_loaded=keep_model_loaded,
                seed=seed,
                keep_last_prompt=keep_last_prompt,
                passthrough=passthrough,
                image=image,
                image2=image2,
                image3=image3,
                video=video,
                duration=duration,
                extra_images=extra_images,
            ), duration)

        if model_name.startswith(HF_PREFIX):
            m = model_name[len(HF_PREFIX):]
        else:
            m = model_name
        return _with_ui(self._hf.process(
            model_name=m,
            quantization=Quantization.FP16.value,
            attention_mode="auto",
            use_torch_compile=False,
            device="auto",
            preset_prompt=preset_prompt,
            camera_tag=camera_tag,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.25,
            top_p=0.9,
            num_beams=1,
            repetition_penalty=1.0,
            keep_model_loaded=keep_model_loaded,
            seed=seed,
            keep_last_prompt=keep_last_prompt,
            passthrough=passthrough,
            image=image,
            image2=image2,
            image3=image3,
            video=video,
            frame_count=frame_count,
            duration=duration,
            extra_images=extra_images,
        ), duration)


class QwenVL_Unified_Advanced(QwenVL_Unified):
    """Unified node exposing all backend-specific knobs."""

    DEPRECATED = True
    DEV_ONLY = True

    @classmethod
    def INPUT_TYPES(cls):
        prompts = _combined_prompts()
        preferred = "IMG › Detailed"
        default_prompt = preferred if preferred in prompts else prompts[0]
        num_gpus = torch.cuda.device_count()
        gpu_list = [f"cuda:{i}" for i in range(num_gpus)]
        device_options = ["auto", "cpu", "mps"] + gpu_list
        return {
            "required": {
                "model_name": (_combined_model_list(), {"default": _default_model(), "tooltip": "HF models are prefixed with 'HF: ', GGUF models with 'GGUF: '. The prefix selects the backend."}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS.get("preset_prompt", "")}),
                "camera_tag": (CAMERA_TAG_OPTIONS, {"default": "None", "tooltip": CAMERA_TAG_TOOLTIP}),
                "style_tag": (STYLE_TAG_OPTIONS, {"default": "None", "tooltip": STYLE_TAG_TOOLTIP}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS.get("prompt", "")}),
                "device": (device_options, {"default": "auto", "tooltip": TOOLTIPS.get("device", "")}),
                "max_tokens": ("INT", {"default": 8192, "min": 64, "max": 8192, "tooltip": TOOLTIPS.get("max_tokens", "")}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0}),
                "keep_model_loaded": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS.get("seed", "")}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt directly."}),
                # HF-specific
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS.get("quantization", "")}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS.get("attention_mode", "")}),
                "use_torch_compile": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS.get("use_torch_compile", "")}),
                "num_beams": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": TOOLTIPS.get("num_beams", "")}),
                # GGUF-specific
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": TOOLTIPS.get("frame_count", "")}),
                "ctx": ("INT", {"default": 32768, "min": 1024, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 512, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200}),
                "image_max_tokens": ("INT", {"default": 4096, "min": 256, "max": 1024000, "step": 256}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 32768}),
                "pool_size": ("INT", {"default": 4194304, "min": 1048576, "max": 10485760, "step": 524288}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "First reference image (single image). For R2VA this is Picture 1 — subject (S1)."}),
                "image2": ("IMAGE", {"tooltip": "Second reference image (single image). For R2VA this is Picture 2 — subject (S2)."}),
                "image3": ("IMAGE", {"tooltip": "Third reference image (single image). For R2VA this is Picture 3 — subject (S3)."}),
                "video": ("IMAGE", {"tooltip": "Video frames input. Use frame_count to control how many frames are sampled."}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware presets (MiniMax/LTX/Wan). Ignored by image presets."}),
            },
        }

    def process(
        self,
        model_name,
        preset_prompt,
        camera_tag,
        style_tag,
        prompt,
        device,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        keep_model_loaded,
        seed,
        keep_last_prompt,
        passthrough,
        quantization,
        attention_mode,
        use_torch_compile,
        num_beams,
        frame_count,
        ctx,
        n_batch,
        gpu_layers,
        image_max_tokens,
        top_k,
        pool_size,
        image=None,
        image2=None,
        image3=None,
        video=None,
        duration=DEFAULT_DURATION,
        **kwargs,
    ):
        preset_prompt = _resolve_face_prompt(preset_prompt, duration)
        prompt = _apply_style_tag(prompt, style_tag)
        extra_images = [kwargs[f"image{i}"] for i in range(4, 10) if kwargs.get(f"image{i}") is not None]
        if model_name.startswith(GGUF_PREFIX):
            m = model_name[len(GGUF_PREFIX):]
            return _with_ui(self._gguf.process(
                model_name=m,
                device=device,
                preset_prompt=preset_prompt,
                camera_tag=camera_tag,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                frame_count=frame_count,
                ctx=ctx,
                n_batch=n_batch,
                gpu_layers=gpu_layers,
                image_max_tokens=image_max_tokens,
                top_k=top_k,
                pool_size=pool_size,
                keep_model_loaded=keep_model_loaded,
                seed=seed,
                keep_last_prompt=keep_last_prompt,
                passthrough=passthrough,
                image=image,
                image2=image2,
                image3=image3,
                video=video,
                duration=duration,
                extra_images=extra_images,
            ), duration)

        if model_name.startswith(HF_PREFIX):
            m = model_name[len(HF_PREFIX):]
        else:
            m = model_name
        return _with_ui(self._hf.process(
            model_name=m,
            quantization=quantization,
            attention_mode=attention_mode,
            use_torch_compile=use_torch_compile,
            device=device,
            preset_prompt=preset_prompt,
            camera_tag=camera_tag,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            keep_model_loaded=keep_model_loaded,
            seed=seed,
            keep_last_prompt=keep_last_prompt,
            passthrough=passthrough,
            image=image,
            image2=image2,
            image3=image3,
            video=video,
            frame_count=frame_count,
            duration=duration,
            extra_images=extra_images,
        ), duration)


NODE_CLASS_MAPPINGS = {
    "QwenVL_Unified": QwenVL_Unified,
    "QwenVL_Unified_Advanced": QwenVL_Unified_Advanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenVL_Unified": "⚒️ Qwen Forge",
    "QwenVL_Unified_Advanced": "⚒️ Qwen Forge Advanced",
}
