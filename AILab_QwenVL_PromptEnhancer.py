# This integration script follows GPL-3.0 License.
# When using or modifying this code, please respect both the original model licenses
# and this integration's license terms.
#
# Source: https://github.com/1038lab/ComfyUI-QwenVL

import gc
import hashlib
import json
import platform
import re
from enum import Enum
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from AILab_OutputCleaner import OutputCleanConfig, clean_model_output, prompt_output_guard
from wildcard_util import expand_wildcard_tokens
from qwenvl_presets import (
    TEXT_STYLE_NAMES, TEXT_PROMPTS, TEXT_DURATIONS,
    DURATION_OPTIONS, DEFAULT_DURATION, resolve_text_style,
)

from AILab_QwenVL import (
    ATTENTION_MODES,
    CAMERA_TAG_OPTIONS,
    CAMERA_TAG_TOOLTIP,
    STYLE_TAG_OPTIONS,
    STYLE_TAG_TOOLTIP,
    STYLE_TAG_DESCRIPTIONS,
    add_danbooru_guidance,
    style_reference_guard,
    HF_TEXT_MODELS,
    HF_VL_MODELS,
    PROMPT_CACHE,
    ensure_cuda_vram_headroom,
    get_cache_key,
    get_alternative_cache_key,
    save_prompt_cache,
    QwenVLBase,
    Quantization,
    TOOLTIPS,
)

# Simple global variable to store last generated prompt
LAST_SAVED_PROMPT = None

NODE_DIR = Path(__file__).parent
SYSTEM_PROMPTS_PATH = NODE_DIR / "AILab_System_Prompts.json"

DEFAULT_STYLES = {
    "📝 Enhance": "Write one production-ready prompt paragraph in the same language as the user. Expand the idea with concrete subject, action, environment, lighting, camera, composition, color, texture, mood, and style details. Output only the final prompt paragraph.",
    "📝 Refine": "Write one polished prompt paragraph in the same language as the user. Preserve the core intent, remove redundancy and contradiction, and add useful visual specificity for subject, scene, lighting, camera perspective, composition, palette, texture, and atmosphere. Output only the final prompt paragraph.",
    "📝 Creative Rewrite": "Write one fresh, imaginative prompt paragraph in the same language as the user. Preserve the core intent while adding cohesive cinematic atmosphere, gesture, micro-details, color relationships, light interaction, materials, depth, and composition. Output only the final prompt paragraph.",
    "📝 Detailed Visual": "Write one highly detailed visual prompt paragraph in the same language as the user. Include subject traits, pose, expression, wardrobe, materials, foreground, midground, background, lighting source and direction, palette, contrast, lens feel, depth of field, framing, and final aesthetic style. Output only the final prompt paragraph.",
    "📝 Artistic Style": "Write one artistic prompt paragraph in the same language as the user. Build a coherent visual direction with mood, palette, shape language, contrast, material feel, camera perspective, composition rhythm, and fitting style references. Output only the final prompt paragraph.",
    "📝 Technical Specs": "Write one clear technical photography or cinematography prompt paragraph in the same language as the user. Include camera distance, angle, lens feel, aperture or depth of field, focus target, lighting type and direction, color temperature, contrast, framing, background separation, texture rendering, and final image style. Output only the final prompt paragraph.",
}


def _load_prompt_styles() -> dict[str, str]:
    styles = dict(TEXT_PROMPTS)
    try:
        with open(SYSTEM_PROMPTS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        qwen_text = data.get("qwen_text") or {}
        legacy_styles = qwen_text.get("styles") or {}
        if isinstance(legacy_styles, dict) and legacy_styles:
            styles.update({
                name: entry.get("system_prompt", "")
                for name, entry in legacy_styles.items()
                if isinstance(entry, dict) and entry.get("system_prompt")
            })
            return styles
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[QwenVL] Prompt style load failed: {exc}")
    return styles or DEFAULT_STYLES


PROMPT_STYLES = _load_prompt_styles()


class AILab_QwenVL_PromptEnhancer(QwenVLBase):
    STYLES = PROMPT_STYLES

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ENHANCED_OUTPUT",)
    FUNCTION = "process"
    CATEGORY = "⚒️ QwenVL-Mod"
    DEPRECATED = True
    DEV_ONLY = True

    def __init__(self):
        super().__init__()
        self.text_model = None
        self.text_tokenizer = None
        self.text_signature = None

    @classmethod
    def INPUT_TYPES(cls):
        models = list(HF_TEXT_MODELS.keys()) + [name for name in HF_VL_MODELS.keys() if name not in HF_TEXT_MODELS]
        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        styles = list(TEXT_STYLE_NAMES) or list(cls.STYLES.keys())
        preferred_style = "Enhance"
        default_style = preferred_style if preferred_style in styles else (styles[0] if styles else "Enhance")
        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": TOOLTIPS["model_name"]}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS["quantization"]}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS["attention_mode"]}),
                "use_torch_compile": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS["use_torch_compile"]}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": TOOLTIPS["device"]}),
                "prompt_text": ("STRING", {"default": "", "multiline": True, "tooltip": "Prompt text to enhance. Leave blank to just emit the preset instruction."}),
                "enhancement_style": (styles, {"default": default_style}),
                "camera_tag": (CAMERA_TAG_OPTIONS, {"default": "None", "tooltip": CAMERA_TAG_TOOLTIP}),
                "style_tag": (STYLE_TAG_OPTIONS, {"default": "None", "tooltip": STYLE_TAG_TOOLTIP}),
                "max_tokens": ("INT", {"default": 8192, "min": 32, "max": 16384}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 1.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt_text directly. Use when the chat already generated the final prompt — saves VRAM and inference time."}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware styles (MiniMax/LTX/Wan). Ignored by generic styles."}),
            }
        }

    def process(
        self,
        model_name,
        quantization,
        attention_mode,
        use_torch_compile,
        device,
        prompt_text,
        enhancement_style,
        camera_tag,
        style_tag,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        keep_model_loaded,
        seed,
        keep_last_prompt=False,
        passthrough=False,
        duration=DEFAULT_DURATION,
    ):
        global LAST_SAVED_PROMPT

        # Expand TagForge __wildcard__ tokens before anything else — also in
        # passthrough mode, so raw tokens never reach the downstream prompt.
        prompt_text = expand_wildcard_tokens(prompt_text or "")

        # Passthrough mode: skip model loading entirely, return prompt_text as-is.
        if passthrough:
            print(f"[QwenVL PromptEnhancer] Passthrough mode ON — skipping model load, returning prompt_text directly ({len(prompt_text or '')} chars)")
            return (prompt_text or "",)

        # Simple keep last prompt logic
        if keep_last_prompt:
            print(f"[QwenVL PromptEnhancer HF] Keep last prompt enabled - using last saved prompt")
            if LAST_SAVED_PROMPT:
                print(f"[QwenVL PromptEnhancer HF] Using last prompt: {LAST_SAVED_PROMPT[:50]}...")
                return (LAST_SAVED_PROMPT,)
            else:
                print(f"[QwenVL PromptEnhancer HF] No previous prompt found, returning empty")
                return ("",)

        # Always generate when keep last prompt is disabled
        print(f"[QwenVL PromptEnhancer HF] Keep last prompt disabled - generating new prompt")

        enhancement_style, style_key = resolve_text_style(enhancement_style, duration)
        style_instruction = self.STYLES.get(
            style_key,
            self.STYLES.get(enhancement_style, next(iter(self.STYLES.values()), "")),
        ).strip()
        style_instruction = add_danbooru_guidance(style_instruction, enhancement_style)
        base_instruction = "\n\n".join(part for part in (style_instruction, prompt_output_guard()) if part)
        user_prompt = prompt_text.strip() or "Describe a scene vividly."
        merged_prompt = f"{user_prompt}\n\n{base_instruction}".strip()

        # ── Style tag injection ────────────────────────────────────────
        # Only for T2V (no image): inject visual style as prefix + reminder
        STYLE_TAGS = list(STYLE_TAG_DESCRIPTIONS.keys())
        found_style_tag = None
        if style_tag and style_tag.strip() and style_tag.strip().upper() != "NONE":
            tag_clean = style_tag.strip().upper().strip("[]")
            if tag_clean in STYLE_TAGS:
                found_style_tag = tag_clean
        if not found_style_tag and prompt_text and prompt_text.strip():
            upper = prompt_text.upper()
            for tag in STYLE_TAGS:
                if f"[{tag}]" in upper:
                    found_style_tag = tag
                    break
        if found_style_tag:
            desc = STYLE_TAG_DESCRIPTIONS.get(found_style_tag, "")
            tag_str = f"[{found_style_tag}]"
            merged_prompt = (
                f"{tag_str}\n\n{merged_prompt}\n\n"
                f"═══ FINAL STYLE DIRECTIVE (HIGHEST PRIORITY) ═══\n"
                f"Visual style: {tag_str} — {desc}\n"
                f"You MUST use this visual style for the ENTIRE clip. "
                f"State it explicitly in the first sentence and "
                f"maintain it consistently.{style_reference_guard(enhancement_style, style_instruction)}\n"
                f"═══ END DIRECTIVE ═══"
            )

        if model_name in HF_TEXT_MODELS:
            enhanced = self._invoke_text(
                model_name,
                quantization,
                device,
                merged_prompt,
                max_tokens,
                temperature,
                top_p,
                repetition_penalty,
                keep_model_loaded,
                seed,
            )
        else:
            enhanced = self._invoke_qwen(
                model_name,
                quantization,
                attention_mode,
                use_torch_compile,
                device,
                merged_prompt,
                max_tokens,
                temperature,
                top_p,
                repetition_penalty,
                keep_model_loaded,
                seed,
                camera_tag=camera_tag,
            )

        enhanced = enhanced.strip()
        if found_style_tag:
            enhanced = re.sub(rf"^\[{re.escape(found_style_tag)}\]\s*", "", enhanced, count=1, flags=re.IGNORECASE).strip()

        # Save the generated prompt for future bypass mode
        LAST_SAVED_PROMPT = enhanced
        print(f"[QwenVL PromptEnhancer HF] Saved prompt for bypass mode: {LAST_SAVED_PROMPT[:50]}...")

        return (enhanced,)

    def _invoke_qwen(
        self,
        model_name,
        quantization,
        attention_mode,
        use_torch_compile,
        device,
        prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        keep_model_loaded,
        seed,
        camera_tag="None",
    ):
        output = self.run(
            model_name=model_name,
            quantization=quantization,
            preset_prompt="🪄 Prompt Refine & Expand",
            prompt=prompt,
            image=None,
            image2=None,
            frame_count=1,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            repetition_penalty=repetition_penalty,
            seed=seed,
            keep_model_loaded=keep_model_loaded,
            attention_mode=attention_mode,
            use_torch_compile=use_torch_compile,
            device=device,
            camera_tag=camera_tag,
        )
        return output[0]

    def _load_text_model(self, model_name, quantization, device_choice):
        info = HF_TEXT_MODELS.get(model_name, {})
        repo_id = info.get("repo_id")
        if not repo_id:
            raise ValueError(f"[QwenVL] Missing repo_id for text model: {model_name}")

        if device_choice == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        else:
            device = device_choice

        if quantization == Quantization.Q4:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == Quantization.Q8:
            quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quant_cfg = None

        # BnB needs a GPU and cannot tolerate a post-load .to(device).
        if quant_cfg is not None and device == "cpu":
            print("[QwenVL] ⚠️  BitsAndBytes requires a CUDA/ROCm GPU — falling back to FP32 on CPU")
            quant_cfg = None

        signature = (repo_id, quantization, device)
        if self.text_model is not None and self.text_signature == signature:
            ensure_cuda_vram_headroom("QwenVL PromptEnhancer HF", min_free_gb=1.0, min_free_ratio=0.08)
            return

        self.text_model = None
        self.text_tokenizer = None
        self.text_signature = None

        load_kwargs = {"trust_remote_code": True}
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
            # accelerate must dispatch BnB weights straight to the target GPU.
            load_kwargs["device_map"] = device if device.startswith("cuda") else "auto"
        else:
            load_kwargs["dtype"] = torch.float16 if device == "cuda" else torch.float32

        print(f"[QwenVL] Loading text model {model_name} ({quantization})")
        self.text_tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        self.text_model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs).eval()
        # Only move non-BnB models — BnB is already dispatched via device_map.
        if quant_cfg is None:
            self.text_model.to(device)
        ensure_cuda_vram_headroom("QwenVL PromptEnhancer HF", min_free_gb=1.0, min_free_ratio=0.08)
        # Detect Qwen3.x family from loaded model config
        hf_model_type = getattr(self.text_model.config, "model_type", None)
        self.is_qwen35 = bool(
            (hf_model_type and "qwen3" in hf_model_type)
            or "qwen3" in model_name.lower()
        )
        if self.is_qwen35:
            print(f"[QwenVL] Qwen3 family detected (model_type={hf_model_type}): Will disable thinking in chat template.")
        self.text_signature = signature

    def _invoke_text(
        self,
        model_name,
        quantization,
        device,
        prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        keep_model_loaded,
        seed,
    ):
        self._load_text_model(model_name, quantization, device)
        ensure_cuda_vram_headroom("QwenVL PromptEnhancer HF", min_free_gb=1.0, min_free_ratio=0.08)

        if device == "auto":
            device_choice = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        else:
            device_choice = device

        is_qwen35 = getattr(self, "is_qwen35", False)
        if is_qwen35:
            prompt = "/no_think\n" + prompt

        messages = [{"role": "user", "content": prompt}]
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}

        # Inject the disable thinking kwargs for HF Transformers correctly
        if is_qwen35:
            template_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            formatted_prompt = self.text_tokenizer.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            # Older chat templates may not accept enable_thinking; retry without it
            template_kwargs.pop("chat_template_kwargs", None)
            try:
                formatted_prompt = self.text_tokenizer.apply_chat_template(messages, **template_kwargs)
            except Exception:
                formatted_prompt = prompt
        except Exception:
            # Fallback to raw prompt if the tokenizer lacks a chat template
            formatted_prompt = prompt

        kwargs = {
            "max_new_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "eos_token_id": self.text_tokenizer.eos_token_id,
            "pad_token_id": self.text_tokenizer.eos_token_id,
        }

        def _looks_like_planning(text: str) -> bool:
            if not text:
                return False
            return bool(
                re.search(
                    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*(okay[,.:]?|first[,.:]?|next[,.:]?|then[,.:]?|wait[,.:]?|final\s+plan|final\s+check)\b",
                    text,
                )
                or re.search(r"(?i)\b(i\s+(should|need|must|will|am\s+going\s+to|have\s+to))\b", text)
            )

        def _generate(user_prompt, temp):
            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            gen_inputs = self.text_tokenizer(user_prompt, return_tensors="pt").to(device_choice)
            gen_kwargs = dict(kwargs)
            gen_kwargs["temperature"] = temp
            out = self.text_model.generate(**gen_inputs, **gen_kwargs)
            gen_tokens = out[0][gen_inputs["input_ids"].shape[1]:]
            return self.text_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        raw = _generate(formatted_prompt, temperature)
        result = clean_model_output(raw, OutputCleanConfig(mode="prompt")) or raw

        # Some Qwen3.x instruct models emit <think> blocks regardless of the
        # /no_think hint — if the output is only planning, do one constrained
        # retry asking for the final prompt text only (same as GGUF path).
        if "<think" in raw.lower() or _looks_like_planning(result):
            tail = re.split(r"</think>", raw, flags=re.IGNORECASE)[-1].strip()
            tail = clean_model_output(tail, OutputCleanConfig(mode="prompt"))
            if tail and not _looks_like_planning(tail):
                result = tail
            else:
                retry_system = (
                    "You are a professional photography prompt writer.\n"
                    "Output ONLY ONE final photography prompt paragraph.\n"
                    "No analysis, no planning steps, no first-person, and no <think>.\n"
                    "No bullet points, no headings, no JSON, no markdown, no quotes."
                )
                retry_msgs = [{"role": "system", "content": retry_system},
                              {"role": "user", "content": f"Rewrite the following into the final prompt paragraph:\n\n{raw}\n"}]
                try:
                    retry_prompt = self.text_tokenizer.apply_chat_template(retry_msgs, tokenize=False, add_generation_prompt=True)
                except Exception:
                    retry_prompt = retry_msgs[1]["content"]
                raw_retry = _generate(retry_prompt, 0.4)
                cleaned_retry = clean_model_output(raw_retry, OutputCleanConfig(mode="prompt"))
                if cleaned_retry and not _looks_like_planning(cleaned_retry):
                    result = cleaned_retry

        # Cache the generated text
        # PROMPT_CACHE[cache_key] = {
        #     "text": result,
        #     "timestamp": None,  # PromptEnhancer doesn't have CUDA events
        #     "model": model_name,
        #     "preset": style,
        #     "seed": seed,
        #     "image_hash": None,  # PromptEnhancer doesn't use images
        #     "video_hash": None   # PromptEnhancer doesn't use videos
        # }
        # save_prompt_cache()  # Save cache to file

        # print(f"[QwenVL PromptEnhancer HF] Cached new prompt for seed {seed}: {cache_key[:8]}...")

        if not keep_model_loaded:
            self.text_model = None
            self.text_tokenizer = None
            self.text_signature = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return result

NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_PromptEnhancer": AILab_QwenVL_PromptEnhancer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_PromptEnhancer": "✍🏻 QwenVL-Mod Prompt Enhancer",
}
