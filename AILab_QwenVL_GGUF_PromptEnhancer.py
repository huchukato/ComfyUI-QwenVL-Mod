# ComfyUI-QwenVL GGUF prompt enhancer
#
# GGUF nodes powered by llama.cpp for Qwen-VL models, including the latest Qwen3-VL.
# Provides vision-capable GGUF inference and prompt execution.
#
# Models are loaded via llama-cpp-python and configured through gguf_models.json.
# This integration script follows GPL-3.0 License.
# When using or modifying this code, please respect both the original model licenses
# and this integration's license terms.
#
# Source: https://github.com/1038lab/ComfyUI-QwenVL

import base64
import gc
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, snapshot_download
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None
    print("[QwenVL] llama-cpp-python is not installed — GGUF nodes register but need a "
          "vision-capable build to run. Local install: `pip install llama-cpp-python`; "
          "for CUDA/vision wheels see github.com/1038lab/ComfyUI-QwenVL/blob/main/docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md")

import folder_paths
from AILab_OutputCleaner import OutputCleanConfig, clean_model_output, prompt_output_guard
from wildcard_util import expand_wildcard_tokens

# Import cache functions from main module
import sys
sys.path.append(str(Path(__file__).parent))
from AILab_QwenVL import PROMPT_CACHE, ensure_cuda_vram_headroom, get_cache_key, get_alternative_cache_key, save_prompt_cache, CAMERA_TAG_OPTIONS, CAMERA_TAG_TOOLTIP, CAMERA_TAG_DESCRIPTIONS, STYLE_TAG_OPTIONS, STYLE_TAG_TOOLTIP, STYLE_TAG_DESCRIPTIONS, add_danbooru_guidance, camera_directive_location, style_reference_guard
from AILab_QwenVL_GGUF import read_gguf_architecture, find_in_llm_paths, _filter_kwargs_for_callable
from qwenvl_presets import (
    TEXT_STYLE_NAMES, TEXT_PROMPTS, TEXT_DURATIONS, TRANSLATION_PROMPT,
    DURATION_OPTIONS, DEFAULT_DURATION, resolve_text_style,
)

# Simple global variable to store last generated prompt
LAST_SAVED_PROMPT = None

NODE_DIR = Path(__file__).parent
GGUF_CONFIG_PATH = NODE_DIR / "gguf_models.json"
PROMPT_CONFIG_PATH = NODE_DIR / "AILab_System_Prompts.json"


def load_prompt_config():
    styles = dict(TEXT_PROMPTS)
    translation_prompt = TRANSLATION_PROMPT
    # Legacy user file still wins over the bundled presets when present.
    if PROMPT_CONFIG_PATH.exists():
        try:
            with open(PROMPT_CONFIG_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh) or {}
            qwen_text = data.get("qwen_text") or {}
            legacy_styles = qwen_text.get("styles") or {}
            if isinstance(legacy_styles, dict):
                styles.update({
                    name: entry.get("system_prompt", "")
                    for name, entry in legacy_styles.items()
                    if isinstance(entry, dict) and entry.get("system_prompt")
                })
            if isinstance(qwen_text.get("translation_prompt"), str):
                translation_prompt = qwen_text["translation_prompt"]
        except Exception as exc:
            print(f"[QwenVL] Legacy prompt config skipped: {exc}")
    if not styles:
        raise RuntimeError("[QwenVL] No text styles found in presets/*.json")
    return {"styles": styles, "translation_prompt": translation_prompt}


PROMPT_CONFIG = load_prompt_config()
STYLES = PROMPT_CONFIG.get("styles", {})


def _safe_dirname(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return "unknown"
    return "".join(ch for ch in value if ch.isalnum() or ch in "._- ").strip() or "unknown"


def _resolve_base_dir(base_dir_value: str) -> Path:
    base_dir = Path(base_dir_value)
    if base_dir.is_absolute():
        return base_dir
    return Path(folder_paths.models_dir) / base_dir


def _model_name_to_filename_candidates(model_name: str) -> set[str]:
    raw = (model_name or "").strip()
    if not raw:
        return set()
    candidates = {raw, f"{raw}.gguf"}
    if " / " in raw:
        tail = raw.split(" / ", 1)[1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    return candidates


class AILab_QwenVL_GGUF_PromptEnhancer:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ENHANCED_OUTPUT",)
    FUNCTION = "process"
    CATEGORY = "⚒️ QwenVL-Mod"
    DEPRECATED = True
    DEV_ONLY = True

    def __init__(self):
        self.llm = None
        self.current_signature = None
        self.gguf_models = self.load_gguf_models()
        self.styles = STYLES

    @staticmethod
    def _scan_local_gguf_text_models(base_dir: Path, existing_filenames: set[str]) -> dict[str, dict]:
        """Scan the GGUF base directory for locally available text-only .gguf files."""
        local_models: dict[str, dict] = {}
        if not base_dir.exists() or not base_dir.is_dir():
            return local_models
        try:
            for gguf_file in base_dir.rglob("*.gguf"):
                if not gguf_file.is_file():
                    continue
                # Skip mmproj files — they are vision projectors, not text models
                if "mmproj" in gguf_file.name.lower():
                    continue
                if gguf_file.name in existing_filenames:
                    continue
                display = f"[local] {gguf_file.name}"
                local_models[display] = {
                    "filename": str(gguf_file),
                    "is_local": True,
                    "repo_id": None,
                    "alt_repo_ids": [],
                    "author": None,
                    "repo_dirname": gguf_file.parent.name,
                    "context_length": 32768,
                }
        except PermissionError:
            pass
        if local_models:
            print(f"[QwenVL] Discovered {len(local_models)} local GGUF text model(s) on disk")
        return local_models

    @staticmethod
    def load_gguf_models():
        fallback = {
            "base_dir": "LLM/GGUF",
            "models": {},
        }
        data = {}
        if GGUF_CONFIG_PATH.exists():
            try:
                with open(GGUF_CONFIG_PATH, "r", encoding="utf-8") as fh:
                    data = json.load(fh) or {}
            except Exception as exc:
                print(f"[QwenVL] gguf_models.json load failed: {exc}")

        base_dir = data.get("base_dir") or fallback["base_dir"]

        models: dict[str, dict] = {}

        # Legacy/custom direct entries (optional)
        legacy_models = data.get("models") or {}
        if isinstance(legacy_models, dict):
            for name, entry in legacy_models.items():
                if isinstance(entry, dict):
                    models[name] = entry

        # Text catalog: Qwen_model first, then qwenVL_model — the 3.x VL models
        # are multimodal but work fine text-only, so they belong here too.
        seen_display_names: set[str] = set()
        for section in ("Qwen_model", "qwenVL_model"):
            qwen_repos = data.get(section) or {}
            if not isinstance(qwen_repos, dict):
                continue
            for repo_key, repo in qwen_repos.items():
                if not isinstance(repo, dict):
                    continue
                author = repo.get("author") or repo.get("publisher")
                repo_name = repo.get("repo_name") or repo.get("repo_name_override") or repo_key
                defaults = repo.get("defaults") if isinstance(repo.get("defaults"), dict) else {}
                repo_id = repo.get("repo_id")
                alt_repo_ids = repo.get("alt_repo_ids") or []
                model_files = repo.get("model_files") or []
                for model_file in model_files:
                    # Prefer short names in UI: just the filename.
                    display = Path(model_file).name
                    if display in seen_display_names:
                        display = f"{display} ({repo_key})"
                    seen_display_names.add(display)
                    entry = dict(defaults)
                    entry.update(
                        {
                            "author": author,
                            "repo_dirname": repo_name,
                            "repo_id": repo_id,
                            "alt_repo_ids": alt_repo_ids,
                            "filename": model_file,
                        }
                    )
                    models[display] = entry

        # Scan filesystem for locally available models not in JSON config
        # Collect all directories to scan: the configured base_dir + any extra LLM paths from ComfyUI
        existing_filenames = {Path(e.get("filename", "")).name for e in models.values() if e.get("filename")}
        scan_dirs: list[Path] = [_resolve_base_dir(base_dir)]
        try:
            if "LLM" in folder_paths.folder_names_and_paths:
                for llm_path in folder_paths.get_folder_paths("LLM"):
                    gguf_dir = Path(llm_path) / "GGUF"
                    if gguf_dir not in scan_dirs:
                        scan_dirs.append(gguf_dir)
                    llm_p = Path(llm_path)
                    if llm_p not in scan_dirs:
                        scan_dirs.append(llm_p)
        except Exception:
            pass
        for scan_dir in scan_dirs:
            local_models = AILab_QwenVL_GGUF_PromptEnhancer._scan_local_gguf_text_models(scan_dir, existing_filenames)
            models.update(local_models)
            existing_filenames.update(Path(e.get("filename", "")).name for e in local_models.values() if e.get("filename"))

        return {"base_dir": base_dir, "models": models}

    @classmethod
    def INPUT_TYPES(cls):
        styles = list(TEXT_STYLE_NAMES) or list(STYLES.keys())
        preferred_style = "Enhance"
        default_style = preferred_style if preferred_style in styles else (styles[0] if styles else "Enhance")
        temp = cls.load_gguf_models()
        model_keys = sorted(list((temp.get("models") or {}).keys())) or ["(no GGUF models found)"]
        default_model = model_keys[0]
        return {
            "required": {
                "model_name": (model_keys, {"default": default_model, "tooltip": "GGUF model from config or auto-detected from models/LLM/GGUF directory. [local] prefix = found on disk."}),
                "prompt_text": ("STRING", {"default": "", "multiline": True, "tooltip": "Prompt text to enhance. Leave blank to just emit the preset instruction."}),
                "preset_system_prompt": (styles, {"default": default_style}),
                "camera_tag": (CAMERA_TAG_OPTIONS, {"default": "None", "tooltip": CAMERA_TAG_TOOLTIP}),
                "style_tag": (STYLE_TAG_OPTIONS, {"default": "None", "tooltip": STYLE_TAG_TOOLTIP}),
                "max_tokens": ("INT", {"default": 8192, "min": 32, "max": 16384}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 1.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0}),
                "english_output": ("BOOLEAN", {"default": False, "tooltip": "Force final output in English using translation prompt."}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": "Select device; auto prefers GPU when available."}),
                "keep_model_loaded": ("BOOLEAN", {"default": False, "tooltip": "Keep model loaded in memory for faster repeated inference (uses more VRAM)."}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt_text directly. Use when the chat already generated the final prompt — saves VRAM and inference time."}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware styles (MiniMax/LTX/Wan). Ignored by generic styles."}),
                            }
        }

    def clear(self):
        print(f"[QwenVL PromptEnhancer DEBUG] Starting VRAM cleanup...")
        
        # Force cleanup of LLM model
        if self.llm is not None:
            try:
                # Try to explicitly close the LLM if it has a close method
                if hasattr(self.llm, 'close'):
                    self.llm.close()
                elif hasattr(self.llm, '__del__'):
                    self.llm.__del__()
                # Force garbage collection of the model
                del self.llm
            except Exception as e:
                print(f"[QwenVL PromptEnhancer DEBUG] Error closing LLM: {e}")
            finally:
                self.llm = None
        
        # Clear signature
        self.current_signature = None
        
        # Aggressive garbage collection
        gc.collect()
        
        # Force CUDA cache cleanup multiple times
        if torch.cuda.is_available():
            print(f"[QwenVL PromptEnhancer DEBUG] Clearing CUDA cache...")
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            torch.cuda.synchronize()
            # Additional cleanup
            torch.cuda.empty_cache()

        print(f"[QwenVL PromptEnhancer DEBUG] VRAM cleanup completed")

    def _resolve_model_path(self, model_name):
        models = self.gguf_models.get("models") or {}
        entry = models.get(model_name) or {}

        # Back-compat: allow workflows to pass a filename instead of a catalog key.
        if not entry:
            wanted = _model_name_to_filename_candidates(model_name)
            for candidate in models.values():
                filename = candidate.get("filename")
                if filename and Path(filename).name in wanted:
                    entry = candidate
                    break

        # Local models store absolute paths — use directly
        filename = entry.get("filename")
        if filename and Path(filename).is_absolute():
            return Path(filename)

        base_dir = _resolve_base_dir(self.gguf_models.get("base_dir") or "LLM/GGUF")

        path = entry.get("path")
        if path:
            return Path(path).expanduser()

        if filename:
            author = _safe_dirname(str(entry.get("author") or entry.get("publisher") or ""))
            repo_dir = _safe_dirname(str(entry.get("repo_dirname") or model_name))
            bare = Path(filename).name
            if author and author != "unknown":
                default_path = base_dir / author / repo_dir / bare
            else:
                default_path = base_dir / repo_dir / bare

            if default_path.exists():
                return default_path

            found = find_in_llm_paths(
                filename,
                str(entry.get("author") or entry.get("publisher") or ""),
                str(entry.get("repo_dirname") or model_name),
            )
            if found is not None:
                print(f"[QwenVL] Using model from alternate LLM path: {found}")
                return found

            return default_path

        return base_dir / model_name

    def _maybe_download_model(self, model_name, resolved):
        if resolved.exists():
            return
        # Local models should already exist on disk — don't attempt download
        models = self.gguf_models.get("models") or {}
        entry = models.get(model_name) or {}
        if entry.get("is_local"):
            raise FileNotFoundError(f"[QwenVL] Local GGUF model not found: {resolved}")
        if not entry:
            wanted = _model_name_to_filename_candidates(model_name)
            for candidate in models.values():
                filename = candidate.get("filename")
                if filename and Path(filename).name in wanted:
                    entry = candidate
                    break

        repo_ids = [rid for rid in (entry.get("alt_repo_ids") or []) + [entry.get("repo_id")] if rid]
        filename = entry.get("filename") or resolved.name
        if not repo_ids or not filename:
            raise FileNotFoundError(f"[QwenVL] GGUF missing and no repo_id/filename to download: {resolved}")
        target_dir = resolved.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        attempted = []
        for repo_id in repo_ids:
            attempted.append(repo_id)
            print(f"[QwenVL] Downloading GGUF {filename} from {repo_id}")
            try:
                downloaded = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="model",
                    local_dir=str(target_dir),
                )
                downloaded_path = Path(downloaded)
                if downloaded_path.exists() and downloaded_path.resolve() != resolved.resolve():
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    downloaded_path.replace(resolved)
            except Exception as exc:
                print(f"[QwenVL] hf_hub_download failed from {repo_id}: {exc}")
            if resolved.exists():
                break
            try:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    local_dir=str(target_dir),
                    allow_patterns=[filename, f"**/{filename}"],
                )
            except Exception as exc:
                print(f"[QwenVL] Filtered snapshot failed from {repo_id}: {exc}")
            if resolved.exists():
                break
            found = list(target_dir.rglob(filename))
            if found:
                resolved.parent.mkdir(parents=True, exist_ok=True)
                found[0].replace(resolved)
                break
        if not resolved.exists():
            raise FileNotFoundError(f"[QwenVL] GGUF model not found after download: {resolved} (tried: {', '.join(attempted)})")

    def _load_model(self, model_name, device):
        resolved = self._resolve_model_path(model_name)
        self._maybe_download_model(model_name, resolved)
        model_cfg = self.gguf_models["models"].get(model_name, {})
        context_length = model_cfg.get("context_length", 32768)
        signature = (resolved, context_length, device)
        if self.llm is not None and self.current_signature == signature:
            ensure_cuda_vram_headroom("QwenVL PromptEnhancer GGUF", min_free_gb=1.0, min_free_ratio=0.08)
            return

        # Force aggressive cleanup before loading new model (especially for same model conflicts)
        print(f"[QwenVL PromptEnhancer DEBUG] Forcing cleanup before model loading...")
        self.clear()
        
        # Additional wait for CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            time.sleep(0.1)  # Brief pause for cleanup to complete
        resolved.parent.mkdir(parents=True, exist_ok=True)
        if not resolved.exists():
            raise FileNotFoundError(f"[QwenVL] GGUF model not found: {resolved}")
        print(f"[QwenVL] Loading GGUF model from {resolved}")
        if device == "auto":
            device_choice = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        else:
            device_choice = device
        auto_gpu_layers = -1 if device_choice == "cuda" else 0
        threads = None
        if device_choice == "cpu":
            threads = max(os.cpu_count() or 1, 1)
        kwargs = {
            "model_path": str(resolved),
            "n_ctx": context_length,
            "n_gpu_layers": auto_gpu_layers,
            "n_threads": None if threads == 0 else threads,
            "n_batch": 1024,
            "verbose": False,
            "chat_format": "qwen",
        }

        # Detect Qwen3.x family from GGUF metadata instead of relying on model name
        arch = read_gguf_architecture(resolved)
        self.is_qwen35 = bool(
            (arch and "qwen3" in arch)
            or "qwen3" in model_name.lower()
        )
        if self.is_qwen35:
            print(f"[QwenVL] Qwen3 family detected (arch={arch}): Will disable thinking via /no_think + chat_template_kwargs/reasoning.")

        if Llama is None:
            raise RuntimeError(
                "llama-cpp-python is not installed — GGUF prompt enhancement cannot run. "
                "Install a vision-capable build: local `pip install llama-cpp-python`, "
                "CUDA/vision wheels: github.com/1038lab/ComfyUI-QwenVL/blob/main/docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md")
        self.llm = Llama(**kwargs)
        self.current_signature = signature

    def _invoke_llama(
        self,
        system_prompt,
        user_prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        seed,
    ):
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

        def _call(system: str, user: str, temp: float, seed_val: int) -> str:
            ensure_cuda_vram_headroom("QwenVL PromptEnhancer GGUF", min_free_gb=1.0, min_free_ratio=0.08)
            if self.llm is not None and hasattr(self.llm, "reset"):
                try:
                    self.llm.reset()
                except Exception as exc:
                    print(f"[QwenVL PromptEnhancer DEBUG] llama context reset skipped: {exc}")

            effective_user = user
            extra_kwargs = {}
            if getattr(self, "is_qwen35", False):
                effective_user = "/no_think\n" + user
                extra_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
                extra_kwargs["reasoning"] = False
                extra_kwargs = _filter_kwargs_for_callable(self.llm.create_chat_completion, extra_kwargs)

            response = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": effective_user},
                ],
                max_tokens=max_tokens,
                temperature=temp,
                top_p=top_p,
                repeat_penalty=repetition_penalty,
                seed=seed_val,
                **extra_kwargs
            )
            if not response or "choices" not in response or not response["choices"]:
                raise RuntimeError("[QwenVL] llama_cpp returned empty response")
            return (response["choices"][0].get("message", {}).get("content", "") or "").strip()

        raw = _call(system_prompt, user_prompt, float(temperature), int(seed))
        cleaned = clean_model_output(raw, OutputCleanConfig(mode="prompt"))

        # If the model only emitted thinking/planning (common with some Qwen variants),
        # do a single constrained retry asking for final prompt text only.
        if not cleaned or _looks_like_planning(cleaned) or "<think" in raw.lower():
            retry_system = (
                "You are a professional photography prompt writer.\n"
                "Output ONLY ONE final photography prompt paragraph.\n"
                "No analysis, no planning steps, no first-person, and no <think>.\n"
                "No bullet points, no headings, no JSON, no markdown, no quotes."
            )
            retry_user = (
                "Rewrite the following into the final prompt paragraph:\n\n"
                f"{raw}\n"
            )
            raw_retry = _call(retry_system, retry_user, 0.4, int(seed) + 999)
            cleaned_retry = clean_model_output(raw_retry, OutputCleanConfig(mode="prompt"))
            if cleaned_retry and not _looks_like_planning(cleaned_retry):
                return cleaned_retry

        return cleaned or ""

    def process(
        self,
        model_name,
        prompt_text,
        preset_system_prompt,
        camera_tag,
        style_tag,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        english_output,
        device,
        keep_model_loaded,
        seed,
        keep_last_prompt,
        passthrough=False,
        duration=DEFAULT_DURATION,
    ):
        global LAST_SAVED_PROMPT

        # Expand TagForge __wildcard__ tokens before anything else — also in
        # passthrough mode, so raw tokens never reach the downstream prompt.
        prompt_text = expand_wildcard_tokens(prompt_text or "")

        # Passthrough mode: skip model loading entirely, return prompt_text as-is.
        if passthrough:
            print(f"[QwenVL PromptEnhancer GGUF] Passthrough mode ON — skipping model load, returning prompt_text directly ({len(prompt_text or '')} chars)")
            return (prompt_text or "",)

        # Simple keep last prompt logic
        if keep_last_prompt:  # Keep last prompt enabled
            print(f"[QwenVL PromptEnhancer GGUF] Keep last prompt enabled - using last saved prompt")
            if LAST_SAVED_PROMPT:
                print(f"[QwenVL PromptEnhancer GGUF] Using last prompt: {LAST_SAVED_PROMPT[:50]}...")
                return (LAST_SAVED_PROMPT,)
            else:
                print(f"[QwenVL PromptEnhancer GGUF] No previous prompt found, returning empty")
                return ("",)

        # Always generate when keep last prompt is disabled
        print(f"[QwenVL PromptEnhancer GGUF] Keep last prompt disabled - generating new prompt")

        # Generate cache key with all inputs including seed
        cache_prompt = "\n\n".join(
            part for part in (
                prompt_text.strip(),
                f"english_output={bool(english_output)}",
            ) if part
        )
        preset_system_prompt, style_key = resolve_text_style(preset_system_prompt, duration)
        cache_key = get_cache_key(model_name, style_key, cache_prompt, seed=seed)

        # Check cache first (only for random mode)
        if cache_key in PROMPT_CACHE:
            cached_text = PROMPT_CACHE[cache_key].get("text", "")
            if cached_text:
                print(f"[QwenVL PromptEnhancer GGUF] Using cached prompt for seed {seed}: {cache_key[:8]}...")
                return (cached_text.strip(),)

        system_prompt = (self.styles.get(style_key) or "").strip()
        if not system_prompt:
            raise ValueError("system_prompt is empty; check presets/*.json or preset selection.")
        system_prompt = add_danbooru_guidance(system_prompt, preset_system_prompt)
        system_prompt = f"{system_prompt}\n\n{prompt_output_guard()}"
        merged_prompt = prompt_text.strip() or "Describe a scene vividly."

        # ── Camera tag injection ───────────────────────────────────────────
        CAMERA_TAGS = list(CAMERA_TAG_DESCRIPTIONS.keys())
        found_cam_tag = None
        if camera_tag and camera_tag.strip() and camera_tag.strip().upper() != "NONE":
            tag_clean = camera_tag.strip().upper().strip("[]")
            if tag_clean in CAMERA_TAGS:
                found_cam_tag = tag_clean
        if not found_cam_tag and prompt_text and prompt_text.strip():
            upper = prompt_text.upper()
            for tag in CAMERA_TAGS:
                if f"[{tag}]" in upper:
                    found_cam_tag = tag
                    break
        if found_cam_tag:
            desc = CAMERA_TAG_DESCRIPTIONS.get(found_cam_tag, "")
            tag_str = f"[{found_cam_tag}]"
            merged_prompt = f"{tag_str}\n\n{merged_prompt}"
            merged_prompt += (
                f"\n\n═══ FINAL CAMERA DIRECTIVE (HIGHEST PRIORITY) ═══\n"
                f"Camera: {tag_str} — {desc}\n"
                f"You MUST use this camera movement and NO other. "
                f"{camera_directive_location(preset_system_prompt, system_prompt)}\n"
                f"IMPORTANT: the camera tag controls ONLY the camera. "
                f"The subject MUST still have natural, lively action and "
                f"movement throughout the clip — breathing, gestures, "
                f"expression changes, body motion, interaction with the "
                f"environment. Do NOT freeze the subject just because the "
                f"camera is moving. The subject is alive and active while "
                f"the camera performs {tag_str}.\n"
                f"═══ END DIRECTIVE ═══"
            )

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
            merged_prompt = f"{tag_str}\n\n{merged_prompt}"
            merged_prompt += (
                f"\n\n═══ FINAL STYLE DIRECTIVE (HIGHEST PRIORITY) ═══\n"
                f"Visual style: {tag_str} — {desc}\n"
                f"You MUST use this visual style for the ENTIRE clip. "
                f"State it explicitly in the first sentence and "
                f"maintain it consistently.{style_reference_guard(preset_system_prompt, system_prompt)}\n"
                f"═══ END DIRECTIVE ═══"
            )

        self._load_model(model_name, device)
        enhanced = self._invoke_llama(
            system_prompt=system_prompt,
            user_prompt=merged_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        if english_output:
            translated = self._invoke_llama(
                system_prompt=(
                    PROMPT_CONFIG.get("translation_prompt")
                    or "Return a single English paragraph (150-300 words). No prefixes, bullets, JSON, or </think>. "
                    "Cover subject, environment, lighting, camera settings, composition, color/texture, and style. Output only the prompt."
                ),
                user_prompt=enhanced,
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.95,
                repetition_penalty=1.05,
                seed=seed + 1,
            )
            final = clean_model_output(translated, OutputCleanConfig(mode="prompt")) or translated.strip()
        else:
            final = clean_model_output(enhanced, OutputCleanConfig(mode="prompt")) or enhanced.strip()
        if found_style_tag:
            final = re.sub(rf"^\[{re.escape(found_style_tag)}\]\s*", "", final, count=1, flags=re.IGNORECASE).strip()

        # Cache the generated text
        PROMPT_CACHE[cache_key] = {
            "text": final,
            "timestamp": None,  # GGUF PromptEnhancer doesn't have CUDA events
            "model": model_name,
            "preset": preset_system_prompt,
            "seed": seed,
            "image_hash": None,  # PromptEnhancer doesn't use images
            "video_hash": None   # PromptEnhancer doesn't use videos
        }
        save_prompt_cache()  # Save cache to file
        
        print(f"[QwenVL PromptEnhancer GGUF] Cached new prompt for seed {seed}: {cache_key[:8]}...")
        
        try:
            # Save the generated prompt for future bypass mode
            LAST_SAVED_PROMPT = final
            print(f"[QwenVL PromptEnhancer GGUF] Saved prompt for bypass mode: {final[:50]}...")
            
            return (final,)
        finally:
            if not keep_model_loaded:
                self.clear()
                print(f"[QwenVL PromptEnhancer GGUF] keep_model_loaded=False - cleaning up model...")

    @staticmethod
    def _is_english(text):
        letters = len(re.findall(r"[A-Za-z]", text))
        tokens = len(re.findall(r"\S", text))
        return tokens > 0 and letters / tokens > 0.7

    @staticmethod
    def _strip_think(text):
        return clean_model_output(text, OutputCleanConfig(mode="prompt"))


NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_GGUF_PromptEnhancer": AILab_QwenVL_GGUF_PromptEnhancer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_GGUF_PromptEnhancer": "✍🏻 QwenVL-Mod Prompt Enhancer (GGUF)",
}
