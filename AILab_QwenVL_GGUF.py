# ComfyUI-QwenVL (GGUF)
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
import io
import inspect
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None
    print("[QwenVL] llama-cpp-python is not installed — GGUF nodes register but need a "
          "vision-capable build to run. Local install: `pip install llama-cpp-python`; "
          "for CUDA/vision wheels see github.com/1038lab/ComfyUI-QwenVL/blob/main/docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md")
from PIL import Image

# Import cache functions from main module
sys.path.append(str(Path(__file__).parent))
from AILab_QwenVL import PROMPT_CACHE, ensure_cuda_vram_headroom, get_cache_key, get_alternative_cache_key, get_image_hash, get_video_hash, save_prompt_cache, CAMERA_TAG_OPTIONS, CAMERA_TAG_TOOLTIP, CAMERA_TAG_DESCRIPTIONS, add_danbooru_guidance, camera_directive_location
from qwenvl_presets import (
    VL_PRESET_NAMES, VL_PROMPTS, VL_DURATIONS,
    DURATION_OPTIONS, DEFAULT_DURATION, resolve_vl_preset,
)

import folder_paths
from AILab_OutputCleaner import OutputCleanConfig, clean_model_output, prompt_output_guard
from chat_service import normalize_minimax_output
from wildcard_util import expand_wildcard_tokens

# Simple global variable to store last generated prompt
LAST_SAVED_PROMPT = None


def read_gguf_architecture(filepath: Path) -> str | None:
    """Read general.architecture from a GGUF file header without loading the model.

    Returns the architecture string (e.g. 'qwen3', 'qwen2vl', 'llama') or None on failure.
    """
    # GGUF value type enum
    _VTYPE_SIZE = {
        0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
    }
    _VTYPE_STRING = 8
    _VTYPE_ARRAY = 9

    def _read_string(f):
        length = struct.unpack("<Q", f.read(8))[0]
        return f.read(length).decode("utf-8", errors="replace")

    def _skip_value(f, vtype):
        if vtype in _VTYPE_SIZE:
            f.seek(_VTYPE_SIZE[vtype], 1)
        elif vtype == _VTYPE_STRING:
            length = struct.unpack("<Q", f.read(8))[0]
            f.seek(length, 1)
        elif vtype == _VTYPE_ARRAY:
            arr_type = struct.unpack("<I", f.read(4))[0]
            arr_len = struct.unpack("<Q", f.read(8))[0]
            for _ in range(arr_len):
                _skip_value(f, arr_type)
        else:
            return False  # unknown type, bail
        return True

    try:
        with open(filepath, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version not in (2, 3):
                return None
            _tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]

            for _ in range(kv_count):
                key = _read_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key == "general.architecture":
                    if vtype == _VTYPE_STRING:
                        return _read_string(f)
                    else:
                        return None
                # Skip this value and continue searching
                if not _skip_value(f, vtype):
                    return None
    except Exception:
        return None
    return None


NODE_DIR = Path(__file__).parent
CONFIG_PATH = NODE_DIR / "hf_models.json"
SYSTEM_PROMPTS_PATH = NODE_DIR / "AILab_System_Prompts.json"
GGUF_CONFIG_PATH = NODE_DIR / "gguf_models.json"


def _load_prompt_config():
    preset_prompts = list(VL_PRESET_NAMES) or ["IMG › Detailed"]
    system_prompts: dict[str, str] = dict(VL_PROMPTS)

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        preset_prompts = data.get("_preset_prompts") or preset_prompts
        system_prompts.update(data.get("_system_prompts") or {})
    except Exception as exc:
        print(f"[QwenVL] Config load failed: {exc}")

    try:
        with open(SYSTEM_PROMPTS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        qwenvl_prompts = data.get("qwenvl") or {}
        preset_override = data.get("_preset_prompts") or []
        if isinstance(qwenvl_prompts, dict) and qwenvl_prompts:
            system_prompts.update(qwenvl_prompts)
        if isinstance(preset_override, list) and preset_override:
            preset_prompts = preset_override
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[QwenVL] System prompts load failed: {exc}")

    return preset_prompts, system_prompts


PRESET_PROMPTS, SYSTEM_PROMPTS = _load_prompt_config()


@dataclass(frozen=True)
class GGUFVLResolved:
    display_name: str
    repo_id: str | None
    alt_repo_ids: list[str]
    author: str | None
    repo_dirname: str
    model_filename: str
    mmproj_filename: str | None
    context_length: int
    image_max_tokens: int
    n_batch: int
    gpu_layers: int
    top_k: int
    pool_size: int


def _resolve_base_dir(base_dir_value: str) -> Path:
    base_dir = Path(base_dir_value)
    if base_dir.is_absolute():
        return base_dir
    return Path(folder_paths.models_dir) / base_dir


def _safe_dirname(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return "unknown"
    return "".join(ch for ch in value if ch.isalnum() or ch in "._- ").strip() or "unknown"


def find_in_llm_paths(filename: str, author: str = "", repo_dirname: str = "") -> Path | None:
    """Search ComfyUI's registered LLM folder paths for an existing GGUF file.

    Honours alternate paths declared via extra_model_paths.yaml so catalog entries
    whose default location is empty can still be located on a secondary drive.
    """
    bare = Path(filename).name
    try:
        if "LLM" not in folder_paths.folder_names_and_paths:
            return None
        llm_roots = folder_paths.get_folder_paths("LLM")
    except Exception:
        return None

    author_dir = _safe_dirname(author) if author else ""
    repo_dir = _safe_dirname(repo_dirname) if repo_dirname else ""

    for llm_root in llm_roots:
        root = Path(llm_root)
        candidates: list[Path] = []
        if author_dir and author_dir != "unknown" and repo_dir:
            candidates.append(root / "GGUF" / author_dir / repo_dir / bare)
            candidates.append(root / author_dir / repo_dir / bare)
        if repo_dir:
            candidates.append(root / "GGUF" / repo_dir / bare)
            candidates.append(root / repo_dir / bare)
        candidates.append(root / "GGUF" / bare)
        candidates.append(root / bare)
        for c in candidates:
            if c.exists():
                return c

    for llm_root in llm_roots:
        try:
            matches = list(Path(llm_root).rglob(bare))
            if matches:
                return matches[0]
        except Exception:
            continue

    return None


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


def _scan_local_gguf_models(base_dir: Path, existing_filenames: set[str]) -> dict[str, dict]:
    """Scan the GGUF base directory for locally available .gguf files not already in the JSON catalog."""
    local_models: dict[str, dict] = {}
    if not base_dir.exists() or not base_dir.is_dir():
        return local_models

    # Walk all subdirectories and collect .gguf files grouped by parent directory
    dirs_with_gguf: dict[Path, list[Path]] = {}
    try:
        for gguf_file in base_dir.rglob("*.gguf"):
            if gguf_file.is_file():
                parent = gguf_file.parent
                dirs_with_gguf.setdefault(parent, []).append(gguf_file)
    except PermissionError:
        pass

    for dir_path, gguf_files in dirs_with_gguf.items():
        # Separate mmproj files from model files
        mmproj_files = [f for f in gguf_files if "mmproj" in f.name.lower()]
        model_files = [f for f in gguf_files if "mmproj" not in f.name.lower()]

        # Vision-only node: skip directories without a paired mmproj
        if not mmproj_files:
            continue

        mmproj_path = mmproj_files[0]

        for model_file in model_files:
            # Skip if this filename is already in the JSON catalog
            if model_file.name in existing_filenames:
                continue

            display = f"[local] {model_file.name}"
            local_models[display] = {
                "filename": str(model_file),
                "mmproj_filename": str(mmproj_path),
                "is_local": True,
                "repo_id": None,
                "alt_repo_ids": [],
                "author": None,
                "repo_dirname": dir_path.name,
                "context_length": 32768,
                "image_max_tokens": 4096,
                "n_batch": 512,
                "gpu_layers": -1,
                "top_k": 20,
                "pool_size": 4194304,
            }

    if local_models:
        print(f"[QwenVL] Discovered {len(local_models)} local GGUF model(s) on disk")

    return local_models


def _load_gguf_vl_catalog():
    data = {}
    if GGUF_CONFIG_PATH.exists():
        try:
            with open(GGUF_CONFIG_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh) or {}
        except Exception as exc:
            print(f"[QwenVL] gguf_models.json load failed: {exc}")

    base_dir = data.get("base_dir") or "LLM/GGUF"

    flattened: dict[str, dict] = {}

    repos = data.get("qwenVL_model") or data.get("vl_repos") or data.get("repos") or {}
    seen_display_names: set[str] = set()
    for repo_key, repo in repos.items():
        if not isinstance(repo, dict):
            continue
        author = repo.get("author") or repo.get("publisher")
        repo_name = repo.get("repo_name") or repo.get("repo_name_override") or repo_key
        repo_id = repo.get("repo_id") or (f"{author}/{repo_name}" if author and repo_name else None)
        alt_repo_ids = repo.get("alt_repo_ids") or []

        defaults = repo.get("defaults") or {}
        mmproj_file = repo.get("mmproj_file")
        model_files = repo.get("model_files") or []

        # Vision-only node: skip catalog repos without an mmproj projector
        if not mmproj_file:
            continue

        for model_file in model_files:
            display = Path(model_file).name
            if display in seen_display_names:
                display = f"{display} ({repo_key})"
            seen_display_names.add(display)
            flattened[display] = {
                **defaults,
                "author": author,
                "repo_dirname": repo_name,
                "repo_id": repo_id,
                "alt_repo_ids": alt_repo_ids,
                "filename": model_file,
                "mmproj_filename": mmproj_file,
            }

    legacy_models = data.get("models") or {}
    for name, entry in legacy_models.items():
        if isinstance(entry, dict):
            flattened[name] = entry

    # Scan filesystem for locally available models not in JSON config
    # Collect all directories to scan: the configured base_dir + any extra LLM paths from ComfyUI
    existing_filenames = {Path(e.get("filename", "")).name for e in flattened.values() if e.get("filename")}
    scan_dirs: list[Path] = [_resolve_base_dir(base_dir)]
    try:
        if "LLM" in folder_paths.folder_names_and_paths:
            for llm_path in folder_paths.get_folder_paths("LLM"):
                gguf_dir = Path(llm_path) / "GGUF"
                if gguf_dir not in scan_dirs:
                    scan_dirs.append(gguf_dir)
                # Also scan the LLM path itself (users may put GGUFs directly there)
                llm_p = Path(llm_path)
                if llm_p not in scan_dirs:
                    scan_dirs.append(llm_p)
    except Exception:
        pass
    for scan_dir in scan_dirs:
        local_models = _scan_local_gguf_models(scan_dir, existing_filenames)
        flattened.update(local_models)
        # Update existing_filenames so we don't add duplicates across directories
        existing_filenames.update(Path(e.get("filename", "")).name for e in local_models.values() if e.get("filename"))

    return {"base_dir": base_dir, "models": flattened}


GGUF_VL_CATALOG = _load_gguf_vl_catalog()


def _filter_kwargs_for_callable(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
    except Exception:
        return dict(kwargs)

    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return dict(kwargs)

    allowed: set[str] = set()
    for p in params:
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            allowed.add(p.name)
    return {k: v for k, v in kwargs.items() if k in allowed}


def _tensor_to_base64_png(tensor) -> str | None:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        tensor = tensor[0]
    array = (tensor * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    if array.ndim == 2:
        pil_img = Image.fromarray(array, mode="L")
    elif array.shape[-1] == 4:
        pil_img = Image.fromarray(array, mode="RGBA")
    else:
        pil_img = Image.fromarray(array[..., :3], mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _sample_video_frames(video, frame_count: int):
    if video is None:
        return []
    if video.ndim != 4:
        return [video]
    total = int(video.shape[0])
    frame_count = max(int(frame_count), 1)
    if total <= frame_count:
        return [video[i] for i in range(total)]
    idx = np.linspace(0, total - 1, frame_count, dtype=int)
    return [video[i] for i in idx]


def _pick_device(device_choice: str) -> str:
    if device_choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device_choice.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    if device_choice == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _download_single_file(repo_ids: list[str], filename: str, target_path: Path):
    if target_path.exists():
        print(f"[QwenVL] Using cached file: {target_path}")
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)

    last_exc: Exception | None = None
    for repo_id in repo_ids:
        print(f"[QwenVL] Downloading {filename} from {repo_id} -> {target_path}")
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                local_dir=str(target_path.parent),
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.exists() and downloaded_path.resolve() != target_path.resolve():
                downloaded_path.replace(target_path)
            if target_path.exists():
                print(f"[QwenVL] Download complete: {target_path}")
            break
        except Exception as exc:
            last_exc = exc
            print(f"[QwenVL] hf_hub_download failed from {repo_id}: {exc}")
    else:
        raise FileNotFoundError(f"[QwenVL] Download failed for {filename}: {last_exc}")

    if not target_path.exists():
        raise FileNotFoundError(f"[QwenVL] File not found after download: {target_path}")


def _resolve_model_entry(model_name: str) -> GGUFVLResolved:
    all_models = GGUF_VL_CATALOG.get("models") or {}
    entry = all_models.get(model_name) or {}
    if not entry:
        wanted = _model_name_to_filename_candidates(model_name)
        for candidate in all_models.values():
            filename = candidate.get("filename")
            if filename and Path(filename).name in wanted:
                entry = candidate
                break

    repo_id = entry.get("repo_id")
    alt_repo_ids = entry.get("alt_repo_ids") or []

    author = entry.get("author") or entry.get("publisher")
    repo_dirname = entry.get("repo_dirname") or (repo_id.split("/")[-1] if isinstance(repo_id, str) and "/" in repo_id else model_name)

    model_filename = entry.get("filename")
    mmproj_filename = entry.get("mmproj_filename")

    if not model_filename:
        raise ValueError(f"[QwenVL] gguf_vl_models.json entry missing 'filename' for: {model_name}")

    def _int(name: str, default: int) -> int:
        value = entry.get(name, default)
        try:
            return int(value)
        except Exception:
            return default

    return GGUFVLResolved(
        display_name=model_name,
        repo_id=repo_id,
        alt_repo_ids=[str(x) for x in alt_repo_ids if x],
        author=str(author) if author else None,
        repo_dirname=_safe_dirname(str(repo_dirname)),
        model_filename=str(model_filename),
        mmproj_filename=str(mmproj_filename) if mmproj_filename else None,
        context_length=_int("context_length", 32768),
        image_max_tokens=_int("image_max_tokens", 4096),
        n_batch=_int("n_batch", 512),
        gpu_layers=_int("gpu_layers", -1),
        top_k=_int("top_k", 20),
        pool_size=_int("pool_size", 4194304),
    )


class QwenVLGGUFBase:
    def __init__(self):
        self.llm = None
        self.chat_handler = None
        self.current_signature = None

    def clear(self):
        print(f"[QwenVL GGUF DEBUG] Starting VRAM cleanup...")

        # Force cleanup of chat handler first
        if self.chat_handler is not None:
            try:
                # Try to explicitly close the chat handler if it has a close method
                if hasattr(self.chat_handler, 'close'):
                    self.chat_handler.close()
                elif hasattr(self.chat_handler, '__del__'):
                    self.chat_handler.__del__()
            except Exception as e:
                print(f"[QwenVL GGUF DEBUG] Error closing chat_handler: {e}")
            finally:
                self.chat_handler = None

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
                print(f"[QwenVL GGUF DEBUG] Error closing LLM: {e}")
            finally:
                self.llm = None

        # Clear signature
        self.current_signature = None

        # Aggressive garbage collection
        gc.collect()

        # Force CUDA cache cleanup multiple times
        if torch.cuda.is_available():
            print(f"[QwenVL GGUF DEBUG] Clearing CUDA cache...")
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            torch.cuda.synchronize()
            # Additional cleanup
            torch.cuda.empty_cache()

        print(f"[QwenVL GGUF DEBUG] VRAM cleanup completed")

    def _load_backend(self):
        try:
            from llama_cpp import Llama  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "[QwenVL] llama_cpp is not available. Install the GGUF vision dependency first. See github.com/abetlen/llama-cpp-python"
            ) from exc

    def _load_model(
        self,
        model_name: str,
        device: str,
        ctx: int | None,
        n_batch: int | None,
        gpu_layers: int | None,
        image_max_tokens: int | None,
        top_k: int | None,
        pool_size: int | None,
    ):
        self._load_backend()

        resolved = _resolve_model_entry(model_name)

        # Local models store absolute paths — use them directly, skip download logic
        if Path(resolved.model_filename).is_absolute():
            model_path = Path(resolved.model_filename)
            mmproj_path = Path(resolved.mmproj_filename) if resolved.mmproj_filename else None
            if not model_path.exists():
                raise FileNotFoundError(f"[QwenVL] Local GGUF model not found: {model_path}")
            if mmproj_path is not None and not mmproj_path.exists():
                raise FileNotFoundError(f"[QwenVL] Local mmproj not found: {mmproj_path}")
        else:
            base_dir = _resolve_base_dir(GGUF_VL_CATALOG.get("base_dir") or "llm/GGUF")

            author_dir = _safe_dirname(resolved.author or "")
            repo_dir = _safe_dirname(resolved.repo_dirname)
            target_dir = base_dir / author_dir / repo_dir

            model_path = target_dir / Path(resolved.model_filename).name
            mmproj_path = target_dir / Path(resolved.mmproj_filename).name if resolved.mmproj_filename else None

            repo_ids: list[str] = []
            if resolved.repo_id:
                repo_ids.append(resolved.repo_id)
            repo_ids.extend(resolved.alt_repo_ids)

            if not model_path.exists():
                found = find_in_llm_paths(resolved.model_filename, resolved.author or "", resolved.repo_dirname or "")
                if found is not None:
                    print(f"[QwenVL] Using model from alternate LLM path: {found}")
                    model_path = found
                else:
                    if not repo_ids:
                        raise FileNotFoundError(f"[QwenVL] GGUF model not found locally and no repo_id provided: {model_path}")
                    _download_single_file(repo_ids, resolved.model_filename, model_path)

            if mmproj_path is not None and not mmproj_path.exists():
                found_mm = find_in_llm_paths(resolved.mmproj_filename, resolved.author or "", resolved.repo_dirname or "")
                if found_mm is not None and found_mm.parent == model_path.parent:
                    print(f"[QwenVL] Using mmproj from alternate LLM path: {found_mm}")
                    mmproj_path = found_mm
                else:
                    if not repo_ids:
                        raise FileNotFoundError(f"[QwenVL] mmproj not found locally and no repo_id provided: {mmproj_path}")
                    _download_single_file(repo_ids, resolved.mmproj_filename, mmproj_path)

        device_kind = _pick_device(device)

        n_ctx = int(ctx) if ctx is not None else resolved.context_length
        n_batch_val = int(n_batch) if n_batch is not None else resolved.n_batch
        top_k_val = int(top_k) if top_k is not None else resolved.top_k
        pool_size_val = int(pool_size) if pool_size is not None else resolved.pool_size

        if device_kind == "cuda":
            n_gpu_layers = int(gpu_layers) if gpu_layers is not None else resolved.gpu_layers
        else:
            n_gpu_layers = 0

        img_max = int(image_max_tokens) if image_max_tokens is not None else resolved.image_max_tokens

        has_mmproj = mmproj_path is not None and mmproj_path.exists()

        signature = (
            str(model_path),
            str(mmproj_path) if has_mmproj else "",
            n_ctx,
            n_gpu_layers,
            n_batch_val,
            device_kind,
            img_max,
            top_k_val,
            pool_size_val,
        )
        if self.llm is not None and self.current_signature == signature:
            ensure_cuda_vram_headroom("QwenVL GGUF", min_free_gb=1.0, min_free_ratio=0.08)
            return

        # Force aggressive cleanup before loading new model (especially for same model conflicts)
        print(f"[QwenVL GGUF DEBUG] Forcing cleanup before model loading...")
        self.clear()

        # Additional wait for CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            time.sleep(0.1)  # Brief pause for cleanup to complete

        from llama_cpp import Llama

        self.chat_handler = None
        if has_mmproj:
            handler_cls = None
            try:
                from llama_cpp.llama_chat_format import Qwen3VLChatHandler

                handler_cls = Qwen3VLChatHandler
            except ImportError:
                try:
                    from llama_cpp.llama_chat_format import Qwen25VLChatHandler

                    handler_cls = Qwen25VLChatHandler
                except ImportError:
                    raise RuntimeError(
                        "[QwenVL] Missing Qwen VL chat handler in llama_cpp. Install the correct fork/wheel. See github.com/abetlen/llama-cpp-python"
                    )

            mmproj_kwargs = {
                "clip_model_path": str(mmproj_path),
                "image_max_tokens": img_max,
                "force_reasoning": False,
                "verbose": False,
            }
            mmproj_kwargs = _filter_kwargs_for_callable(getattr(handler_cls, "__init__", handler_cls), mmproj_kwargs)
            if "image_max_tokens" not in mmproj_kwargs:
                print(
                    "[QwenVL] Warning: installed llama_cpp chat handler does not support image_max_tokens; "
                    "image token budget will be controlled by ctx only."
                )
            self.chat_handler = handler_cls(**mmproj_kwargs)

        llm_kwargs = {
            "model_path": str(model_path),
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "n_batch": n_batch_val,
            "swa_full": True,
            "verbose": False,
            "pool_size": pool_size_val,
            "top_k": top_k_val,
        }

        # Detect Qwen3.x family from GGUF metadata instead of relying on model name
        arch = read_gguf_architecture(model_path)
        self.is_qwen35 = bool(
            (arch and "qwen3" in arch)
            or "qwen3" in model_name.lower()
        )
        if self.is_qwen35:
            print(f"[QwenVL] Qwen3 family detected (arch={arch}): Will disable thinking via /no_think + chat_template_kwargs/reasoning.")

        if has_mmproj and self.chat_handler is not None:
            llm_kwargs["chat_handler"] = self.chat_handler
            llm_kwargs["image_min_tokens"] = 1024
            llm_kwargs["image_max_tokens"] = img_max

        print(f"[QwenVL] Loading GGUF: {model_path.name} (device={device_kind}, gpu_layers={n_gpu_layers}, ctx={n_ctx})")
        if Llama is None:
            raise RuntimeError(
                "llama-cpp-python is not installed — GGUF vision cannot run. "
                "Install a vision-capable build: local `pip install llama-cpp-python`, "
                "CUDA/vision wheels: github.com/1038lab/ComfyUI-QwenVL/blob/main/docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md")
        llm_kwargs_filtered = _filter_kwargs_for_callable(getattr(Llama, "__init__", Llama), llm_kwargs)
        if has_mmproj and self.chat_handler is not None and "chat_handler" not in llm_kwargs_filtered:
            print(
                "[QwenVL] Warning: installed llama_cpp Llama() does not accept chat_handler; images will be ignored. "
                "Update llama-cpp-python to a multimodal-capable build."
            )
        if device_kind == "cuda" and n_gpu_layers == 0:
            print("[QwenVL] Warning: device=cuda selected but n_gpu_layers=0; model will run on CPU.")

        self.llm = Llama(**llm_kwargs_filtered)
        self.current_signature = signature

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        images_b64: list[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        model_name: str = "",
        enable_thinking: bool = False,
        response_format: dict | None = None,
    ) -> str:
        ensure_cuda_vram_headroom("QwenVL GGUF", min_free_gb=1.0, min_free_ratio=0.08)
        if self.llm is not None and hasattr(self.llm, "reset"):
            try:
                self.llm.reset()
            except Exception as exc:
                print(f"[QwenVL GGUF DEBUG] llama context reset skipped: {exc}")

        if images_b64:
            content = [{"type": "text", "text": user_prompt}]
            for img in images_b64:
                if not img:
                    continue
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}})
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        start = time.perf_counter()
        extra_kwargs = {}
        if getattr(self, "is_qwen35", False):
            extra_kwargs["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
            extra_kwargs["reasoning"] = bool(enable_thinking)
        if response_format is not None:
            extra_kwargs["response_format"] = response_format
        extra_kwargs = _filter_kwargs_for_callable(self.llm.create_chat_completion, extra_kwargs)
        result = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            repeat_penalty=float(repetition_penalty),
            seed=int(seed),
            stop=["<|im_end|>", "<|im_start|>"],
            **extra_kwargs
        )
        elapsed = max(time.perf_counter() - start, 1e-6)

        usage = result.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if isinstance(completion_tokens, int) and completion_tokens > 0:
            tok_s = completion_tokens / elapsed
            if isinstance(prompt_tokens, int) and prompt_tokens >= 0:
                print(
                    f"[QwenVL] Tokens: prompt={prompt_tokens}, completion={completion_tokens}, "
                    f"time={elapsed:.2f}s, speed={tok_s:.2f} tok/s"
                )
            else:
                print(f"[QwenVL] Tokens: completion={completion_tokens}, time={elapsed:.2f}s, speed={tok_s:.2f} tok/s")

        content = (result.get("choices") or [{}])[0].get("message", {}).get("content", "")
        cleaned = clean_model_output(str(content or ""), OutputCleanConfig(
            mode="text", strip_json_wrappers=response_format is None))
        return cleaned.strip()

    def run(
        self,
        model_name: str,
        preset_prompt: str,
        prompt: str,
        image,
        video,
        frame_count,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        seed,
        keep_model_loaded,
        device,
        ctx=None,
        n_batch=None,
        gpu_layers=None,
        image_max_tokens=None,
        top_k=None,
        pool_size=None,
        keep_last_prompt=False,
        camera_tag="None",
        passthrough=False,
        image2=None,
        image3=None,
        duration=DEFAULT_DURATION,
        extra_images=None,
    ):
        print(f"[QwenVL GGUF DEBUG] Starting run with seed={seed}, keep_last_prompt={keep_last_prompt}")

        global LAST_SAVED_PROMPT

        # Expand TagForge __wildcard__ tokens first — also in passthrough mode,
        # so raw tokens never reach the downstream prompt.
        prompt = expand_wildcard_tokens(prompt or "")

        # Passthrough mode: skip model loading entirely, return prompt as-is.
        if passthrough:
            print(f"[QwenVL GGUF] Passthrough mode ON — skipping model load, returning prompt directly ({len(prompt or '')} chars)")
            return (prompt or "",)

        # Simple keep last prompt logic
        if keep_last_prompt:
            print(f"[QwenVL GGUF] Keep last prompt enabled - using last saved prompt")
            if LAST_SAVED_PROMPT:
                print(f"[QwenVL GGUF] Using last prompt: {LAST_SAVED_PROMPT[:50]}...")
                return (LAST_SAVED_PROMPT,)
            else:
                print(f"[QwenVL GGUF] No previous prompt found, returning empty")
                return ("",)

        # Always generate when keep last prompt is disabled
        print(f"[QwenVL GGUF] Keep last prompt disabled - generating new prompt")

        # Resolve preset aliases (legacy dropdown names) and the duration
        # widget to a flat prompt key like "MiniMax › NSFW (10s)".
        preset_prompt, preset_key = resolve_vl_preset(preset_prompt, duration)
        prompt_template = SYSTEM_PROMPTS.get(preset_key, preset_key)

        # Generate cache key with all inputs including seed
        image_hash = get_image_hash(image)
        image2_hash = get_image_hash(image2)
        image3_hash = get_image_hash(image3)
        extra_hashes = [get_image_hash(t) for t in (extra_images or [])]
        video_hash = get_video_hash(video)
        # Combine image2/image3/extra and video hashes for backward-compatible cache key
        combined_hash = "/".join(h or "" for h in [image2_hash, image3_hash, *extra_hashes, video_hash]) if any([image2_hash, image3_hash, *extra_hashes, video_hash]) else None
        cache_key = get_cache_key(model_name, preset_key, prompt, image_hash, combined_hash, int(seed))

        # TEMPORARILY DISABLED CACHE FOR DEBUGGING
        # Check cache first (only for random mode)
        # if cache_key in PROMPT_CACHE:
        #     cached_text = PROMPT_CACHE[cache_key].get("text", "")
        #     if cached_text:
        #         print(f"[QwenVL GGUF] Using cached prompt for seed {seed}: {cache_key[:8]}...")
        #         return cached_text.strip()

        print(f"[QwenVL GGUF DEBUG] Cache disabled - proceeding with generation")

        prompt_template = add_danbooru_guidance(prompt_template, preset_prompt)
        # User content stays separate from the preset template: the template
        # rides in the system message, the request in the user message.
        full_prompt = prompt.strip() or "Describe a scene vividly."

        # ── Camera tag injection (same logic as AILab_QwenVL) ─────────────
        CAMERA_TAGS = list(CAMERA_TAG_DESCRIPTIONS.keys())
        found_cam_tag = None
        if camera_tag and camera_tag.strip() and camera_tag.strip().upper() != "NONE":
            tag_clean = camera_tag.strip().upper().strip("[]")
            if tag_clean in CAMERA_TAGS:
                found_cam_tag = tag_clean
        if not found_cam_tag and prompt and prompt.strip():
            upper = prompt.upper()
            for tag in CAMERA_TAGS:
                if f"[{tag}]" in upper:
                    found_cam_tag = tag
                    break
        if found_cam_tag:
            desc = CAMERA_TAG_DESCRIPTIONS.get(found_cam_tag, "")
            tag_str = f"[{found_cam_tag}]"
            prefix = f"{tag_str}\n\n"
            reminder = (
                f"\n\n═══ FINAL CAMERA DIRECTIVE (HIGHEST PRIORITY) ═══\n"
                f"Camera: {tag_str} — {desc}\n"
                f"You MUST use this camera movement and NO other. "
                f"{camera_directive_location(preset_prompt, full_prompt)}\n"
                f"IMPORTANT: the camera tag controls ONLY the camera. "
                f"The subject MUST still have natural, lively action and "
                f"movement throughout the clip — breathing, gestures, "
                f"expression changes, body motion, interaction with the "
                f"environment. Do NOT freeze the subject just because the "
                f"camera is moving. The subject is alive and active while "
                f"the camera performs {tag_str}.\n"
                f"═══ END DIRECTIVE ═══"
            )
            full_prompt = prefix + full_prompt + reminder

        print(f"[QwenVL GGUF DEBUG] Final prompt: {full_prompt[:100]}...")

        images_b64: list[str] = []
        if image is not None:
            print(f"[QwenVL GGUF DEBUG] Processing image...")
            print(f"[QwenVL GGUF DEBUG] Image shape before processing: {image.shape}")

            if len(image.shape) == 4:  # [batch, height, width, channels]
                print(f"[QwenVL GGUF DEBUG] Detected batch image with shape: {image.shape}")
                frame_img = image[0]
                if image.shape[0] > 1:
                    print(f"[QwenVL GGUF DEBUG] IMAGE input contains {image.shape[0]} items; using the first item only. Use the video input for multi-frame analysis.")
                print(f"[QwenVL GGUF DEBUG] Single image from batch, shape: {frame_img.shape}")
                img = _tensor_to_base64_png(frame_img)
                if img:
                        images_b64.append(img)
            else:
                # Regular single image [height, width, channels]
                print(f"[QwenVL GGUF DEBUG] Regular single image, shape: {image.shape}")
                img = _tensor_to_base64_png(image)
                if img:
                    images_b64.append(img)
        if image2 is not None:
            frame_img = image2[0] if len(image2.shape) == 4 else image2
            img = _tensor_to_base64_png(frame_img)
            if img:
                images_b64.append(img)
        if image3 is not None:
            frame_img = image3[0] if len(image3.shape) == 4 else image3
            img = _tensor_to_base64_png(frame_img)
            if img:
                images_b64.append(img)
        for img_tensor in (extra_images or []):
            frame_img = img_tensor[0] if len(img_tensor.shape) == 4 else img_tensor
            img = _tensor_to_base64_png(frame_img)
            if img:
                images_b64.append(img)
        if video is not None:
            for frame in _sample_video_frames(video, int(frame_count)):
                img = _tensor_to_base64_png(frame)
                if img:
                    images_b64.append(img)

        print(f"[QwenVL GGUF DEBUG] Images processed: {len(images_b64)} images/videos")

        # Debug video/image info
        if video is not None:
            print(f"[QwenVL GGUF DEBUG] Video shape: {video.shape}")
            print(f"[QwenVL GGUF DEBUG] Frame count requested: {frame_count}")
        if image is not None:
            print(f"[QwenVL GGUF DEBUG] Image shape: {image.shape}")

        # Debug VRAM before model loading
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated()
            total = torch.cuda.get_device_properties(0).total_memory
            print(f"[QwenVL GGUF DEBUG] VRAM before loading: {allocated/1024**3:.2f}GB / {total/1024**3:.2f}GB")

        try:
            print(f"[QwenVL GGUF DEBUG] Loading model...")
            self._load_model(
                model_name=model_name,
                device=device,
                ctx=ctx,
                n_batch=n_batch,
                gpu_layers=gpu_layers,
                image_max_tokens=image_max_tokens,
                top_k=top_k,
                pool_size=pool_size,
            )
            print(f"[QwenVL GGUF DEBUG] Model loaded successfully")
            if images_b64 and self.chat_handler is None:
                print("[QwenVL] Warning: images provided but this model entry has no mmproj_file; images will be ignored")
            print(f"[QwenVL GGUF DEBUG] Starting generation...")
            # Prepend /no_think for Qwen3.5 models (enable_thinking is deprecated in recent llama.cpp)
            effective_prompt = ("/no_think\n" + full_prompt) if getattr(self, "is_qwen35", False) else full_prompt
            # The preset template is the INSTRUCTION: it belongs in the system
            # message, with the user's request as the user message. Putting it
            # after the user text made imperative prompts echo back unchanged.
            guard = "" if "H3-Image" in preset_prompt else f"\n\n{prompt_output_guard()}"
            text = self._invoke(
                system_prompt=f"{prompt_template}{guard}",
                user_prompt=effective_prompt,
                images_b64=images_b64 if self.chat_handler is not None else [],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                model_name=model_name,
            )

            text = normalize_minimax_output(text, preset_prompt, has_image=image is not None, duration=duration)

            print(f"[QwenVL GGUF DEBUG] Generation completed. Text length: {len(text) if text else 0}")
            print(f"[QwenVL GGUF DEBUG] Generated text: {text[:100] if text else 'EMPTY'}...")

            # Cache the generated text
            PROMPT_CACHE[cache_key] = {
                "text": text,
                "timestamp": None,  # GGUF doesn't have CUDA events
                "model": model_name,
                "preset": preset_prompt,
                "seed": int(seed),
                "image_hash": image_hash,
                "image2_hash": image2_hash,
                "image3_hash": image3_hash,
                "video_hash": video_hash
            }
            save_prompt_cache()  # Save cache to file

            print(f"[QwenVL GGUF] Cached new prompt for seed {seed}: {cache_key[:8]}...")

            print(f"[QwenVL GGUF DEBUG] Returning tuple with text...")

            # Save the generated prompt for future bypass mode
            LAST_SAVED_PROMPT = text
            print(f"[QwenVL GGUF] Saved prompt for bypass mode: {text[:50]}...")

            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


class AILab_QwenVL_GGUF(QwenVLGGUFBase):
    @classmethod
    def INPUT_TYPES(cls):
        all_models = GGUF_VL_CATALOG.get("models") or {}
        model_keys = sorted([key for key, entry in all_models.items() if (entry or {}).get("mmproj_filename")]) or ["(no GGUF VL models found)"]
        default_model = model_keys[0]

        prompts = PRESET_PROMPTS or ["IMG › Detailed"]
        preferred_prompt = "IMG › Detailed"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        return {
            "required": {
                "model_name": (model_keys, {"default": default_model}),
                "preset_prompt": (prompts, {"default": default_prompt}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Additional user input that gets combined with the preset template. Leave empty to use only the template."}),
                "max_tokens": ("INT", {"default": 8192, "min": 64, "max": 8192}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt directly. Use when the chat already generated the final prompt — saves VRAM and inference time."}),
                            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "First reference image (single image). For R2VA this is Picture 1."}),
                "image2": ("IMAGE", {"tooltip": "Second reference image (single image). For R2VA this is Picture 2."}),
                "image3": ("IMAGE", {"tooltip": "Third reference image (single image). For R2VA this is Picture 3."}),
                "video": ("IMAGE", {"tooltip": "Video frames input. Use frame_count to control how many frames are sampled."}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware presets (MiniMax/LTX/Wan). Ignored by image presets."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("PROMPT",)
    FUNCTION = "process"
    CATEGORY = "⚒️ QwenVL-Mod"
    DEPRECATED = True
    DEV_ONLY = True

    def process(
        self,
        model_name,
        preset_prompt,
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
        duration=DEFAULT_DURATION,
    ):
        return self.run(
            model_name=model_name,
            preset_prompt=preset_prompt,
            prompt=prompt,
            image=image,
            image2=image2,
            image3=image3,
            video=video,
            frame_count=16,
            duration=duration,
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.0,
            seed=seed,
            keep_model_loaded=keep_model_loaded,
            device="auto",
            ctx=None,
            n_batch=None,
            gpu_layers=None,
            image_max_tokens=None,
            top_k=None,
            pool_size=None,
            keep_last_prompt=keep_last_prompt,
            passthrough=passthrough,
        )


class AILab_QwenVL_GGUF_Advanced(QwenVLGGUFBase):
    @classmethod
    def INPUT_TYPES(cls):
        all_models = GGUF_VL_CATALOG.get("models") or {}
        model_keys = sorted([key for key, entry in all_models.items() if (entry or {}).get("mmproj_filename")]) or ["(no GGUF VL models found)"]
        default_model = model_keys[0]

        prompts = PRESET_PROMPTS or ["IMG › Detailed"]
        preferred_prompt = "IMG › Detailed"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        num_gpus = torch.cuda.device_count()
        gpu_list = [f"cuda:{i}" for i in range(num_gpus)]
        device_options = ["auto", "cpu", "mps"] + gpu_list

        return {
            "required": {
                "model_name": (model_keys, {"default": default_model}),
                "device": (device_options, {"default": "auto"}),
                "preset_prompt": (prompts, {"default": default_prompt}),
                "camera_tag": (CAMERA_TAG_OPTIONS, {"default": "None", "tooltip": CAMERA_TAG_TOOLTIP}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Additional user input that gets combined with the preset template. Leave empty to use only the template."}),
                "max_tokens": ("INT", {"default": 8192, "min": 64, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64}),
                "ctx": ("INT", {"default": 32768, "min": 1024, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 512, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200}),
                "image_max_tokens": ("INT", {"default": 4096, "min": 256, "max": 1024000, "step": 256}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 32768}),
                "pool_size": ("INT", {"default": 4194304, "min": 1048576, "max": 10485760, "step": 524288}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": "Keep the last generated prompt instead of creating a new one"}),
                "passthrough": ("BOOLEAN", {"default": False, "tooltip": "Skip Qwen model loading and return prompt directly. Use when the chat already generated the final prompt — saves VRAM and inference time."}),
                            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "First reference image (single image). For R2VA this is Picture 1."}),
                "image2": ("IMAGE", {"tooltip": "Second reference image (single image). For R2VA this is Picture 2."}),
                "image3": ("IMAGE", {"tooltip": "Third reference image (single image). For R2VA this is Picture 3."}),
                "video": ("IMAGE", {"tooltip": "Video frames input. Use frame_count to control how many frames are sampled."}),
                "duration": (DURATION_OPTIONS, {"default": DEFAULT_DURATION, "tooltip": "Clip length for duration-aware presets (MiniMax/LTX/Wan). Ignored by image presets."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("PROMPT",)
    FUNCTION = "process"
    CATEGORY = "⚒️ QwenVL-Mod"
    DEPRECATED = True
    DEV_ONLY = True

    def process(
        self,
        model_name,
        device,
        preset_prompt,
        camera_tag,
        prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        frame_count,
        ctx,
        n_batch,
        gpu_layers,
        image_max_tokens,
        top_k,
        pool_size,
        keep_model_loaded,
        seed,
        keep_last_prompt,
        passthrough=False,
        image=None,
        image2=None,
        image3=None,
        video=None,
        duration=DEFAULT_DURATION,
        extra_images=None,
    ):
        return self.run(
            model_name=model_name,
            preset_prompt=preset_prompt,
            prompt=prompt,
            image=image,
            image2=image2,
            image3=image3,
            video=video,
            frame_count=frame_count,
            duration=duration,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            keep_model_loaded=keep_model_loaded,
            device=device,
            ctx=ctx,
            n_batch=n_batch,
            gpu_layers=gpu_layers,
            image_max_tokens=image_max_tokens,
            top_k=top_k,
            pool_size=pool_size,
            keep_last_prompt=keep_last_prompt,
            camera_tag=camera_tag,
            passthrough=passthrough,
            extra_images=extra_images,
        )


NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_GGUF": AILab_QwenVL_GGUF,
    "AILab_QwenVL_GGUF_Advanced": AILab_QwenVL_GGUF_Advanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_GGUF": "⚒️ QwenVL-Mod (GGUF)",
    "AILab_QwenVL_GGUF_Advanced": "⚒️ QwenVL-Mod Advanced (GGUF)",
}
