"""Shared TagForge wildcard expansion helper.

Finds WildcardLoader regardless of the TagForge install dir name and expands
__wildcard__ tokens. Returns the input unchanged when TagForge is absent.
"""

import re
import sys
from pathlib import Path


def _loader_from_file():
    """Locate any *tagforge* folder inside ComfyUI's custom_nodes dirs and load
    its py/wildcards.py directly — covers installs whose module name or lazy
    imports keep WildcardLoader out of sys.modules."""
    try:
        import types
        import importlib.util
        import folder_paths
        for cn_dir in folder_paths.get_folder_paths("custom_nodes"):
            base = Path(cn_dir)
            if not base.is_dir():
                continue
            for child in base.iterdir():
                if not (child.is_dir() and "tagforge" in child.name.lower()):
                    continue
                pkg_path = child / "py"
                if not (pkg_path / "wildcards.py").exists():
                    continue
                pkg_name = child.name + ".py"
                if pkg_name not in sys.modules:
                    pkg = types.ModuleType(pkg_name)
                    pkg.__path__ = [str(pkg_path)]
                    sys.modules[pkg_name] = pkg
                mod_name = pkg_name + ".wildcards"
                if mod_name not in sys.modules:
                    spec = importlib.util.spec_from_file_location(mod_name, pkg_path / "wildcards.py")
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = mod
                    spec.loader.exec_module(mod)
                loader = getattr(sys.modules[mod_name], "WildcardLoader", None)
                if loader is not None:
                    return loader
    except Exception:
        pass
    return None


def wildcard_loader():
    try:
        for mod in list(sys.modules.values()):
            mod_name = (getattr(mod, "__name__", "") or "").lower()
            if mod is not None and "tagforge" in mod_name and mod_name.endswith("wildcards") and hasattr(mod, "WildcardLoader"):
                return mod.WildcardLoader
    except Exception:
        pass
    return _loader_from_file()


def expand_wildcard_tokens(text):
    if not text or "__" not in text:
        return text
    loader = wildcard_loader()
    if loader is not None:
        try:
            expanded = loader.process(text)
            if expanded:
                if expanded != text:
                    preview = expanded if len(expanded) <= 500 else expanded[:500] + "…"
                    print(f"[QwenVL] Wildcard expanded: {preview}")
                leftover = re.findall(r"__([\w.\-+/*\\]+?)__", expanded)
                if leftover:
                    print(f"[QwenVL] Unresolved wildcards (missing file or loader): {', '.join('__' + k + '__' for k in leftover)}")
                return expanded
        except Exception:
            pass
    else:
        print("[QwenVL] Wildcards present but TagForge WildcardLoader not found — passing raw text to the model")
    return text
