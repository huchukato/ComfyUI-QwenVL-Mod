import base64
import gc
import io
import json
import re
import sys
import threading
from pathlib import Path

from PIL import Image

from qwenvl_presets import VL_ALIASES, resolve_preset, resolve_vl_preset


MAX_MESSAGES = 20
MAX_MESSAGE_CHARS = 12000
MAX_GRAPH_NODES = 200
MAX_CHAT_IMAGES = 3
MAX_VIDEO_FRAMES = 4
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_ACTIONS = {"set_widget_value", "set_node_mode", "queue_workflow"}
MINIMAX_I2VA_BINDING = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


try:
    from wildcard_util import expand_wildcard_tokens as _expand_wildcard_tokens
except Exception:
    def _expand_wildcard_tokens(text):
        return text


def _is_minimax_i2va(preset_name, has_image=False):
    name = str(preset_name or "").lower()
    return has_image and "minimax" in name and "r2va" not in name and "fl2va" not in name and "h3-image" not in name


def ensure_i2va_binding(text, preset_name, has_image=False):
    """Ensure MiniMax H3 I2VA outputs include the required reference binding
    line. FL2VA/R2VA presets use their own alignment format and are excluded."""
    if not _is_minimax_i2va(preset_name, has_image):
        return text
    if MINIMAX_I2VA_BINDING in text:
        return text
    return f"{MINIMAX_I2VA_BINDING}\n\n{text.lstrip()}"


def _fl2va_alignment_line(text, duration):
    """Synthesize the FL2VA reference-alignment header when the model dropped it."""
    seconds = None
    if duration:
        match = re.search(r"(\d+(?:\.\d+)?)", str(duration))
        if match:
            seconds = float(match.group(1))
    if seconds is None:
        marks = [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*-?\s*second mark", text)]
        if marks:
            seconds = max(marks)
    if seconds is None:
        return None
    return (
        "How the reference pictures align with the target video — "
        "Picture 1 (from [Shot 1]) aligns with the 0.00-second mark of the target video; "
        f"Picture 2 (from [Shot 1]) aligns with the {seconds:.2f}-second mark of the target video."
    )


def normalize_minimax_output(text, preset_name, has_image=False, duration=None):
    """Remove stray preface / duplicated shot blocks before the real prompt body
    and ensure the required reference alignment line is present.

    MiniMax H3 presets expect the output to start directly with the mode's
    header (I2VA binding / FL2VA alignment line / nothing for T2VA), followed
    by `integrated_multimodal_description:`, `overall_soundscape:` and
    `non_diegetic_music:`. Anything else before the first body label is noise."""
    if not preset_name or "MiniMax" not in preset_name:
        return text
    label = "integrated_multimodal_description:"
    idx = text.find(label)
    if idx < 0:
        return ensure_i2va_binding(text, preset_name, has_image)

    head, tail = text[:idx], text[idx:]
    marker = None
    if "FL2VA" in preset_name or "R2VA" in preset_name:
        marker = "reference pictures"
    elif has_image:
        marker = "For the target video"

    prefix = ""
    if _is_minimax_i2va(preset_name, has_image):
        prefix = MINIMAX_I2VA_BINDING + "\n\n"
    elif marker:
        for line in head.splitlines():
            if marker.lower() in line.lower():
                prefix = line.strip() + "\n\n"
                break
    if not prefix and "FL2VA" in preset_name:
        synthesized = _fl2va_alignment_line(text, duration)
        if synthesized:
            prefix = synthesized + "\n\n"
    return ensure_i2va_binding(prefix + tail.lstrip(), preset_name, has_image)


BASE_SYSTEM_PROMPT = """You are Qwen Workflow Assistant inside ComfyUI. Answer the user and, only when requested, control the open workflow using the supplied snapshot.
LANGUAGE: "message" and choice labels must mirror the LATEST user message language. Workflow prompt text must be English.
OUTPUT: return exactly one JSON object, no text outside it:
{"message":"reply","actions":[{"type":"set_widget_value","node_id":1,"widget":"steps","value":25},{"type":"queue_workflow"}],"choices":[{"label":"A","send":"text for A"}]}
Allowed actions: set_widget_value, set_node_mode (bypass/enable only), queue_workflow. Never invent node IDs or widget names. Never emit code, shell, filesystem, JS, or connection actions.
When asked to generate/run/queue, apply every required widget update and include queue_workflow in the same response. Never ask "execute now?" after queue_workflow. If you only set a prompt without queue_workflow, do not claim execution started.
Choices are top-level, only when truly ambiguous. Always close braces.
---
WORKFLOW TARGETS (pick the FIRST matching case for the node you are controlling):
1. MiniMax H3 video sampler (exposes unet_name + preset_prompt + passthrough):
   - If the request says "use Native", "use 10Eros Turbo", "Config A" etc., FIRST update the sampler widgets, then write only the action into the "prompt" widget.
   - Config mapping:
     * Native / Config C uses the minimax_h3_fl2va_pruned_nvfp4_convrot_int8 unet with 20 steps, res_multistep sampler, simple scheduler, shift_video 12, shift_audio 3
     * Native Turbo / Config B uses the same unet with 8 steps, euler sampler, simple scheduler, shift_video 6, shift_audio 3
     * 10Eros / Config D uses the 10Eros_Max_h3_hybrid_beta5_int8 unet with 20 steps, res_multistep sampler, simple scheduler, shift_video 12, shift_audio 3
     * 10Eros Turbo / Config A uses the same 10Eros unet with 8 steps, euler sampler, simple scheduler, shift_video 6, shift_audio 3
   - Turbo variants run with the turbo LoRA enabled; the LoRA node toggle is handled automatically, do not mention it.
   - If a different duration is requested, set the "value_1" widget to that number of seconds.
   - For the prompt: remove config words and duration. Write only a short English action description.
   - EXAMPLE: user says "generate a 5s video, use Native: rhythmic hip sway, subtle back and forth"
     You set value_1 to 5 on the sampler, select the minimax unet, set 20 steps with res_multistep, set shift_video 12 and shift_audio 3, write "rhythmic hip sway, subtle back and forth" into the prompt widget, set passthrough to false, and queue the workflow.
   - EXAMPLE: user says "use 10Eros Turbo: slow caressing on thigh, static camera"
     You select the 10Eros unet, set 8 steps with euler, set shift_video 6, write "slow caressing on thigh, static camera" into the prompt widget, set passthrough to false, and queue the workflow.
   - NEVER copy "use Native", "use 10Eros", "generate", "5s video" into the prompt widget.
   - NEVER describe the image yourself (clothes, face, room, light); the inner QwenVL model will see the image and describe it. You only provide the action.
2. Passthrough node (has passthrough but NO image pixels): write the complete final English prompt into the actual prompt widget and set passthrough=true.
3. Direct prompt: write the complete final English prompt into the generation widget. Use attached images as context when present.
When you set a text/prompt widget, repeat the new value verbatim in "message" so the user sees it.
Only write prompts into real generation widgets (prompt/custom_prompt/prompt_text). NEVER write into display nodes like ShowText, easy showAnything, or MarkdownNote."""

_LT = chr(60)
_GT = chr(62)
THINK_OPEN = _LT + "think" + _GT
THINK_CLOSE = _LT + "/think" + _GT
THINKING_INSTRUCTION = " Put your step-by-step reasoning inside " + THINK_OPEN + "..." + THINK_CLOSE + " tags, then return the JSON object after the closing " + THINK_CLOSE + " tag."
NO_THINKING_INSTRUCTION = " Do not output reasoning tags; return only the JSON object."

SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + NO_THINKING_INSTRUCTION

# ── Prompt-writing bypass ─────────────────────────────────────────────────
# "Scrivi un prompt per MMH3: <idea>" is a writing task, not a workflow command:
# under the action-JSON protocol plus the workflow snapshot the small GGUF
# models answer nothing usable. These requests skip the protocol entirely and
# get the same compact per-family spec the ForgeHub assistant uses, with the
# prompt coming back as plain text.

PROMPT_WRITE_TRIGGER = re.compile(
    r"(?:\b(?:scrivi|scrivimi|genera|generami|crea|creami|dammi|make|produce|enhance|migliora|"
    r"espandi|expand|improve|write|give\s+me)\b[^.\n]{0,30}\bprompts?\b"
    r"|\bprompts?\b\s+(?:per|for)\s+(?:un[ao]?\s+)?(?:video|mmh3|minimax|h3|ltx|wan|qwen|image|immagine)\b)",
    re.IGNORECASE,
)
_WORKFLOW_COMMAND_HINT = re.compile(
    r"\b(?:widget|nodo|node|queue|workflow|lancia|esegui|avvia|execute|run)\b", re.IGNORECASE)

PROMPT_WRITER_SYSTEM = "You are a prompt assistant for AI video generation. You answer with the requested prompt text only."

_MM3_PROMPT_SPEC = (
    "For MiniMax H3 workflows, prompts follow this structured spec — produce it verbatim when asked for a prompt:\n"
    "subject_definitions:\n"
    "<Subject N> for people/characters (use 'the woman in <Picture N>' for reference images, preserving "
    "face/hair/outfit), <Picture N> for artworks/objects that must be preserved exactly, <Environment N> for locations.\n\n"
    "summary: one paragraph describing the whole sequence.\n\n"
    "retention_analysis: one line per subject/picture/environment stating which shot it appears in and "
    "'fully_preserved' or the allowed change.\n\n"
    "detailed_description: [Shot N] blocks with precise action, camera movement and timestamps (00:00.000). "
    "Spoken dialogue goes in <d>[Language] words</d> tags, kept short for clean lip sync.\n\n"
    "overall_soundscape: diegetic sounds only (no music).\n\n"
    "non_diegetic_music: score description or N/A."
)

_PROMPT_SPECS = {
    "mmh3": _MM3_PROMPT_SPEC,
    "ltx": "For LTX workflows, write one flowing cinematic paragraph: subject and action first, then camera "
           "movement, lighting and mood. No section headers, no tags, no shot brackets.",
    "wan": "For Wan workflows, write one flowing cinematic paragraph in present tense: subject and action, "
           "camera movement, lighting and mood. No section headers, no tags.",
    "qwen_image": "For Qwen Image generation, write one descriptive paragraph: subject, composition, style, "
                  "lighting, detail. No tags, no weight syntax.",
    "video": "For generic video workflows, write a concise cinematic prompt: subject, action, camera movement, "
             "lighting, mood.",
}


def _prompt_family(text):
    lowered = (text or "").lower()
    if re.search(r"\b(?:mmh3|minimax|h3)\b", lowered):
        return "mmh3"
    if "ltx" in lowered:
        return "ltx"
    if re.search(r"\bwan\b", lowered):
        return "wan"
    if "qwen" in lowered and re.search(r"image|immagine|picture|2\.1", lowered):
        return "qwen_image"
    return "video"


def _prompt_writer_prompt(messages, family, has_images):
    history = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in messages[-8:])
    instruction = (
        "You are a prompt assistant for AI video generation. " + _PROMPT_SPECS[family]
        + "\nWrite the prompt the user asked for, in English, as plain text: no JSON, no explanations, "
          "no preamble, no quotes around it."
        + (" The attached pictures show the subjects and the place: describe them as they are." if has_images else "")
    )
    return f"{instruction}\n\nCONVERSATION:\n{history}\n\nRESPONSE:"


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    result = []
    for item in messages[-MAX_MESSAGES:]:
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            raise ValueError("invalid chat message")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > MAX_MESSAGE_CHARS:
            raise ValueError("invalid chat message content")
        result.append({"role": item["role"], "content": content.strip()})
    return result


def validate_graph(graph):
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise ValueError("invalid workflow snapshot")
    nodes = graph["nodes"]
    if len(nodes) > MAX_GRAPH_NODES:
        raise ValueError(f"workflow exceeds {MAX_GRAPH_NODES} nodes")
    result = []
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), (int, str)):
            raise ValueError("invalid workflow node")
        widgets = node.get("widgets", [])
        if not isinstance(widgets, list):
            raise ValueError("invalid workflow widgets")
        safe_widgets = []
        for widget in widgets[:100]:
            if not isinstance(widget, dict) or not isinstance(widget.get("name"), str):
                continue
            value = widget.get("value")
            if value is not None and not isinstance(value, (str, int, float, bool)):
                value = str(value)[:1000]
            options = widget.get("options") if isinstance(widget.get("options"), dict) else {}
            values = options.get("values")
            safe_widgets.append({
                "name": widget["name"][:200],
                "type": str(widget.get("type", ""))[:100],
                "value": value[:4000] if isinstance(value, str) else value,
                "options": {
                    "min": options.get("min") if isinstance(options.get("min"), (int, float)) else None,
                    "max": options.get("max") if isinstance(options.get("max"), (int, float)) else None,
                    "values": [str(item)[:500] for item in values[:200]] if isinstance(values, list) else None,
                },
            })
        safe_inputs = []
        for inp in node.get("inputs", []):
            if not isinstance(inp, dict) or not isinstance(inp.get("name"), str):
                continue
            safe_inputs.append({
                "name": inp["name"][:200],
                "type": str(inp.get("type", ""))[:100],
                "link": inp.get("link"),
            })
        result.append({
            "id": node["id"],
            "type": str(node.get("type", ""))[:200],
            "title": str(node.get("title", ""))[:200],
            "mode": node.get("mode", 0),
            "widgets": safe_widgets,
            "inputs": safe_inputs,
        })
    return {"nodes": result}


def validate_actions(actions):
    if not isinstance(actions, list):
        return []
    result = []
    for action in actions[:50]:
        if not isinstance(action, dict) or action.get("type") not in ALLOWED_ACTIONS:
            continue
        action_type = action["type"]
        if action_type == "queue_workflow":
            result.append({"type": action_type})
        elif action_type == "set_node_mode" and isinstance(action.get("node_id"), (int, str)) and action.get("mode") in {"bypass", "enable"}:
            result.append({"type": action_type, "node_id": action["node_id"], "mode": action["mode"]})
        elif action_type == "set_widget_value" and isinstance(action.get("node_id"), (int, str)) and isinstance(action.get("widget"), str) and len(action["widget"]) <= 200:
            value = action.get("value")
            if value is None or isinstance(value, (str, int, float, bool)):
                if isinstance(value, str):
                    value = _expand_wildcard_tokens(value)
                result.append({"type": action_type, "node_id": action["node_id"], "widget": action["widget"], "value": value})
    return result


def validate_choices(choices):
    if not isinstance(choices, list):
        return []
    result = []
    for item in choices[:4]:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        send = item.get("send")
        if isinstance(label, str) and isinstance(send, str) and 0 < len(label) <= 80 and 0 < len(send) <= 500:
            result.append({"label": label.strip(), "send": send.strip()})
    return result


def list_output_images(output_dir, limit=500):
    root = Path(output_dir).resolve()
    if not root.is_dir():
        return []
    images = []
    for path in root.rglob("*"):
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file() or resolved.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov"}:
                continue
            images.append((resolved.stat().st_mtime, resolved.relative_to(root).as_posix()))
        except (OSError, ValueError):
            continue
    images.sort(key=lambda item: item[0], reverse=True)
    return [f"{relative} [output]" for _, relative in images[:max(1, min(int(limit), 2000))]]


def validate_images(images, limit=MAX_CHAT_IMAGES):
    if not isinstance(images, list):
        return []
    result = []
    for item in images[:limit]:
        if not isinstance(item, str):
            continue
        try:
            data = base64.b64decode(item, validate=True)
        except (ValueError, TypeError):
            continue
        if len(data) > MAX_IMAGE_BYTES:
            continue
        result.append(data)
    return result


def _decode_images(image_data_list):
    result = []
    for data in image_data_list:
        try:
            image = Image.open(io.BytesIO(data))
            if image.mode != "RGB":
                image = image.convert("RGB")
            result.append(image)
        except Exception:
            continue
    return result


def extract_thinking(text):
    text = (text or "").strip()
    thinking = ""
    pattern = re.escape(THINK_OPEN) + r"(.*?)" + re.escape(THINK_CLOSE)
    match = re.search(pattern, text, re.DOTALL)
    if match:
        thinking = match.group(1).strip()
        text = re.sub(pattern, "", text, count=1, flags=re.DOTALL).strip()
    return thinking, text


def parse_model_response(text):
    thinking, text = extract_thinking(text)
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.insert(0, fenced.group(1))
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first:last + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            message = data.get("message", "")
            return {
                "thinking": thinking,
                "message": message if isinstance(message, str) else str(message),
                "actions": validate_actions(data.get("actions", [])),
                "choices": validate_choices(data.get("choices", [])),
                "parsed": True,
            }
    message_fallback = text or "The model returned an empty response."
    # Salvage the message field from malformed JSON (e.g. unclosed brackets).
    salvage = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if salvage:
        try:
            message_fallback = json.loads('"' + salvage.group(1) + '"')
        except (TypeError, json.JSONDecodeError):
            pass
    return {"thinking": thinking, "message": message_fallback, "actions": [], "choices": [], "parsed": False}


_COMMAND_FILLERS = {
    "a", "adesso", "ahead", "avanti", "bene", "certo", "con", "coda", "di", "favore", "gia", "già",
    "grazie", "i", "il", "in", "it", "la", "le", "lo", "now", "ok", "okay", "ora", "per", "perfetto",
    "please", "precedente", "previous", "pure", "same", "si", "sì", "stesso", "subito", "sure",
    "thanks", "the", "this", "un", "una", "va", "with", "yes",
}
_COMMAND_OBJECTS = {"generation", "generazione", "job", "prompt", "queue", "task", "video", "workflow"}
_COMMAND_VERBS = {
    "avvia", "avvialo", "avviare", "cambia", "change", "conferma", "confermo", "confirm", "crea",
    "create", "do", "edit", "esegui", "eseguilo", "eseguire", "execute", "fallo", "genera",
    "generalo", "generate", "go", "lancia", "lancialo", "launch", "metti", "mettilo", "modifica",
    "modify", "procedi", "proceed", "queue", "run", "start", "vai",
}
_CONFIRM_ONLY = {"bene", "certo", "confermo", "grazie", "ok", "okay", "perfetto", "si", "sì", "sure", "va", "yes"}
_PREFORMATTED_PROMPT_MARKERS = (
    "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music",
    "<picture", "for the target video", "[shot",
)


def _normalize_command(text):
    normalized = re.sub(r"[^\w\s]", "", (text or "").lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _is_execution_only(text):
    """True when the message is only a run/confirm command with no scene content."""
    words = _normalize_command(text).split()
    if not words or len(words) > 8:
        return False
    if all(word in _CONFIRM_ONLY for word in words):
        return True
    vocabulary = _COMMAND_FILLERS | _COMMAND_OBJECTS | _COMMAND_VERBS
    return any(word in _COMMAND_VERBS for word in words[:2]) and all(word in vocabulary for word in words)


def _is_enhancer_instruction(value):
    """True when a model-written prompt action is a usable action directive —
    not a bare confirmation and not a pre-formatted preset prompt."""
    if not isinstance(value, str) or not value.strip() or len(value) > 1500:
        return False
    lowered = value.lower()
    if any(marker in lowered for marker in _PREFORMATTED_PROMPT_MARKERS):
        return False
    return not _is_execution_only(value)


def select_workflow_intent(messages):
    intent = None
    last_user = None
    for item in messages or []:
        if item.get("role") != "user" or not isinstance(item.get("content"), str):
            continue
        content = item["content"].strip()
        if not content:
            continue
        last_user = content
        if not _is_execution_only(content):
            intent = content
    return intent if intent is not None else (last_user or "")


_CONFIG_PHRASE = re.compile(
    r"\b(?:use|using|with|in|switch(?:ing)?\s+to|usa|metti|passa\s+a)\s+"
    r"(?:the\s+)?(?:native|10\s*eros(?:-max)?|eros|turbo(?:\s*lora)?|config\s*[abc]|sol[-\s]?attn)"
    r"(?:\s+(?:mode|config|preset|model|version))?",
    re.IGNORECASE,
)
_GENERATION_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:generate|creates?|makes?|render|animate|produce|do|genera|crea|fai)\s+"
    r"(?:a\s+|an\s+|the\s+|this\s+|me\s+|one\s+|un\s+|una\s+|il\s+)?\s*"
    r"\d*\s*(?:sec(?:ond)?s?|s)?\s*"
    r"(?:second\s+|new\s+)?(?:video|clip|animation|scene)?\s*"
    r"(?:of|with|showing|where|di|con)?[:,]?\s*",
    re.IGNORECASE,
)
_DURATION_MENTION = re.compile(
    r"\b\d+\s*(?:s|sec(?:ond)?s?|secondi?)\s*(?:video|clip|animation)\b"
    r"|\b(?:video|clip|animation)\s+(?:of|di|da)\s+\d+\s*(?:s|sec(?:ond)?s?|secondi?)\b"
    r"|\b\d+s\b",
    re.IGNORECASE,
)
_LEADING_MEDIA = re.compile(
    r"^(?:(?:a|an|the|this|new|un|una|il|l)\s+)?(?:video|clip|animation|scene)\b[\s,;:.-]*",
    re.IGNORECASE,
)


_ACTION_DURATION = re.compile(r"(?:lasts?|lasting|at least|almeno|dura)\b\s*$", re.IGNORECASE)


def _clip_duration_seconds(text):
    """First duration mention that reads as a clip-length spec. Durations that
    describe the action itself ('the kiss lasts 5 seconds', 'at least 3
    seconds') are skipped so they never set the sampler's length widget."""
    if not isinstance(text, str):
        return None
    for match in re.finditer(r"\b(\d{1,2})\s*(?:sec(?:ond)?s?|s|secondi?)\b", text, re.IGNORECASE):
        if _ACTION_DURATION.search(text[max(0, match.start() - 30):match.start()]):
            continue
        return int(match.group(1))
    return None


def _clean_action_directive(text):
    """Strip routing keywords and generation meta from a directive so the
    enhancer only receives the scene action (e.g. 'use native' and
    'generate a 5s video' never reach the prompt widget). Returns an empty
    string when nothing but meta remains."""
    if not isinstance(text, str):
        return ""
    cleaned = _CONFIG_PHRASE.sub("", text).strip(" ,;:-").lstrip(".")
    cleaned = _GENERATION_PREFIX.sub("", cleaned, count=1).strip(" ,;:-").lstrip(".")
    cleaned = _GENERATION_PREFIX.sub("", cleaned, count=1).strip(" ,;:-").lstrip(".")
    cleaned = _DURATION_MENTION.sub("", cleaned)
    cleaned = re.sub(r"\s*[,;:]\s*", ", ", cleaned)
    cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).lstrip(" ,;:.-").rstrip(" ,;:-")
    cleaned = _LEADING_MEDIA.sub("", cleaned)
    cleaned = re.sub(r"^(?:(?:a|an|the)\s+)?(?:of|di|da|con|with|showing)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def _storyboard_still_from_history(messages):
    """The still prompt the chat promised in its last storyboard reply.

    The choice buttons send bare 'Generate Still N' texts; the model is supposed
    to re-emit that still's prompt as an action but sometimes just queues. The
    promised prompts are right there in the last assistant message — parse them
    instead of looping the user.
    """
    if not isinstance(messages, list):
        return None
    last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    match = re.search(r"still\s*(\d)", str(last_user), re.IGNORECASE)
    if not match:
        return None
    wanted = match.group(1)
    # the promised stills may sit in ANY earlier assistant reply (the latest one is
    # often just the short "queued" summary) — scan them all, newest first
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        blocks = re.findall(r"Still\s*(\d)\s*:\s*(.+?)(?=\nStill\s*\d\s*:|\nDirector idea:|\Z)",
                            str(message.get("content", "")), re.IGNORECASE | re.DOTALL)
        for number, text in blocks:
            if number == wanted:
                return text.strip()
    return None


STORYBOARD_SYSTEM_PROMPT = """You write storyboard still prompts for Qwen Image 2.1 from a character reference.
Output RAW text only (no JSON, no markdown headers, no code blocks), exactly this structure:

Still 1: <40-60 word prompt - wide shot, the opening moment>
Still 2: <40-60 word prompt - medium close-up, the turn/reaction>
Still 3: <40-60 word prompt - low-angle, the closing beat>
Director idea: <one dense sentence with timestamps: At 00:00 ...; at 00:04 ...; at 00:08 ... - action + light + camera per beat, 60-90 words>

Rules: ONE continuous scene, same location, light evolving across the stills (e.g. golden hour, then mixed light, then dusk), ONE clear gesture per still, shot type varying. Describe ONLY scene, action, light and camera - NEVER the character's identity traits: the attached reference image carries them. English only."""


def _storyboard_generation_result(backend, model_name, messages, images, options, graph):
    """The storyboard request handled OUTSIDE the JSON protocol.

    The GGUF model kept summarizing the three stills away ('Still 1/2/3 ready')
    no matter what the guide said — so the stills are generated as raw text by a
    dedicated recipe prompt and the chat reply is composed in code. The still
    choices then route through the normal path, where the enforcement recovers
    each still from this very message.
    """
    request = _last_user_message(messages)
    images_b64 = [base64.b64encode(data).decode("ascii") for data in images]
    if backend == "hf":
        module = sys.modules["AILab_QwenVL"]
        instance = module.QwenVLBase()
        instance.load_model(
            model_name,
            options.get("quantization", module.Quantization.Q8.value),
            options.get("attention_mode", "auto"),
            False,
            options.get("device", "auto"),
            True,
        )
        pil_images = _decode_images(images)
        text = instance.generate(
            STORYBOARD_SYSTEM_PROMPT + "\n\n" + request,
            pil_images[0] if pil_images else None,
            pil_images[1] if len(pil_images) > 1 else None,
            pil_images[2] if len(pil_images) > 2 else None,
            1,
            int(options.get("max_tokens", 2048)),
            float(options.get("temperature", 0.7)),
            float(options.get("top_p", 0.9)),
            1,
            float(options.get("repetition_penalty", 1.05)),
            model_name=model_name,
            video=None,
            enable_thinking=False,
        )
    else:
        module = sys.modules["AILab_QwenVL_GGUF"]
        instance = module.QwenVLGGUFBase()
        instance._load_model(
            model_name,
            options.get("device", "auto"),
            options.get("ctx"),
            options.get("n_batch"),
            options.get("gpu_layers"),
            options.get("image_max_tokens"),
            options.get("top_k"),
            options.get("pool_size"),
        )
        text = instance._invoke(
            STORYBOARD_SYSTEM_PROMPT,
            request,
            images_b64,
            int(options.get("max_tokens", 2048)),
            float(options.get("temperature", 0.7)),
            float(options.get("top_p", 0.9)),
            float(options.get("repetition_penalty", 1.05)),
            int(options.get("seed", 1)),
            model_name,
            enable_thinking=False,
        )
    # the workflow is prepared for the still clicks: preset + passthrough, no queue
    actions = []
    for node in graph.get("nodes", []):
        widgets = {w.get("name"): w.get("value") for w in node.get("widgets", []) if isinstance(w, dict)}
        prompt_widget = next((name for name in ("prompt", "custom_prompt", "prompt_text") if name in widgets), None)
        if prompt_widget and {"preset_prompt", "passthrough"}.issubset(widgets) and _is_image_enhancer_node(node):
            actions.append({"type": "set_widget_value", "node_id": node.get("id"), "widget": "preset_prompt", "value": "IMG › Storyboard"})
            actions.append({"type": "set_widget_value", "node_id": node.get("id"), "widget": "passthrough", "value": False})
            break
    return {
        "message": (text or "").strip() or "Storyboard generation failed — retry.",
        "actions": actions,
        "choices": [{"label": f"Generate Still {n}", "send": f"Generate Still {n}"} for n in (1, 2, 3)],
    }


def enforce_storyboard_routing(result, graph, messages, has_images, flow="auto"):
    """Deterministic routing for the Edit21 storyboard-still flow.

    The model's own action choices keep losing to the node-specific passthrough
    rule: it writes the enhancer's prompt widget — which is WIRED from a
    WildcardProcessor, so the write is dead — and flips passthrough on, bypassing
    the VLM entirely (the user gets character sheets and raw-text images). This
    pass fixes the routing in code: the still prompt goes to the processor's
    text widgets, passthrough stays false, a queue with no still prompt set is
    dropped, and a forgotten still is recovered from the chat's own last reply.
    """
    if not has_images:
        return result
    nodes = graph.get("nodes", [])
    processor = next((n for n in nodes if str(n.get("type", "")).lower() == "wildcardprocessor"), None)
    if processor is None:
        return result
    enhancer = None
    for n in nodes:
        widgets = {w.get("name"): w.get("value") for w in n.get("widgets", []) if isinstance(w, dict)}
        if not {"preset_prompt", "passthrough"}.issubset(widgets):
            continue
        if flow != "storyboard" and "storyboard" not in str(widgets.get("preset_prompt", "")).lower():
            continue
        prompt_widget = next((name for name in ("prompt", "custom_prompt", "prompt_text") if name in widgets), None)
        if prompt_widget and _is_image_enhancer_node(n):
            enhancer = (n, prompt_widget)
    if enhancer is None:
        return result
    result["_storyboard_routed"] = True
    node, prompt_widget = enhancer
    node_id = node.get("id")
    proc_id = processor.get("id")
    actions = result.get("actions", [])
    still_text = ""
    for action in [a for a in actions if a.get("type") == "set_widget_value"
                   and str(a.get("node_id")) == str(node_id)
                   and a.get("widget") in {"prompt", "custom_prompt", "prompt_text"}]:
        value = str(action.get("value") or "").strip()
        if value and _is_enhancer_instruction(value):
            still_text = value
        actions.remove(action)
    if not still_text:
        still_text = _storyboard_still_from_history(messages) or ""
    if still_text:
        if processor is not None:
            actions[:] = [a for a in actions if not (a.get("type") == "set_widget_value"
                          and str(a.get("node_id")) == str(proc_id) and a.get("widget") in {"text", "populated_text"})]
            queue_index = next((i for i, a in enumerate(actions) if a.get("type") == "queue_workflow"), len(actions))
            actions.insert(queue_index, {"type": "set_widget_value", "node_id": proc_id, "widget": "text", "value": still_text})
            actions.insert(queue_index + 1, {"type": "set_widget_value", "node_id": proc_id, "widget": "populated_text", "value": still_text})
            result["message"] = f'{result.get("message", "").rstrip()}\n\nStill prompt → WildcardProcessor:\n{still_text}'.strip()
        else:
            # flow esplicito ma grafo senza processor: il prompt widget dell'enhancer è la via diretta
            queue_index = next((i for i, a in enumerate(actions) if a.get("type") == "queue_workflow"), len(actions))
            actions.insert(queue_index, {"type": "set_widget_value", "node_id": node_id, "widget": prompt_widget, "value": still_text})
    passthrough = next((a for a in actions if a.get("type") == "set_widget_value"
                        and str(a.get("node_id")) == str(node_id) and a.get("widget") == "passthrough"), None)
    if passthrough:
        passthrough["value"] = False
    else:
        queue_index = next((i for i, a in enumerate(actions) if a.get("type") == "queue_workflow"), len(actions))
        actions.insert(queue_index, {"type": "set_widget_value", "node_id": node_id, "widget": "passthrough", "value": False})
    if not still_text and any(a.get("type") == "queue_workflow" for a in actions):
        has_proc_write = any(a.get("type") == "set_widget_value"
                             and str(a.get("node_id")) == str(proc_id)
                             and a.get("widget") in {"text", "populated_text"} for a in actions)
        if not has_proc_write:
            result["actions"] = [a for a in actions if a.get("type") != "queue_workflow"]
        result["message"] = (result.get("message", "").rstrip()
                             + "\n\n(Not queued — click a Generate Still choice to queue a still.)").strip()
    return result


def enforce_image_enhancer_routing(result, graph, messages, has_images):
    if not has_images or not any(action.get("type") == "queue_workflow" for action in result.get("actions", [])):
        return result
    candidates = []
    for node in graph.get("nodes", []):
        widgets = {widget.get("name") for widget in node.get("widgets", []) if isinstance(widget, dict)}
        prompt_widget = next((name for name in ("prompt", "custom_prompt", "prompt_text") if name in widgets), None)
        if prompt_widget and {"preset_prompt", "passthrough"}.issubset(widgets) and _is_image_enhancer_node(node):
            candidates.append((node, prompt_widget))
    targeted = {
        str(action.get("node_id"))
        for action in result.get("actions", [])
        if action.get("type") == "set_widget_value" and action.get("widget") in {"prompt", "custom_prompt", "prompt_text", "preset_prompt", "passthrough"}
    }
    selected = [(node, widget) for node, widget in candidates if str(node.get("id")) in targeted]
    if len(selected) != 1:
        if len(candidates) != 1:
            return result
        selected = candidates
    node, prompt_widget = selected[0]
    node_id = node.get("id")
    intent = _clean_action_directive(select_workflow_intent(messages))
    actions = result.get("actions", [])
    prompt_action = next((action for action in actions if str(action.get("node_id")) == str(node_id) and action.get("widget") in {"prompt", "custom_prompt", "prompt_text"}), None)
    if prompt_action is not None and _is_enhancer_instruction(prompt_action.get("value")):
        intent = _clean_action_directive(prompt_action["value"].strip())
    if not intent:
        # Only config keywords (e.g. "use native") — leave the existing prompt
        if prompt_action is not None:
            actions.remove(prompt_action)
    else:
        if prompt_action is None:
            queue_index = next((index for index, action in enumerate(actions) if action.get("type") == "queue_workflow"), len(actions))
            prompt_action = {"type": "set_widget_value", "node_id": node_id}
            actions.insert(queue_index, prompt_action)
        prompt_action.update({"widget": prompt_widget, "value": intent})
    passthrough_action = next((action for action in actions if str(action.get("node_id")) == str(node_id) and action.get("widget") == "passthrough"), None)
    if passthrough_action:
        passthrough_action["value"] = False
    else:
        queue_index = next((index for index, action in enumerate(actions) if action.get("type") == "queue_workflow"), len(actions))
        actions.insert(queue_index, {"type": "set_widget_value", "node_id": node_id, "widget": "passthrough", "value": False})
    if intent:
        result["message"] = f'{result.get("message", "").rstrip()}\n\nWorkflow enhancer instruction:\n{intent}'.strip()
    return result


def enforce_image_reference_bindings(result, graph, has_images):
    if not has_images:
        return result
    nodes = {str(node.get("id")): node for node in graph.get("nodes", [])}
    # Use the passthrough value that the action set will write, not the snapshot's
    # old widget value, so a fresh passthrough=false does not get a binding line.
    passthrough_values = {
        str(action.get("node_id")): action.get("value")
        for action in result.get("actions", [])
        if action.get("type") == "set_widget_value" and action.get("widget") == "passthrough"
    }
    amended = []
    for action in result.get("actions", []):
        if action.get("type") != "set_widget_value" or action.get("widget") not in {"prompt", "custom_prompt", "prompt_text"}:
            continue
        value = action.get("value")
        node = nodes.get(str(action.get("node_id")))
        if not isinstance(value, str) or not node or MINIMAX_I2VA_BINDING in value:
            continue
        widgets = {widget.get("name"): widget.get("value") for widget in node.get("widgets", []) if isinstance(widget, dict)}
        preset = str(widgets.get("preset_prompt", ""))
        resolved_preset, _ = resolve_preset(preset, VL_ALIASES)
        is_minimax_i2va = (
            "minimax" in resolved_preset.lower()
            and "r2va" not in resolved_preset.lower()
            and "fl2va" not in resolved_preset.lower()
        )
        title = f'{node.get("title", "")} {node.get("type", "")}'.lower()
        passthrough = passthrough_values.get(str(action.get("node_id")), widgets.get("passthrough") is True)
        if not is_minimax_i2va or "image to video" not in title or not passthrough:
            continue
        action["value"] = f"{MINIMAX_I2VA_BINDING}\n\n{value.lstrip()}"
        amended.append(action["value"])
    if amended:
        result["message"] = f'{result.get("message", "").rstrip()}\n\nFinal prompt sent to workflow:\n{amended[-1]}'.strip()
    return result


def _node_input_names(node):
    return {str(inp.get("name", "")).lower() for inp in node.get("inputs", []) if isinstance(inp, dict)}


def _is_image_enhancer_node(node):
    """True if the node exposes a preset enhancer with an image/video input."""
    widgets = {widget.get("name"): widget for widget in node.get("widgets", []) if isinstance(widget, dict)}
    prompt_widget = next((name for name in ("prompt", "custom_prompt", "prompt_text") if name in widgets), None)
    if not prompt_widget or "preset_prompt" not in widgets or "passthrough" not in widgets:
        return False
    title = f'{node.get("title", "")} {node.get("type", "")}'.lower()
    input_names = _node_input_names(node)
    return "image to video" in title or bool({"image", "image2", "video"} & input_names)


def _has_image_enhancer_target(graph):
    """True if the workflow exposes an image-to-video node that has a preset
    enhancer (preset_prompt + passthrough + a prompt widget). In that case the
    chat must not write a fully formatted video prompt itself."""
    for node in graph.get("nodes", []):
        if _is_image_enhancer_node(node):
            return True
    return False


def _preset_guides(graph, messages, has_images=False):
    """Collect prompt-writing guides for presets selected in the workflow's
    widgets or named in the last user message.

    When an image-enhancer target exists, the chat is only the first stage of a
    two-stage pipeline: it must write a concise action directive, while the
    inner QwenVL node applies the preset and formats the final prompt. Full
    format guides for video presets are therefore suppressed to avoid confusing
    the chat into outputting a complete MiniMax/LTX/Wan prompt."""
    module = sys.modules.get("AILab_QwenVL")
    guides = getattr(module, "SYSTEM_PROMPTS", None) or {}
    if not guides:
        return ""
    wanted = set()
    for node in graph.get("nodes", []):
        widgets = {w.get("name"): w.get("value") for w in node.get("widgets", []) if isinstance(w, dict)}
        for widget in node.get("widgets", []):
            if not isinstance(widget, dict):
                continue
            value = widget.get("value")
            if value in guides:
                wanted.add(value)
            elif isinstance(value, str):
                # Widget values are base preset names; resolve to the flat
                # "Name (Ns)" guide key using the node's duration widget.
                _, key = resolve_vl_preset(value, widgets.get("duration"))
                if key in guides:
                    wanted.add(key)
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    wanted.update(name for name in guides if name in last_user)
    # A duration mention (e.g. "10 seconds", "10s", "10 secondi") selects the
    # flat guide for that length, e.g. "MiniMax › NSFW (10s)". Keep the
    # same MiniMax mode as the currently selected preset (FL2VA / R2VA / generic).
    current_mode = None
    for node in graph.get("nodes", []):
        for widget in node.get("widgets", []):
            if isinstance(widget, dict) and widget.get("name") == "preset_prompt":
                current_mode = _minimax_preset_mode(widget.get("value"))
    for match in re.finditer(r"(\d+)\s*(?:s|sec|secondi|seconds)\b", last_user, re.IGNORECASE):
        suffix = f"({match.group(1)}s)"
        for name in guides:
            if suffix not in name:
                continue
            mode = _minimax_preset_mode(name)
            # If we know the current mode, only add duration variants from the
            # same mode; otherwise keep only generic variants to avoid confusing
            # the LLM with multiple matching presets.
            if current_mode is None:
                if mode is None:
                    wanted.add(name)
            elif mode == current_mode:
                wanted.add(name)
    if not wanted:
        return ""
    # Suppress full-format video guides when the chat must only feed the enhancer.
    if has_images and _has_image_enhancer_target(graph):
        video_prefixes = ("MiniMax", "LTX", "Wan", "🎬 MiniMax", "🎞️ MiniMax", "🔄 MiniMax", "🎥 LTX", "🔀 LTX", "🎵 LTX", "📹 Wan", "🔄 Wan", "📖 Wan")
        wanted = {name for name in wanted if not any(name.startswith(prefix) for prefix in video_prefixes)}
        if not wanted:
            return ""
    parts = "\n\n".join(f"### {name}\n{guides[name]}" for name in sorted(wanted))
    return (
        "\n\nPROMPT WRITING GUIDES - when writing or editing a prompt for a node "
        "associated with one of these presets, follow the corresponding guide "
        "exactly, including its required output format. If the user asks for a "
        "different clip duration than the one the workflow is set to, set the "
        "node's \"duration\" widget (e.g. \"10s\") when it exists and "
        "update the workflow's duration/frame-count widgets accordingly:\n" + parts
    )


CHAT_GUIDES_PATH = Path(__file__).resolve().parent / "AILab_System_Prompts.json"


def _load_chat_guides():
    try:
        data = json.loads(CHAT_GUIDES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    guides = data.get("_chat_guides")
    return guides if isinstance(guides, dict) else {}


def _chat_guides_for(graph, has_images=False):
    """Inject workflow-knowledge guides whose trigger text appears in the
    snapshot's node types, titles, or widget values."""
    haystacks = []
    for node in graph.get("nodes", []):
        haystacks.append(str(node.get("type", "")))
        haystacks.append(str(node.get("title", "")))
        for widget in node.get("widgets", []):
            if isinstance(widget, dict) and isinstance(widget.get("value"), str):
                haystacks.append(widget["value"][:200])
    hay = "\n".join(haystacks).lower()
    parts = []
    for name, entry in _load_chat_guides().items():
        if not isinstance(entry, dict):
            continue
        triggers = entry.get("trigger") or []
        if isinstance(triggers, str):
            triggers = [triggers]
        text = entry.get("text")
        if isinstance(text, str) and any(str(t).lower() in hay for t in triggers):
            parts.append(f"### {name}\n{text}")
    for node in graph.get("nodes", []):
        widgets = {widget.get("name"): widget.get("value") for widget in node.get("widgets", []) if isinstance(widget, dict)}
        prompt_widget = next((name for name in ("prompt", "custom_prompt", "prompt_text") if name in widgets), None)
        if not prompt_widget or "passthrough" not in widgets:
            continue
        is_enhancer = has_images and "preset_prompt" in widgets and _is_image_enhancer_node(node)
        if is_enhancer:
            parts.append(
                f'### Exact image-enhancer target\nImage pixels are provided. Node {node.get("id")} exposes "{prompt_widget}", "preset_prompt", and "passthrough". '
                f'Inspect the provided image pixels to understand how the requested action applies. The node currently selects preset "{widgets.get("preset_prompt", "")}". '
                f'IGNORE any full prompt-writing guide for that preset above: the inner QwenVL node will use it to build the final prompt. '
                f'You MUST set node {node.get("id")} widget "{prompt_widget}" to a concise English action directive derived from the latest substantive request (skip execute-only confirmations; never copy it verbatim; never add the "For the target video..." binding line; never write integrated_multimodal_description/sections). '
                f'Do NOT change node {node.get("id")} widget "preset_prompt" unless the user explicitly asks to switch mode (e.g., "switch to I2VA"). '
                f'If the user only changes duration, keep the same preset family and update the duration widgets (the node\'s "duration" widget, plus value_1 or seconds on the sampler), not the preset_prompt. '
                f'set node {node.get("id")} widget "passthrough" to false, then queue. The inner QwenVL must analyze the image and create the final preset prompt.'
            )
        else:
            parts.append(
                f'### Exact passthrough target\nNode {node.get("id")} exposes both "{prompt_widget}" and "passthrough". '
                f'For generation, set node {node.get("id")} widget "{prompt_widget}" to the complete final English prompt, '
                f'set node {node.get("id")} widget "passthrough" to true, then queue. Do not omit either widget action.'
            )
    if not parts:
        return ""
    return (
        "\n\nWORKFLOW KNOWLEDGE - rules that apply to this workflow; follow them "
        "when choosing actions and values:\n" + "\n\n".join(parts)
    )


def _trim_snapshot(graph, cap=300):
    """Widget values ride into the model's context on every turn; display-only
    blobs (PixNote HTML, label JSON) are kilobytes the model never acts on.
    Cap them so a multi-turn chat stays inside the GGUF context — an overflow
    makes llama.cpp abort the whole ComfyUI process."""
    trimmed = json.loads(json.dumps(graph))
    for node in trimmed.get("nodes", []):
        for widget in node.get("widgets", []) or []:
            if isinstance(widget, dict):
                value = widget.get("value")
                if isinstance(value, str) and len(value) > cap:
                    widget["value"] = value[:cap] + "…[trimmed]"
    return trimmed


def build_prompt(messages, graph, enable_thinking=False, has_images=False, has_video=False, flow="auto"):
    history = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in messages)
    snapshot = json.dumps(_trim_snapshot(graph), ensure_ascii=False, separators=(",", ":"))
    instruction = BASE_SYSTEM_PROMPT + _preset_guides(graph, messages, has_images) + _chat_guides_for(graph, has_images)
    if flow == "storyboard":
        guides = _load_chat_guides()
        entry = guides.get("Storyboard stills flow") or {}
        text = entry.get("text") if isinstance(entry, dict) else None
        instruction += "\n\nACTIVE FLOW: Storyboard stills — the user picked it in the chat settings.\n"
        instruction += text or "Route every still prompt to the WildcardProcessor's text widgets, keep passthrough false, queue only on a Generate Still choice."
    instruction += THINKING_INSTRUCTION if enable_thinking else NO_THINKING_INSTRUCTION
    if has_video:
        instruction += "\nVIDEO INPUT: sampled frames from a video clip are attached to the latest user message. Treat them as the clip itself when the user asks to review, critique, or refine a generated video."
    return f"{instruction}\n\nWORKFLOW SNAPSHOT:\n{snapshot}\n\nCONVERSATION:\n{history}\n\nJSON RESPONSE:"


_CONFIG_TRIGGER = re.compile(
    r"\b(?:use|usa|switch\s+to|passa\s+a|metti|set|con)\s+(?:the\s+|il\s+|la\s+)?"
    r"(native(?:\s+turbo)?|10\s*eros(?:[-\s]?max)?(?:\s+turbo)?|"
    r"singularity(?:\s+turbo)?|"
    r"r2va(?:\s+native)?(?:\s+turbo)?|"
    r"turbo(?:\s*lora)?(?:\s+(?:native|r2va(?:\s+native)?|10\s*eros(?:[-\s]?max)?))?|config\s*[abcd])\b",
    re.IGNORECASE,
)

_NATIVE_UNET = "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors"
_R2VA_UNET = "minimax_h3_ref2va_pruned_nvfp4_convrot_int8.safetensors"
_SINGULARITY_UNET = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
_EROS_UNET = "10Eros_Max_h3_hybrid_beta5_int8.safetensors"
# Needle "h3_hybrid" matches the non-turbo beta5 only; the fused file is
# named "h3_TURBO-hybrid_beta5" so it never collides.
_MINIMAX_CONFIGS = {
    "native": {
        "unet_needle": "fl2va_pruned",
        "unet_fallback": _NATIVE_UNET,
        "values": {"steps": 20, "sampler_name": "res_multistep", "scheduler": "simple", "shift_video": 12, "shift_audio": 3},
        "lora_mode": "bypass",
        "sparse_tau": 1.0,
    },
    "native_turbo": {
        "unet_needle": "fl2va_pruned",
        "unet_fallback": _NATIVE_UNET,
        "values": {"steps": 8, "sampler_name": "euler", "scheduler": "simple", "shift_video": 6, "shift_audio": 3},
        "lora_mode": "enable",
        "lora_needles": ["fl2v_turbo", "ref2v_turbo"],
        "sparse_tau": 1.3,
    },
    "10eros": {
        "unet_needle": "h3_hybrid_beta5",
        "unet_fallback": _EROS_UNET,
        "values": {"steps": 20, "sampler_name": "res_multistep", "scheduler": "simple", "shift_video": 12, "shift_audio": 3},
        "lora_mode": "bypass",
        "sparse_tau": 1.0,
    },
    "10eros_turbo": {
        "unet_needle": "h3_hybrid_beta5",
        "unet_fallback": _EROS_UNET,
        "values": {"steps": 8, "sampler_name": "euler", "scheduler": "simple", "shift_video": 6, "shift_audio": 3},
        "lora_mode": "enable",
        "lora_needles": ["fusion_turbo"],
        "sparse_tau": 1.3,
    },
    # R2VA variants: same sampler configs, but the ref2va unet (image-ref
    # conditioned) and the ref2v turbo LoRA for the turbo step.
    "r2va_native": {
        "unet_needle": "ref2va_pruned",
        "unet_fallback": _R2VA_UNET,
        "preset_mode": "R2VA",
        "values": {"steps": 20, "sampler_name": "res_multistep", "scheduler": "simple", "shift_video": 12, "shift_audio": 3},
        "lora_mode": "bypass",
        "sparse_tau": 1.0,
    },
    "r2va_native_turbo": {
        "unet_needle": "ref2va_pruned",
        "unet_fallback": _R2VA_UNET,
        "preset_mode": "R2VA",
        "values": {"steps": 8, "sampler_name": "euler", "scheduler": "simple", "shift_video": 6, "shift_audio": 3},
        "lora_mode": "enable",
        "lora_needles": ["ref2v_turbo", "fl2v_turbo"],
        "sparse_tau": 1.3,
    },
    # Singularity fused ref2va: ref-conditioning is baked in — no rank-256 LoRA.
    # Sigma node stays bypassed in the wf (native schedule wins on this DiT);
    # turbo = ref2v 4-step LoRA at 6 steps euler/beta.
    "r2va_singularity": {
        "unet_needle": "singularity",
        "unet_fallback": _SINGULARITY_UNET,
        "preset_mode": "R2VA",
        "values": {"steps": 20, "sampler_name": "res_multistep", "scheduler": "simple"},
        "lora_mode": "bypass",
        "sigma_mode": "bypass",
        "sparse_tau": 1.0,
    },
    "r2va_singularity_turbo": {
        "unet_needle": "singularity",
        "unet_fallback": _SINGULARITY_UNET,
        "preset_mode": "R2VA",
        "values": {"steps": 6, "sampler_name": "euler", "scheduler": "beta"},
        "lora_mode": "enable",
        "lora_needles": ["ref2v_turbo_4step"],
        "sigma_mode": "bypass",
        "sparse_tau": 1.3,
    },
}


def _last_user_message(messages):
    for item in reversed(messages or []):
        if item.get("role") == "user" and isinstance(item.get("content"), str) and item["content"].strip():
            return item["content"].strip()
    return ""


def _widget_options(widget):
    return (widget.get("options") or {}).get("values") or []


def _match_option(widget, needle):
    for option in _widget_options(widget):
        if needle in str(option).lower():
            return option
    return None


def _minimax_preset_mode(preset_name):
    preset_name = str(preset_name or "").lower()
    if "fl2va" in preset_name:
        return "FL2VA"
    if "r2va" in preset_name:
        return "R2VA"
    return None


def _match_minimax_preset(widget, seconds, current_preset):
    """Pick a duration variant that stays in the same MiniMax mode as the
    currently selected preset (FL2VA/R2VA/generic). Falls back to the generic
    duration variant when the current preset is generic."""
    options = _widget_options(widget)
    suffix = f"({seconds}s)"
    mode = _minimax_preset_mode(current_preset)
    if mode:
        for option in options:
            if suffix in str(option) and mode.lower() in str(option).lower():
                return option
        # If no same-mode variant exists, don't fall back to a different mode.
        return None
    # Current preset is generic (T2VA/I2VA): prefer a generic variant without
    # an FL2VA/R2VA marker.
    for option in options:
        if suffix in str(option) and _minimax_preset_mode(option) is None:
            return option
    # Last resort: any duration match.
    for option in options:
        if suffix in str(option):
            return option
    return None


def _minimax_result(graph, config_key, text):
    """Apply a MiniMax H3 sampler config + optional cleaned scene directive +
    queue on the enhancer node. `text` is the raw user message (duration is
    parsed from it, the cleaned remainder becomes the prompt directive)."""
    for node in graph.get("nodes", []):
        widgets = {w.get("name"): w for w in node.get("widgets", []) if isinstance(w, dict)}
        if not {"unet_name", "preset_prompt", "passthrough"}.issubset(widgets):
            continue
        config = _MINIMAX_CONFIGS[config_key]
        actions = []
        unet_widget = widgets["unet_name"]
        if config["unet_needle"]:
            unet = _match_option(unet_widget, config["unet_needle"]) or config["unet_fallback"]
            actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "unet_name", "value": unet})
        target_mode = config.get("preset_mode")
        effective_preset = str(widgets["preset_prompt"].get("value", ""))
        if target_mode:
            # R2VA configs must also switch the enhancer preset to an R2VA
            # variant — an FL2VA-style prompt would carry the wrong bindings
            # for the ref-conditioned unet. Preserve the "(Ns)" duration.
            if _minimax_preset_mode(effective_preset) != target_mode:
                dur_match = re.search(r"\((\d+s)\)\s*$", effective_preset)
                dur_suffix = dur_match.group(1) if dur_match else None
                for opt in _widget_options(widgets["preset_prompt"]):
                    opt_str = str(opt)
                    if _minimax_preset_mode(opt_str) == target_mode and (dur_suffix is None or f"({dur_suffix})" in opt_str):
                        actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "preset_prompt", "value": opt_str})
                        effective_preset = opt_str
                        break
        for name, value in config["values"].items():
            widget = widgets.get(name)
            if widget is None:
                continue
            options = _widget_options(widget)
            if options and str(value) not in [str(o) for o in options]:
                match = _match_option(widget, str(value).lower())
                if match is None:
                    continue
                value = match
            actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": name, "value": value})
        seconds = _clip_duration_seconds(text)
        if seconds is not None:
            if "value_1" in widgets:
                actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "value_1", "value": seconds})
            if "duration" in widgets:
                # New-style node: duration is its own widget; the preset stays
                # on the same family name regardless of clip length.
                dur_value = f"{seconds}s"
                dur_options = [str(o) for o in _widget_options(widgets["duration"])]
                if not dur_options or dur_value in dur_options:
                    actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "duration", "value": dur_value})
            else:
                # Match duration inside the same mode family of the preset the
                # config just selected (effective_preset), not the stale widget
                # value — otherwise an FL2VA current preset would flip an R2VA
                # config back to FL2VA.
                preset_match = _match_minimax_preset(widgets["preset_prompt"], seconds, effective_preset)
                if preset_match:
                    actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "preset_prompt", "value": preset_match})
        directive = _clean_action_directive(text)
        if directive and "prompt" in widgets:
            actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "prompt", "value": directive})
        lora_mode = config.get("lora_mode")
        prefix = f'{node["id"]}:'
        # Style LoRA slots (realism / char-swap on Singularity) are user
        # choices — config switches must not rename or bypass them.
        def _style_lora(inner):
            for w in inner.get("widgets", []):
                if isinstance(w, dict) and w.get("name") == "lora_name":
                    v = str(w.get("value") or "").lower()
                    return "realism" in v or "character_swap" in v
            return False
        if lora_mode:
            target_mode = 0 if lora_mode == "enable" else 4
            for inner in graph.get("nodes", []):
                inner_id = str(inner.get("id", ""))
                if not inner_id.startswith(prefix) or "lora" not in str(inner.get("type", "")).lower():
                    continue
                if _style_lora(inner):
                    continue
                if inner.get("mode", 0) != target_mode:
                    actions.append({"type": "set_node_mode", "node_id": inner["id"], "mode": lora_mode})
        # Turbo configs also pick the right LoRA file: the lightx2v per-mode
        # LoRA for Native (matched to the FL2VA/R2VA preset family), the
        # TenStrip combined fusion LoRA for 10Eros.
        lora_needles = config.get("lora_needles")
        if lora_needles:
            needles = list(lora_needles)
            preset_mode = _minimax_preset_mode(widgets["preset_prompt"].get("value"))
            if preset_mode == "R2VA":
                needles.sort(key=lambda n: "ref2v" not in n)
            elif preset_mode == "FL2VA":
                needles.sort(key=lambda n: "fl2v" not in n)
            for inner in graph.get("nodes", []):
                inner_id = str(inner.get("id", ""))
                if not inner_id.startswith(prefix) or "lora" not in str(inner.get("type", "")).lower():
                    continue
                if _style_lora(inner):
                    continue
                for w in inner.get("widgets", []):
                    if not isinstance(w, dict) or w.get("name") != "lora_name":
                        continue
                    for needle in needles:
                        match = _match_option(w, needle)
                        if match:
                            if w.get("value") != match:
                                actions.append({"type": "set_widget_value", "node_id": inner["id"], "widget": "lora_name", "value": match})
                            break
        sigma_mode = config.get("sigma_mode")
        if sigma_mode:
            target_mode = 0 if sigma_mode == "enable" else 4
            for inner in graph.get("nodes", []):
                inner_id = str(inner.get("id", ""))
                if not inner_id.startswith(prefix) or "sigmashift" not in str(inner.get("type", "")).lower().replace("_", ""):
                    continue
                if inner.get("mode", 0) != target_mode:
                    actions.append({"type": "set_node_mode", "node_id": inner["id"], "mode": sigma_mode})
        sparse_tau = config.get("sparse_tau")
        if sparse_tau is not None:
            for inner in graph.get("nodes", []):
                inner_id = str(inner.get("id", ""))
                if not inner_id.startswith(prefix) or "blocksparse" not in str(inner.get("type", "")).lower().replace("_", ""):
                    continue
                inner_widgets = {w.get("name") for w in inner.get("widgets", []) if isinstance(w, dict)}
                for wname in ("selection.tau", "tau"):
                    if wname in inner_widgets:
                        actions.append({"type": "set_widget_value", "node_id": inner["id"], "widget": wname, "value": sparse_tau})
                        break
        actions.append({"type": "set_widget_value", "node_id": node["id"], "widget": "passthrough", "value": False})
        actions.append({"type": "queue_workflow"})
        label = {"native": "Native", "native_turbo": "Native Turbo",
                 "10eros": "10Eros", "10eros_turbo": "10Eros Turbo",
                 "r2va_native": "R2VA Native", "r2va_native_turbo": "R2VA Native Turbo",
                 "r2va_singularity": "R2VA Singularity", "r2va_singularity_turbo": "R2VA Singularity Turbo"}[config_key]
        if re.match(r"^\s*(usa|passa|metti|fai|genera|crea)\b", text, re.IGNORECASE):
            message = f"⚙️ MiniMax H3 → {label}. Workflow in coda."
        else:
            message = f"⚙️ MiniMax H3 → {label}. Workflow queued."
        return {"message": message, "actions": actions, "choices": []}
    return None


def _fix_minimax_preset_actions(result, graph):
    """After LLM routing, correct preset_prompt actions on MiniMax H3 nodes so
    the duration variant matches the currently selected mode (FL2VA/R2VA).
    This prevents the model from accidentally switching a FL2VA workflow to the
    generic I2VA preset when the user only mentions a duration."""
    nodes_by_id = {str(node.get("id")): node for node in graph.get("nodes", [])}
    for action in result.get("actions", []):
        if action.get("type") != "set_widget_value" or action.get("widget") != "preset_prompt":
            continue
        node_id = str(action.get("node_id"))
        node = nodes_by_id.get(node_id)
        if not node:
            continue
        widgets = {w.get("name"): w for w in node.get("widgets", []) if isinstance(w, dict)}
        if not {"unet_name", "preset_prompt", "passthrough"}.issubset(widgets):
            continue
        current_preset = str(widgets["preset_prompt"].get("value") or "")
        current_mode = _minimax_preset_mode(current_preset)
        if not current_mode:
            # Current preset is the generic one; don't second-guess explicit mode switches.
            continue
        new_value = str(action.get("value") or "")
        # Normalize legacy dropdown names to the canonical preset so mode
        # comparison and widget options work with the new naming.
        resolved_new, resolved_dur = resolve_preset(new_value, VL_ALIASES)
        new_mode = _minimax_preset_mode(resolved_new)
        if resolved_new in [str(o) for o in _widget_options(widgets["preset_prompt"])]:
            action["value"] = resolved_new
        def _emit_duration(dur):
            if not dur or "duration" not in widgets:
                return
            dur_options = [str(o) for o in _widget_options(widgets["duration"])]
            if not dur_options or dur in dur_options:
                result["actions"].append({"type": "set_widget_value", "node_id": action.get("node_id"), "widget": "duration", "value": dur})

        if new_mode == current_mode:
            # Same family — duration is expressed via the "duration" widget.
            _emit_duration(resolved_dur)
            continue
        if "duration" in widgets:
            # New-style node: keep the current preset family, duration lives in
            # its own widget.
            action["value"] = current_preset
            _emit_duration(resolved_dur)
            continue
        duration_match = re.search(r"\((\d+)s\)", new_value)
        if not duration_match:
            # Legacy node without a duration suffix; revert to the current
            # preset to stay safe.
            action["value"] = current_preset
            continue
        fixed = _match_minimax_preset(widgets["preset_prompt"], int(duration_match.group(1)), current_preset)
        if fixed:
            action["value"] = fixed
    return result


def _explicit_minimax_request(messages, graph):
    """Deterministic MiniMax config switch ("use native/10Eros/turbo", "config A/B/C"):
    applies sampler widgets + duration + cleaned action locally, no LLM call."""
    last_user = _last_user_message(messages)
    trigger = _CONFIG_TRIGGER.search(last_user)
    if not trigger:
        return None
    raw = re.sub(r"\s+", " ", trigger.group(1).lower()).strip()
    if "config" in raw:
        config_key = {"config a": "10eros_turbo", "config b": "native_turbo",
                      "config c": "native", "config d": "10eros"}.get(raw)
        if config_key is None:
            return None
    elif "eros" in raw:
        config_key = "10eros_turbo" if "turbo" in raw else "10eros"
    elif "singularity" in raw or "r2va" in raw:
        # R2VA in production = Singularity fused checkpoint; the legacy ref2va
        # + rank-256 configs stay selectable via directives only.
        config_key = "r2va_singularity_turbo" if "turbo" in raw else "r2va_singularity"
    elif "native" in raw:
        config_key = "native_turbo" if "turbo" in raw else "native"
    elif "turbo" in raw:
        # Bare "turbo" keeps the legacy meaning: native model + turbo LoRA.
        config_key = "native_turbo"
    else:
        return None
    return _minimax_result(graph, config_key, last_user)


class ChatRuntime:
    def __init__(self):
        self._instances = {}
        self._lock = threading.Lock()

    def models(self):
        hf = sys.modules.get("AILab_QwenVL")
        gguf = sys.modules.get("AILab_QwenVL_GGUF")
        # HF_ALL_MODELS includes both VL and text-only models (Qwen3.5/3.8).
        hf_models = sorted((getattr(hf, "HF_ALL_MODELS", {}) or {}).keys()) if hf else []
        gguf_models = sorted(((getattr(gguf, "GGUF_VL_CATALOG", {}) or {}).get("models") or {}).keys()) if gguf else []
        return {"hf": hf_models, "gguf": gguf_models}

    def chat(self, backend, model_name, messages, graph, options, images=None, video=None, directives=None):
        messages = validate_messages(messages)
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                expanded = _expand_wildcard_tokens(messages[i].get("content", ""))
                if expanded != messages[i].get("content"):
                    messages[i] = {**messages[i], "content": expanded}
                break
        graph = validate_graph(graph)
        images = validate_images(images or [])
        video = validate_images(video or [], MAX_VIDEO_FRAMES)
        directives = directives if isinstance(directives, dict) else {}
        sel_flow = "storyboard" if str(directives.get("flow") or "auto") == "storyboard" else "auto"
        sel_config = str(directives.get("config") or "auto")
        sel_text = str(directives.get("text") or "")
        # The storyboard request itself bypasses the JSON protocol entirely: the
        # stills are generated raw and the reply composed in code. The Generate
        # Still clicks keep the normal path (the enforcement routes them).
        if sel_flow == "storyboard" and images \
                and not re.search(r"still\s*\d", _last_user_message(messages), re.IGNORECASE):
            return _storyboard_generation_result(
                backend, model_name, messages, images, options, graph)
        explicit = None
        if sel_config in _MINIMAX_CONFIGS:
            explicit = _minimax_result(graph, sel_config, sel_text)
        if explicit is None:
            explicit = _explicit_minimax_request(messages, graph)
        if explicit is not None:
            return explicit
        available = self.models().get(backend)
        if available is None:
            raise ValueError("backend must be hf or gguf")
        if not available:
            raise ValueError(f"no models available for backend '{backend}'")
        if not model_name:
            model_name = available[0]
        elif model_name not in available:
            raise ValueError(f"unknown model '{model_name}'")
        last_user = _last_user_message(messages)
        if PROMPT_WRITE_TRIGGER.search(last_user) and not _WORKFLOW_COMMAND_HINT.search(last_user):
            return self._prompt_writer_result(backend, model_name, messages, options, images, video)
        enable_thinking = bool(options.get("thinking", False))
        options = dict(options)
        if enable_thinking:
            # Thinking consumes tokens before the JSON reply; a small budget
            # truncates the response after the reasoning and no JSON is emitted.
            options["max_tokens"] = max(int(options.get("max_tokens", 2048)), 4096)
        prompt = build_prompt(messages, graph, enable_thinking, bool(images), bool(video), sel_flow)
        with self._lock:
            text = self._generate(backend, model_name, prompt, options, enable_thinking, images, video)
        result = parse_model_response(text)
        if result.pop("parsed"):
            result = enforce_storyboard_routing(result, graph, messages, bool(images), sel_flow)
            if not result.pop("_storyboard_routed", False):
                result = enforce_image_enhancer_routing(result, graph, messages, bool(images))
            result = _fix_minimax_preset_actions(result, graph)
            return enforce_image_reference_bindings(result, graph, bool(images))
        # The model ignored the JSON protocol (e.g. a conversational preamble
        # like "Generating the prompt…" and then stopped). Retry once, echoing
        # the bad reply back with a strict reminder.
        retry_messages = messages + [
            {"role": "assistant", "content": (text or "")[:2000]},
            {"role": "user", "content": "Your reply was not a JSON object. Return ONLY the JSON object described in the system instructions — no preamble, no extra text."},
        ]
        retry_prompt = build_prompt(retry_messages, graph, enable_thinking, bool(images), bool(video), sel_flow)
        with self._lock:
            retry_text = self._generate(backend, model_name, retry_prompt, options, enable_thinking, images, video)
        retry_result = parse_model_response(retry_text)
        if retry_result.pop("parsed"):
            retry_result = enforce_storyboard_routing(retry_result, graph, messages, bool(images), sel_flow)
            if not retry_result.pop("_storyboard_routed", False):
                retry_result = enforce_image_enhancer_routing(retry_result, graph, messages, bool(images))
            retry_result = _fix_minimax_preset_actions(retry_result, graph)
            return enforce_image_reference_bindings(retry_result, graph, bool(images))
        return result

    def _prompt_writer_result(self, backend, model_name, messages, options, images, video=None):
        family = _prompt_family(_last_user_message(messages))
        prompt = _prompt_writer_prompt(messages, family, bool(images) or bool(video))
        opts = dict(options)
        opts["max_tokens"] = max(int(opts.get("max_tokens", 2048)), 2048)
        enable_thinking = bool(opts.get("thinking", False))
        with self._lock:
            text = self._generate(backend, model_name, prompt, opts, enable_thinking, images, video,
                                  system=PROMPT_WRITER_SYSTEM)
        thinking, clean = extract_thinking(text)
        message = (clean or "").strip() or "The model returned an empty response."
        return {"thinking": thinking, "message": message, "actions": [], "choices": []}

    def complete(self, backend, model_name, prompt, options, images=None, video=None, system=None):
        # Plain completion lane: caller-supplied system + raw prompt, no copilot
        # protocol — for external callers (ForgeHub prompt assist) that carry
        # their own persona.
        available = self.models().get(backend)
        if available is None:
            raise ValueError("backend must be hf or gguf")
        if not available:
            raise ValueError(f"no models available for backend '{backend}'")
        if not model_name:
            model_name = available[0]
        elif model_name not in available:
            raise ValueError(f"unknown model '{model_name}'")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        opts = dict(options or {})
        enable_thinking = bool(opts.get("thinking", False))
        with self._lock:
            text = self._generate(backend, model_name, prompt, opts, enable_thinking, images, video,
                                  system=system)
        thinking, clean = extract_thinking(text)
        message = (clean or "").strip() or "The model returned an empty response."
        return {"thinking": thinking, "message": message}

    def _generate(self, backend, model_name, prompt, options, enable_thinking, images, video=None, system=None):
        if backend == "hf":
            return self._chat_hf(model_name, prompt, options, enable_thinking, images, video, system)
        return self._chat_gguf(model_name, prompt, options, enable_thinking, images, video, system)

    def _chat_hf(self, model_name, prompt, options, enable_thinking=False, images=None, video=None, system=None):
        module = sys.modules["AILab_QwenVL"]
        instance = self._instances.get("hf")
        if instance is None:
            instance = module.QwenVLBase()
            self._instances["hf"] = instance
        instance.load_model(
            model_name,
            options.get("quantization", module.Quantization.Q8.value),
            options.get("attention_mode", "auto"),
            False,
            options.get("device", "auto"),
            True,
        )
        pil_images = _decode_images(images or [])
        image = pil_images[0] if len(pil_images) > 0 else None
        image2 = pil_images[1] if len(pil_images) > 1 else None
        image3 = pil_images[2] if len(pil_images) > 2 else None
        pil_frames = _decode_images(video or [])
        return instance.generate(
            (system + "\n\n" + prompt).strip() if system else prompt,
            image, image2, image3, len(pil_frames) or 1,
            int(options.get("max_tokens", 2048)),
            float(options.get("temperature", 0.2)),
            float(options.get("top_p", 0.9)),
            1,
            float(options.get("repetition_penalty", 1.05)),
            model_name=model_name,
            video=pil_frames or None,
            enable_thinking=enable_thinking,
        )

    def _chat_gguf(self, model_name, prompt, options, enable_thinking=False, images=None, video=None, system=None):
        module = sys.modules["AILab_QwenVL_GGUF"]
        instance = self._instances.get("gguf")
        if instance is None:
            instance = module.QwenVLGGUFBase()
            self._instances["gguf"] = instance
        instance._load_model(
            model_name,
            options.get("device", "auto"),
            options.get("ctx"),
            options.get("n_batch"),
            options.get("gpu_layers"),
            options.get("image_max_tokens"),
            options.get("top_k"),
            options.get("pool_size"),
        )
        # `images`/`video` arrive already validated to bytes by chat()
        images_b64 = [base64.b64encode(data).decode("ascii") for data in (images or []) + (video or [])]
        return instance._invoke(
            system if system is not None else SYSTEM_PROMPT,
            prompt,
            images_b64,
            int(options.get("max_tokens", 2048)),
            float(options.get("temperature", 0.2)),
            float(options.get("top_p", 0.9)),
            float(options.get("repetition_penalty", 1.05)),
            int(options.get("seed", 1)),
            model_name,
            enable_thinking=enable_thinking,
        )

    def unload(self, backend="all"):
        if backend not in {"hf", "gguf", "all"}:
            raise ValueError("backend must be hf, gguf, or all")
        with self._lock:
            targets = list(self._instances) if backend == "all" else [backend]
            for target in targets:
                instance = self._instances.pop(target, None)
                if instance is not None:
                    instance.clear()
            gc.collect()
        return targets


CHAT_RUNTIME = ChatRuntime()
