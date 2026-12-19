# **⚒️ Qwen Forge for ComfyUI** *(formerly ComfyUI-QwenVL-Mod)*

<p align="center">
  <img src="https://raw.githubusercontent.com/huchukato/ComfyUI-QwenVL-Mod/main/banner.png" alt="QwenVL-Mod Banner" width="100%" />
</p>

[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-blue?style=for-the-badge&logo=python)](https://github.com/comfyanonymous/ComfyUI)
[![License](https://img.shields.io/badge/License-GPL--3.0-green?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%2B-black?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![Downloads](https://img.shields.io/github/downloads/huchukato/ComfyUI-QwenVL-Mod/total?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Stars](https://img.shields.io/github/stars/huchukato/ComfyUI-QwenVL-Mod?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Issues](https://img.shields.io/github/issues/huchukato/ComfyUI-QwenVL-Mod?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod/issues)

[![LightningAI](https://pl-bolts-doc-images.s3.us-east-2.amazonaws.com/app-2/studio-badge.svg)](https://lightning.ai/huchukato/environments/comfyui-v0-14-2-wan2-2-qwen3-vl-autoprompt)

[![buy-me-coffees](https://i.imgur.com/3MDbAtw.png)](https://buymeacoffee.com/huchukato)

[![Deploy ComfyUI-QwenVL-Mod on RunPod](https://raw.githubusercontent.com/huchukato/ComfyUI-Garage/master/img/b-mmh3-cu13-r.jpg)](https://get.runpod.io/huchukato-tpl-mmh3?sid1=github)
[![Discord](https://img.shields.io/discord/1578889783093231737?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/kFJ26Hvazm) <a href="https://ko-fi.com/S6S21U9QDE"><img src="https://ko-fi.com/img/githubbutton_sm.svg" height="28" alt="ko-fi"></a>

Qwen Forge turns rough ideas into production prompts. One node — **⚒️ Qwen Forge** — drives Qwen-VL series vision-language models from Alibaba Cloud (including Qwen3-VL and Qwen3.5) over both HF/Transformers and llama.cpp GGUF backends, writes prompts for MiniMax H3, Wan 2.2, LTX 2.3/2.5, Qwen Image/Edit, Krea and PONY, and still does classic image understanding and video analysis.

## ⚒️ The Qwen Forge node

One node does it all — pick the backend from the model dropdown (`HF:` / `GGUF:` prefixes), pick a preset, write your idea, press Generate:

- **Forge face** — a single in-flow panel (model + seed, preset/camera-tag/style-tag dropdowns, idea box, duration segments, prompt output, Re-roll / Copy / Free VRAM / Generate, collapsible Advanced). Renders identically on the Classic and Nodes 2.0 frontends.
- **Presets grouped by family** — MiniMax H3 (R2VA/FL2VA/I2VA, 5–20s), Wan 2.2, LTX, Qwen Image/Edit/Storyboard, Krea, PONY, IMG — plus every `Text ›` style (Enhance, Refine, Artistic Style…) merged from the old Prompt Enhancer.
- **Growable reference slots** — starts with one `image`; connect it and `image2` appears, up to 9, mirroring the core MiniMax H3 Reference-to-Video node so `<Picture N>` tags line up. `video` always stays last.
- **Generate in-place** — text-only prompts run right inside the node; wired media queues the graph.

<p align="center">
  <img src="https://raw.githubusercontent.com/huchukato/ComfyUI-QwenVL-Mod/main/img/s01.png" width="31%" />
  <img src="https://raw.githubusercontent.com/huchukato/ComfyUI-QwenVL-Mod/main/img/s02.png" width="33%" />
  <img src="https://raw.githubusercontent.com/huchukato/ComfyUI-QwenVL-Mod/main/img/s03.png" width="33%" />
</p>

The old family nodes (QwenVL / Advanced / GGUF / Prompt Enhancer / LoadMedia) are deprecated and hidden — saved workflows keep working. Utils (Story Split, VRAM Cleanup) live under `⚒️ QwenVL-Mod/Utils`.

## Qwen Workflow Chat

Open **Qwen Chat** from the ComfyUI sidebar to talk to a local Qwen model while working on the current graph. The assistant can inspect existing nodes, change validated widget values, enable or bypass nodes, and queue the workflow when explicitly requested.

- Select either the **GGUF** or **HF / Transformers** backend and one of the locally configured models.
- Ask for changes such as `Set the KSampler to 25 steps and queue the workflow`.
- Enable **Unload Qwen before running the workflow** to release chat model memory before heavy WAN, LTX, or MiniMax executions.
- Chat history and preferences are stored only in the browser's local storage and can be cleared with **New chat**.
- The first version cannot add, connect, or delete nodes and never executes arbitrary JavaScript, shell, filesystem, or network operations.

The assistant applies only a restricted, validated action protocol. Model output that references an unknown node, widget, value, or operation is rejected and reported in the conversation. The Stop button stops waiting in the browser; an inference already running on the backend may continue until generation completes.

<img width="690" height="652" alt="qwen-chat-1" src="https://github.com/user-attachments/assets/4456833b-4c8d-4484-b141-7e2eaa9ba255" /> <img width="710" height="900" alt="qwen-chat-2" src="https://github.com/user-attachments/assets/14e825a5-8c0c-48fb-9417-0c6e7cf7841f" />

## **📰 News & Updates**
* **2026/12/19**: **v2.13.0 — Qwen Forge Rebrand & Node Consolidation**. [[Update](update.md#version-2130-20261219)]
> ⚒️ One node to rule them all: `Qwen Forge` replaces the whole family (VL / Advanced / GGUF / Enhancer hidden, workflows still work). Forge face panel on both renderers, `Text ›` styles merged into the preset dropdown (grouped by family), `style_tag` on the face, and H3-style growable image inputs up to 9 references.
* **2026/10/01**: **v2.10.2 — Livepeer Agent Integration Removed**. [[Update](update.md#version-2102-20261001)]
> Removed the hackathon-specific render node and external Agent integration after the event ended.
* **2026/09/22**: **v2.8.14 — Removed Duplicate Livepeer Node**. [[Update](update.md#version-2814-20260922)]
> 🌐 `AILab_LivepeerRender` is no longer shown in the node menu; old workflows still load via `legacy_aliases.js`.

* **2026/09/22**: **v2.8.13 — Pixaroma-Style Node Branding & Chat Styling**. [[Update](update.md#version-2813-20260922)]
> 🎨 **Node colours**: each QwenVL-Mod family (Vision, Vision GGUF, Prompt Enhancer, Livepeer, Utils) now has distinct title/body colours, with user colour choices always preserved.
> 💬 **Chat sidebar**: wrapped composer in a styled panel and added a shared stylesheet for a cleaner, more modern look.

* **2026/09/22**: **v2.8.12 — Pony→Natural Language in QwenVL Presets Too**. [[Update](update.md#version-2812-20260922)]
> 🐴 **Pony→Natural Language**: now available both as a **PromptEnhancer style** (text-only) and as a **QwenVL preset** (with image input). Converts Danbooru/Pony tags into clean natural-language prompts for Flux, Krea, Qwen-Image 2.1, and other image models.

* **2026/09/22**: **v2.8.11 — Removed Redundant MiniMax Chat Guide**. [[Update](update.md#version-2811-20260922)]
> 🧹 Removed the `mmh3_acceleration` `_chat_guides` entry: acceleration-mode switching is handled deterministically by Qwen Chat selectors and `use native/10eros/turbo` shortcuts, so the extra system-prompt guidance was no longer needed.

* **2026/09/22**: **v2.8.10 — Pony→Natural Language Preset Moved to PromptEnhancer**. [[Update](update.md#version-2810-20260922)]
> 🐴 **Pony→Natural Language**: The generic Danbooru/Pony tag-to-natural-language converter is now a **PromptEnhancer style** (HF + GGUF), replacing the old `Pony→Z-Image` and `Pony→Flux` styles. Use it to turn tag soups into clean prompts for Flux, Krea, Qwen-Image 2.1, and other image models.

* **2026/09/22**: **v2.8.9 — Single Pony→Natural Language Preset**. [[Update](update.md#version-289-20260922)]
> 🐴 **Pony→Natural Language**: Replaced the model-specific `Pony→Z-Image` and `Pony→Flux` presets with a single generic converter.

* **2026/09/21**: **v2.8.0 — Livepeer Agent Render Node, Unified Media Loader, and Chat-Driven Generation**. [[Update](update.md#version-280-20260921)]
> 🌐 **Livepeer Agent Render**: New `QwenVL_LivepeerRender` node generates images and videos through the Livepeer Agent network via MCP — capability dropdown with image and video models, IMAGE output for stills, `source_video` frame picker for i2v references.
> 🗂️ **Unified media loader**: New `QwenVL_LoadMedia` node picks images or videos from input/output folders with preview and an upload button.
> 💬 **Chat-driven generation**: Qwen Chat routes requests through the render node, accepts video attachments with browser frame sampling, syncs selections with LoadMedia, and switches MiniMax H3 configs (10Eros/Native/Turbo) on demand.
> 🧠 **Unified HF/GGUF nodes** with backend dropdown, rewritten system prompt, and MCP error handling fixes.

* **2026/09/16**: **v2.7.0 — Qwen Workflow Chat, Image Attachments, Guided Actions, and Qwen 3.8 Models**. [[Update](update.md#version-270-20260916)]
> **Qwen Workflow Chat**: Native ComfyUI sidebar assistant with validated workflow actions, clickable choices, malformed-JSON recovery, preset-aware prompt routing, and autonomous queue execution.
> **Image-aware chat**: Analyze workflow images automatically or attach a priority reference image directly in chat with preview, resizing, and removal controls.
> **Refined interface**: Repeat-last-message control, busy spinner, improved message layout, and persistent English/Italian interface switch.
> **Models and memory**: Qwen3.8 9B Q8 GGUF is the default chat model, thinking receives a larger token budget, and the chat model unloads before workflow execution.
> **Diagnostics**: Reduced repeated cache lookup output while preserving useful model loading, image processing, generation, and failure logs.

* **2026/09/03**: **v2.6** 🎬 **Camera & Style Tag Dropdowns + Pony Converters + Qwen 3.8 + LTX 2.3 FL2VA + MiniMax H3 Loop Mode**. [[Update](update.md#version-26-20260903)]
> 🎥 **Camera Tag Dropdown**: New `camera_tag` parameter in all nodes with 19 camera movements (STATIC_CAMERA, SLOW/FAST ZOOM, PAN, TILT, DOLLY, TRACKING, CRANE, ORBIT, HANDHELD, ROLL). Tags injected as prefix + re-injected at end for recency bias. STATIC_CAMERA overrides RICHNESS RULES.
> 🎨 **Style Tag Dropdown**: New `style_tag` parameter in PromptEnhancer (T2V only) with 12 visual styles (ANIME, PHOTOREALISTIC, 3DCG, CARTOON, CLAYMATION, WATERCOLOR, VINTAGE, NOIR, CYBERPUNK, FANTASY, SOFTFOCUS, HENTAI).
> 🐴 **Pony Prompt Converter**: Presets for converting Danbooru/Pony tags into natural-language image prompts. (Consolidated into a single generic `🎨 Pony→Natural Language` preset in v2.8.9.) Rewritten `🖼️ Tags` preset generates Pony/SDXL tags with `score_9` prefix.
> 🧠 **Qwen 3.8 Models**: Added Qwen3.8-27B-Uncensored-Heretic-Abliterated (VL), Qwen3.8-4B-Distill-heretic and Qwen3.8-9B-heretic-uncensored (text). Switched to armand0e repaired Qwen3.5-9B-heretic weights.
> 🎬 **LTX 2.3 FL2VA**: New FL2VA presets (5s/10s/20s) + 10s/20s I2V/T2V presets. Dropdown reordered I2V → FL2VA → T2V. Danbooru tag support in all LTX 2.3 presets.
> 🎬 **MiniMax H3**: LOOP MODE for FL2VA, anatomical coherence, [DIALOGUE] trigger, [P3]/[P4] R2VA reference tags, I2VA user-text priority, mandatory sexual sounds, camera control tags.
> ⚡ **PromptEnhancer**: max_tokens default raised to 8192 (was 1024). Removed `custom_system_prompt`.
> 🐛 **Fixes**: Python 3.12 compat + rope_scaling=None crash, PromptEnhancer TypeError, SageAttention 2.x import, qwen3_5→qwen3_vl config fallback, model list cleanup.

* **2026/08/11**: **v2.5.1** 🚀 **MiniMax-H3 Turbo LoRA + Official Diffusion + Uncensored Text Encoder**. [[Update](update.md#version-251-20260811)]
> ⚡ **Turbo LoRA**: New 4–8 step workflows (`MiniMaxH3-Turbo-*-Qwen3VL.json`) using `Larryvrh/ComfyUI-MiniMax-H3-Turbo` and `minimax_h3_turbo_v4_step600_ema.safetensors`.
> 📦 **Models**: T2VA/I2VA/FL2VA use the official `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (Comfy-Org). R2VA keeps the official `ref2va`. Text encoder remains `qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors` (ethanfel) for uncensored prompting.
> 🏷️ **Explicit Tag Handling**: MiniMax H3 system prompts now expand short explicit tags (e.g., `blowjob`, `deepthroat`) into full cinematic NSFW descriptions instead of refusing or asking for clarification.
> 📝 **Docs Updated**: `minimax/Civitai_MiniMaxH3.md` and `runpod/README_MiniMaxH3.md` now point to the current model links.

* **2026/08/04**: **v2.4** 🚀 **Local Model Discovery + Qwen3.5 + SageAttention**. [[Update](update.md#version-24-20260804)]
> 🔍 **Local Model Discovery**: Drop GGUF/HF models in your models directory — they appear in the dropdown automatically, no JSON editing needed.
> 🧠 **Qwen3.5 Support**: Architecture detection from file metadata, auto-disable thinking mode, top_k=20 tuning.
> ⚡ **SageAttention Restored**: Architecture-aware kernels (Blackwell/Hopper/Ada/Ampere) with graceful SDPA fallback.
> 🛠️ **VRAM headroom, image fixes, max_tokens 8192, BitsAndBytes loading fix**.

* **2026/07/09**: **v2.3** 🎬 **New LTX 2.3 Presets + Multilingual Support**. [[Update](update.md#version-23-20260709)]
> 🎬 **LTX 2.3 Presets**: New specialized presets for LTX 2.3 I2V and T2V with official prompting guides.
> 🌐 **Multilingual Support**: Complete multilingual support for all LTX 2.3 presets.
> 📝 **Prompting Guide**: Core Actions, Visual Details, Audio for optimized video generation.
> 🎯 **Simplified Format**: No timeline, single fluid paragraph max 200 words.
> 🔥 **NSFW Support**: Full NSFW support for both LTX 2.3 presets.

* **2026/03/06**: **v2.2.4** 🔧 **Critical OOM Fix + Quantization Removal**. [[Update](update.md#version-224-20260306)]
> 🚨 **BitsAndBytes Disabled**: Removed problematic quantization causing OOM on RTX 5090.  
> ✅ **FP16 Only**: All HF nodes now use stable FP16 (~6GB VRAM).  
> 🎯 **Cleaner Interface**: Removed quantization dropdown - use GGUF nodes for quantized models.  
> 🔧 **Both Nodes Fixed**: Applied fixes to Standard and Advanced nodes with consistent parameters.  
> 💡 **User Guidance**: HF nodes for quality, GGUF nodes for quantization - clear separation.  

* **2026/02/27**: **v2.2.3** 🔧 **CUDA 13 Compatibility Fix + Redundancy Removal**. [[Update](update.md#version-223-20260227)]
> 🔧 **Removed unload_after_run**: Eliminated redundant checkbox from all QwenVL nodes to prevent CUDA 13 conflicts.  
> 🐛 **Fixed Parameter Errors**: Resolved "missing 1 required positional argument: unload_after_run" errors in all nodes.  
> 🎯 **Simplified Interface**: Cleaner node interface without redundant parameters.  
> 🧠 **VRAM Cleanup Node**: Maintained for manual cleanup when needed.  
> 🏆 **Community Credits**: Thanks to user feedback that identified redundancy and parameter issues.

* **2026/02/27**: **v2.2.3** 🚀 Critical T2V/I2V Fixes + ComfyUI Optimizations. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-223-20260227)]
> 🚀 **Batch Processing**: Fixed critical T2V → GGUF issue with batch images from video generation.  
> 🔄 **Same Model Reuse**: Resolved conflict when using same model between T2V and I2V nodes.  
> ⚙️ **Flash Attention 2**: Added Flash Attention 2 support for performance boost on compatible hardware.  
> ⚙️ **ComfyUI Args**: Optimized startup arguments with validated experimental features.  
> 🔧 **keep_model_loaded**: Added missing parameter to PromptEnhancer for consistent memory management.  
> 🐳 **Final Docker Build**: Optimized build with all fixes and maximum performance.  

* **2026/02/18**: **v2.2.1** 🔧 Critical GGUF VRAM Fix + Docker Optimized. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-221-20260218)]
> 🔧 **GGUF VRAM Fix**: Resolved critical VRAM leak issue causing crashes after 2 executions.  
> 🧹 **Aggressive Cleanup**: Implemented complete VRAM cleanup for all GGUF nodes (AILab_QwenVL_GGUF and PromptEnhancer).  
> 🚀 **Stable Performance**: GGUF nodes now work reliably without VRAM accumulation.  
> 🐳 **Docker Enhanced**: Updated Dockerfiles with RunPod-tested methods for Jupyter and FileBrowser.  
> 🔄 **ComfyUI Latest**: Always latest stable version without manual updates.  
> 📡 **Complete SSH**: Server + client SSH for full networking functionality.  
> 🎯 **Jupyter Terminal**: Adopted RunPod method for working terminal.  

* **2026/02/15**: **v2.2.0** 🎬 WAN 2.2 Story Generation System. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-220-20260215)]
> 🎬 **Story Generation**: Complete 4-segment video story generation with WAN 2.2  
> 🔄 **Auto-Split Node**: Intelligent prompt splitting for continuous 20-second videos  
> 📝 **Show Text Node**: Built-in text display node without external dependencies  
> 🎯 **Enhanced Prompts**: Optimized WAN 2.2 NSFW Story prompts with better formatting  
> ⚡ **Performance**: Optimized context settings for 8B models (65,536 tokens)  
> 🐳 **Docker Ready**: Complete Story system integrated in Docker containers  
> 🎨 **Workflows**: Ready-to-use WAN 2.2 Story and T2V workflows included  

* **2026/02/14**: **v2.1.0** User-Friendly Keep Last Prompt Feature. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-210-20260214)]
> [!NOTE]  
* **2026/02/12**: **v2.0.9** Bypass Mode parameter for prompt persistence. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-209-20260212)]  
> 🎛️ **Bypass Mode**: New `bypass_mode` parameter allows maintaining previously generated prompts without regeneration.  
> 🔄 **Smart Cache**: When bypass mode is enabled, nodes retrieve the most recent cached prompt for the current model.  
> 🎯 **Perfect Workflow**: Generate prompts once, then enable bypass mode to preserve them while changing inputs.  
> ⚡ **Zero Resource Usage**: Bypass mode consumes no computational resources - instant response.  
> 📋 **Universal Feature**: Available across all nodes (HF, GGUF, PromptEnhancer, Advanced variants).  
> 🎮 **Simple Control**: Just toggle the bypass_mode checkbox to enable/disable prompt persistence.

* **2026/02/06**: **v2.0.8** Bug fixes and stability improvements. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-208-20260206)]
> [!NOTE]  
> 🐛 **Bug Fixes**: Fixed JSON syntax error in system prompts and undefined variable issues.  
> 🌐 **Multilingual Support**: Complete multilingual support added to all WAN 2.2 presets.  
> 🎨 **Style Detection**: Enhanced visual style detection for anime, 3D, pixel art, and more.  
> 🔧 **Stability**: Reverted problematic fixed seed improvements to maintain stable operation.  
> 📝 **Documentation**: Updated README and changelog with today's improvements.

* **2026/02/04**: **v2.0.7** Smart prompt caching system with Fixed Seed Mode. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-207-20260204)]
> [!NOTE]  
> 🧠 **Smart Caching**: Automatic prompt caching prevents regeneration of identical prompts.  
> 🔒 **Fixed Seed Mode**: Set any fixed seed value to maintain consistent prompts regardless of media variations.  
> ⚡ **Performance Boost**: Instant response for cached prompts with zero model loading time.  
> 🔧 **Code Maintenance**: Removed deprecated parameters across all download functions for future compatibility.  
> 📈 **GGUF Enhancement**: Increased default context size from 8192 to 32768 for better model utilization.  
> 🔄 **Universal Caching**: Fixed Seed Mode and smart caching now available across all nodes (HF, GGUF, PromptEnhancer).  
> 🎯 **Simplified Logic**: Streamlined caching system that always includes seed for predictable behavior across all seed values.

### 🔥 Version 2.1.0 - Enhanced NSFW Support & Lighting Accuracy
- **🔥 Stronger NSFW Instructions**: Enhanced system prompts with explicit directives for uncensored content generation
- **🔦 Fixed Lighting Invention**: Corrected AI tendency to add lights not present in source images
- **🎯 Improved Accuracy**: Better content fidelity for both NSFW descriptions and lighting analysis
- **🔄 Updated GGUF Models**: Replaced noctrex models with mradermacher v2/v3 variants for better performance
- **📦 Enhanced Model Selection**: Added Josiefied-Qwen3-VL-4B-Instruct-abliterated-beta-v1 (HF only) (HF, GGUF, PromptEnhancer).

* **2026/02/03**: **v2.0.6** Professional cinematography enhancement for all WAN 2.2 presets. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-206-20260203)]
> [!NOTE]  
> 🎬 **Professional Specs**: All WAN 2.2 presets now include comprehensive cinematography specifications.  
> 📹 **Technical Details**: Light sources, shot types, lens specs, camera movements, color tone requirements.  
> 🎯 **Consistent Branding**: Updated preset names with WAN family branding for better organization.

* **2026/03/13**: **v2.2.4** 🎬 Critical I2V Timeline Fixes & NSFW Presets Optimization. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-240-20260313)]
> 🎬 **I2V Timeline (20s) Critical Fixes**: 
> - ✅ **Style Coherence**: Fixed AI changing anime→realism mid-sequence
> - ✅ **Character Stability**: Fixed characters disappearing/appearing incorrectly  
> - ✅ **Natural Lighting**: Fixed AI adding artificial lights not in image
> - ✅ **Timeline Structure**: Fixed continuous numbering (6,7,8...) instead of 0-5 restart
> - ✅ **Format Consistency**: Fixed missing parentheses and unwanted labels
> - 🔧 **All 8 NSFW Presets**: Complete specifications + emoji display restored
> - 📋 **Token Settings Guide**: Comprehensive workflow note for optimal parameters

* **2026/02/01**: **v2.0.5** Extended Storyboard preset added for WAN 2.2 format continuity. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-205-20260201)]
> [!NOTE]  
> 🎬 **Extended Storyboard**: New preset for seamless storyboard-to-storyboard generation with timeline format.  
> 🔄 **Continuity Focus**: Each paragraph repeats previous content for smooth transitions.  
> 🎯 **WAN 2.2 Compatible**: Same timeline structure and NSFW support as I2V preset.

* **2026/02/01**: **v2.0.4** Stability update - removed SageAttention for better compatibility and model output reliability. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-204-20260201)]
> [!NOTE]  
> 🔧 **Flash Attention 2**: Still available for 2-3x speedup on compatible hardware.  
> 🛡️ **Enhanced Stability**: Clean attention pipeline with SDPA as reliable fallback.

* **2026/02/01**: **v2.0.3** SageAttention compatibility fix for proper patching across transformer versions. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-203-20260201)]
> [!NOTE]  
> 🔧 **Critical Fix**: Resolved AttributeError preventing Flash Attention 2 from working with certain transformer versions.  
> ⚡ **Performance Restored**: 2-5x speedup now works correctly with 8-bit quantization on compatible hardware.

* **2026/02/01**: **v2.0.2** Enhanced model accessibility, improved custom prompt logic, and expanded NSFW content generation. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-202-20260201)]
> [!NOTE]  
> 🚀 **Free Abliterated Models**: Added token-free uncensored models as defaults for better accessibility.  
> 🔧 **Custom Prompt Fix**: Now combines with preset templates instead of replacing them across all nodes.  
> 📝 **Enhanced NSFW**: Comprehensive descriptions for adult content generation with detailed act specifications.  
> 🎬 **WAN 2.2 Priority**: Moved video generation preset to top position for faster workflow access.

* **2026/01/30**: **v2.0.1-enhanced** Added Flash Attention 2 support and WAN 2.2 integration. [[Update](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-201-enhanced-20260130)]
> [!NOTE]  
> 🚀 **Flash Attention 2**: 2-5x performance boost with 8-bit quantized attention for RTX 30+ GPUs.  
> 🎬 **WAN 2.2 Integration**: New specialized prompts for cinematic video generation - convert images/videos to 5-second timeline descriptions (I2V) or text to video (T2V) with professional scene direction.
> 
* **2025/12/22**: **v2.0.0** Added GGUF supported nodes and Prompt Enhancer nodes. [[Update](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-200-20251222)]
> [!IMPORTANT]  
> Install llama-cpp-python before running GGUF nodes [instructions](https://github.com/abetlen/llama-cpp-python)
> 
![600346260_122188475918461193_3763807942053883496_n](https://github.com/user-attachments/assets/bc9450d9-1695-452d-9e46-f05a4bf315de)
* **2025/11/10**: **v1.1.0** Runtime overhaul with attention-mode selector, flash-attn auto detection, smarter caching, and quantization/torch.compile controls in both nodes. [[Update](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-110-20251110)]
* **2025/10/31**: **v1.0.4** Custom Models Supported [[Update](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-104-20251031)]
* **2025/10/22**: **v1.0.3** Models list updated [[Update](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-103-20251022)]
* **2025/10/17**: **v1.0.0** Initial Release  
  * Support for Qwen3-VL series models.  
  * Automatic model downloading from Hugging Face.  
  * On-the-fly quantization (4-bit, 8-bit, FP16).  
  * Preset and Custom Prompt system for flexible and easy use.  
  * **Includes both a standard and an advanced node** for users of all levels.  
  * Hardware-aware safeguards for FP8 model compatibility.  
  * Image and Video (frame sequence) input support.  
  * "Keep Model Loaded" option for improved performance on sequential runs.  
  * **Seed parameter** for reproducible generation.

[![QwenVL_V1.0.0r](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/example_workflows/QWenVL.jpg)](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/example_workflows/QWenVL.json)

## **✨ Features**

[![Multimodal](https://img.shields.io/badge/Multimodal-Image%20%7C%20Video%20%7C%20Text-purple?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Models](https://img.shields.io/badge/Models-Qwen3%20%7C%20GGUF-blue?style=flat-square)](https://huggingface.co/Qwen)
[![Quantization](https://img.shields.io/badge/Quantization-4%20%7C%208%20%7C%2016%20bit-orange?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Performance](https://img.shields.io/badge/Performance-Flash%20Attention%20%7C%20SDPA-green?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![WAN2.2](https://img.shields.io/badge/WAN%202.2-Video%20Generation-red?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Caching](https://img.shields.io/badge/Caching-Smart%20%7C%20Persistent-yellow?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Bypass](https://img.shields.io/badge/Bypass-Prompt%20Persistence-green?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)

* **Standard & Advanced Nodes**: Includes a simple QwenVL node for quick use and a QwenVL (Advanced) node with fine-grained control over generation.  
* **Prompt Enhancers**: Dedicated text-only prompt enhancers for both HF and GGUF backends.  
* **Preset & Custom Prompts**: Choose from a list of convenient preset prompts or write your own for full control. Custom prompts now combine with preset templates for enhanced flexibility.  
* **Smart Prompt Caching**: Automatic caching system prevents regeneration of identical prompts, dramatically improving performance for repeated inputs. Cache persists across ComfyUI restarts.  
* **🎛️ Bypass Mode**: New `bypass_mode` parameter allows maintaining previously generated prompts without regeneration. Generate once, then enable bypass mode to preserve prompts while changing inputs. Zero resource usage in bypass mode.  
* **Fixed Seed Mode**: Set seed = 1 to ignore image/video changes and maintain consistent prompts regardless of media variations. Perfect for stable workflow outputs.  
* **WAN 2.2 Integration**: Specialized prompts for WAN 2.2 I2V (image-to-video) and T2V (text-to-video) generation with professional cinematography specifications and cinematic timeline structure. I2V preset prioritized for faster workflow access.  
* **Professional Cinematography**: All WAN 2.2 presets include comprehensive technical specifications - light sources, shot types, lens specifications, camera movements, and color tone requirements for professional video generation.  
* **Extended Storyboard**: New preset for seamless storyboard-to-storyboard generation with WAN 2.2 format compatibility, continuity focus, and professional cinematography details.  
* **WAN Family Branding**: Consistent naming across all WAN 2.2 presets for better organization and workflow clarity.  
* **Free Abliterated Models**: Default models include token-free uncensored options (Qwen3-4B-abliterated-TIES, Qwen3-8B-abliterated-TIES) for immediate accessibility.  
* **Multi-Model Support**: Easily switch between various official Qwen-VL models with smart 4B-first ordering for VRAM efficiency.  
* **Automatic Model Download**: Models are downloaded automatically on first use.  
* **Smart Quantization**: Balance VRAM and performance with 4-bit, 8-bit, and FP16 options. 8-bit quantization enabled by default for optimal accessibility.  
* **Optimized Attention**: Clean attention pipeline with Flash Attention 2 support and stable SDPA fallback. No complex patching that could interfere with model output.  
* **Hardware-Aware**: Automatically detects GPU capabilities and prevents errors with incompatible models (e.g., FP8).  
* **Reproducible Generation**: Use the seed parameter to get consistent outputs, with Fixed Seed Mode for ultimate stability.  
* **Memory Management**: "Keep Model Loaded" option to retain the model in VRAM for faster processing.  
* **Image & Video Support**: Accepts both single images and video frame sequences as input.  
* **Robust Error Handling**: Provides clear error messages for hardware or memory issues.  
* **Clean Console Output**: Minimal and informative console logs during operation.

## **🚀 Installation**

1. Clone this repository to your ComfyUI/custom_nodes directory:  
   ```
   cd ComfyUI/custom_nodes  
   git clone https://github.com/huchukato/ComfyUI-QwenVL-Mod.git
   ```
2. Install the required dependencies:  
   ```
   cd ComfyUI/custom_nodes/ComfyUI-QwenVL-Mod  
   pip install -r requirements.txt
   ```

3. Restart ComfyUI.

### **Optional: Flash Attention 2 Installation**

For 2-3x performance boost with compatible GPUs:

```bash
# Install Flash Attention 2 (recommended)
pip install flash-attn --no-build-isolation

# Or compile from source
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install
```

**Requirements for Flash Attention 2:**
- NVIDIA GPU with capability >= 8.6 (RTX 20/30/40/50 series)
- CUDA >= 12.0
- PyTorch >= 2.3.0

See [Flash Attention 2 section](#-flash-attention-2-performance-boost) for details.

## **🧭 Node Overview**

### **Transformers (HF) Nodes**
- **QwenVL**: Quick vision-language inference (image/video + preset/custom prompts).  
- **QwenVL (Advanced)**: Full control over sampling, device, and performance settings.  
- **QwenVL Prompt Enhancer**: Text-only prompt enhancement (supports both Qwen3 text models and QwenVL models in text mode).  

### **GGUF (llama.cpp) Nodes**
- **QwenVL (GGUF)**: GGUF vision-language inference.  
- **QwenVL (GGUF Advanced)**: Extended GGUF controls (context, GPU layers, etc.).  
- **QwenVL Prompt Enhancer (GGUF)**: GGUF text-only prompt enhancement.  

## **🧩 GGUF Nodes (llama.cpp backend)**

This repo includes **GGUF** nodes powered by `llama-cpp-python` (separate from the Transformers-based nodes).

- **Nodes**: `QwenVL (GGUF)`, `QwenVL (GGUF Advanced)`, `QwenVL Prompt Enhancer (GGUF)`
- **Model folder** (default): `ComfyUI/models/llm/GGUF/` (configurable via `gguf_models.json`)
- **Vision requirement**: install a vision-capable `llama-cpp-python` wheel that provides `Qwen3VLChatHandler` / `Qwen25VLChatHandler`  
  See [llama-cpp-python install guide](https://github.com/abetlen/llama-cpp-python)

## **🗂️ Config Files**

- **HF models**: `hf_models.json`  
  - `hf_vl_models`: vision-language models (used by QwenVL nodes).  
  - `hf_text_models`: text-only models (used by Prompt Enhancer).  
- **GGUF models**: `gguf_models.json`  
- **System prompts**: `presets/*.json` — one file per family (VL presets + prompt-enhancer styles); a user-created `AILab_System_Prompts.json` is still honored as an overlay.  

## **📥 Download Models**

The models will be automatically downloaded on first use. If you prefer to download them manually, place them in the ComfyUI/models/LLM/Qwen-VL/ directory.

### **HF Vision Models (Qwen-VL)**
| Model | Link |
| :---- | :---- |
| Qwen3-VL-2B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| Qwen3-VL-2B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking) |
| Qwen3-VL-2B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-FP8) |
| Qwen3-VL-2B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking-FP8) |
| Qwen3-VL-4B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| Qwen3-VL-4B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) |
| Qwen3-VL-4B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8) |
| Qwen3-VL-4B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-FP8) |
| Qwen3-VL-8B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| Qwen3-VL-8B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) |
| Qwen3-VL-8B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8) |
| Qwen3-VL-8B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking-FP8) |
| Qwen3-VL-32B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) |
| Qwen3-VL-32B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking) |
| Qwen3-VL-32B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct-FP8) |
| Qwen3-VL-32B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking-FP8) |

### **HF Text Models (Qwen3)**
| Model | Link |
| :---- | :---- |
| Qwen3-0.6B | [Download](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-4B-Instruct-2507 | [Download](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| qwen3-4b-Z-Image-Engineer | [Download](https://huggingface.co/BennyDaBall/qwen3-4b-Z-Image-Engineer) |

### **GGUF Models (Manual Download)**
| Group | Model | Repo | Alt Repo | Model Files | MMProj |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Qwen text (GGUF) | Qwen3-4B-GGUF | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) |  | Qwen3-4B-Q4_K_M.gguf, Qwen3-4B-Q5_0.gguf, Qwen3-4B-Q5_K_M.gguf, Qwen3-4B-Q6_K.gguf, Qwen3-4B-Q8_0.gguf |  |
| Qwen-VL (GGUF) | Qwen3-VL-4B-Instruct-GGUF | [Qwen/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) |  | Qwen3VL-4B-Instruct-F16.gguf, Qwen3VL-4B-Instruct-Q4_K_M.gguf, Qwen3VL-4B-Instruct-Q8_0.gguf | mmproj-Qwen3VL-4B-Instruct-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-8B-Instruct-GGUF | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) |  | Qwen3VL-8B-Instruct-F16.gguf, Qwen3VL-8B-Instruct-Q4_K_M.gguf, Qwen3VL-8B-Instruct-Q8_0.gguf | mmproj-Qwen3VL-8B-Instruct-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-4B-Thinking-GGUF | [Qwen/Qwen3-VL-4B-Thinking-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-GGUF) |  | Qwen3VL-4B-Thinking-F16.gguf, Qwen3VL-4B-Thinking-Q4_K_M.gguf, Qwen3VL-4B-Thinking-Q8_0.gguf | mmproj-Qwen3VL-4B-Thinking-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-8B-Thinking-GGUF | [Qwen/Qwen3-VL-8B-Thinking-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking-GGUF) |  | Qwen3VL-8B-Thinking-F16.gguf, Qwen3VL-8B-Thinking-Q4_K_M.gguf, Qwen3VL-8B-Thinking-Q8_0.gguf | mmproj-Qwen3VL-8B-Thinking-F16.gguf |

## **📖 Usage**

### **Basic Usage**

1. Add the **"QwenVL"** node from the 🧪AILab/QwenVL category.  
2. Select the **model\_name** you wish to use.  
3. Connect an image or video (image sequence) source to the node.  
4. Write your prompt using the preset or custom field.  
5. Run the workflow.

### **Advanced Usage**

For more control, use the **"QwenVL (Advanced)"** node. This gives you access to detailed generation parameters like temperature, top\_p, beam search, and device selection.

## **⚙️ Parameters**

| Parameter | Description | Default | Range | Node(s) |
| :---- | :---- | :---- | :---- | :---- |
| **model\_name** | The Qwen-VL model to use. | Qwen3-VL-4B-Instruct | \- | Standard & Advanced |
| **quantization** | On-the-fly quantization. Ignored for pre-quantized models (e.g., FP8). | 8-bit (Balanced) | 4-bit, 8-bit, None | Standard & Advanced |
| **preset\_prompt** | A selection of pre-defined prompts for common tasks. | "Describe this..." | Any text | Standard & Advanced |
| **custom\_prompt** | Overrides the preset prompt if provided. |  | Any text | Standard & Advanced |
| **max\_tokens** | Maximum number of new tokens to generate. | 1024 | 64-2048 | Standard & Advanced |
| **keep\_model\_loaded** | Keep the model in VRAM for faster subsequent runs. | True | True/False | Standard & Advanced |
| **seed** | A seed for reproducible results. | 1 | 1 \- 2^64-1 | Standard & Advanced |
| **temperature** | Controls randomness. Higher values \= more creative. (Used when num\_beams is 1). | 0.6 | 0.1-1.0 | Advanced Only |
| **top\_p** | Nucleus sampling threshold. (Used when num\_beams is 1). | 0.9 | 0.0-1.0 | Advanced Only |
| **num\_beams** | Number of beams for beam search. \> 1 disables temperature/top\_p sampling. | 1 | 1-10 | Advanced Only |
| **repetition\_penalty** | Discourages repeating tokens. | 1.2 | 0.0-2.0 | Advanced Only |
| **frame\_count** | Number of frames to sample from the video input. | 16 | 1-64 | Advanced Only |
| **device** | Override automatic device selection. | auto | auto, cuda, cpu | Advanced Only |
| **attention_mode** | Attention backend for performance optimization. | auto | auto, flash_attention_2, sdpa | Standard & Advanced |

### **💡 Quantization Options**

| Mode | Precision | Memory Usage | Speed | Quality | Recommended For |
| :---- | :---- | :---- | :---- | :---- | :---- |
| None (FP16) | 16-bit Float | High | Fastest | Best | High VRAM GPUs (16GB+) |
| 8-bit (Balanced) | 8-bit Integer | Medium | Fast | Very Good | Balanced performance (8GB+) |
| 4-bit (VRAM-friendly) | 4-bit Integer | Low | Slower\* | Good | Low VRAM GPUs (\<8GB) |

\* **Note on 4-bit Speed**: 4-bit quantization significantly reduces VRAM usage but may result in slower performance on some systems due to the computational overhead of real-time dequantization.

### **⚡ Attention Mode Options**

| Mode | Description | Speed | Memory | Requirements |
| :---- | :---- | :---- | :---- | :---- |
| **auto** | Automatically selects Flash Attention 2 if available, falls back to SDPA | Fast | Medium | flash-attn package |
| **flash_attention_2** | Uses Flash Attention v2 for optimal performance | Fastest | Low | flash-attn + CUDA GPU |
| **sdpa** | PyTorch native Scaled Dot Product Attention | Medium | Medium | PyTorch 2.0+ |

**Flash Attention 2 Requirements:**
- NVIDIA GPU with capability >= 8.6 (RTX 20/30/40/50 series)
- CUDA >= 12.0
- PyTorch >= 2.3.0
- flash-attn package installed

### **🤔 Setting Tips**

| Setting | Recommendation |
| :---- | :---- |
| **Model Choice** | For most users, Qwen3-VL-4B-Instruct is a great starting point. If you have a 40-series GPU, try the \-FP8 version for better performance. |
| **Memory Mode** | Keep keep\_model\_loaded enabled (True) for the best performance if you plan to run the node multiple times. Disable it only if you are running out of VRAM for other nodes. |
| **Quantization** | Start with the default 8-bit. If you have plenty of VRAM (\>16GB), switch to None (FP16) for the best speed and quality. If you are low on VRAM, use 4-bit. |
| **Performance** | The first time a model is loaded with a specific quantization, it may be slow. Subsequent runs (with keep\_model\_loaded enabled) will be much faster. |
| **Attention Mode** | Use "flash_attention_2" for 2-3x speedup if you have compatible GPU. Otherwise use "auto" for automatic selection. |

## **🧠 About Model**

This node utilizes the Qwen-VL series of models, developed by the Qwen Team at Alibaba Cloud. These are powerful, open-source large vision-language models (LVLMs) designed to understand and process both visual and textual information, making them ideal for tasks like detailed image and video description.

## **⚡ Flash Attention 2 Performance Boost**

This integration includes support for **Flash Attention 2**, a cutting-edge attention implementation that provides significant performance improvements:

### **🚀 Performance Gains**

| Model | Flash Attention 2 | Speedup |
|-------|----------------|---------|
| Qwen3-VL-4B | 100% | 150-250% | 1.5-2.5x |

### **🎯 How to Use**

1. **Install Flash Attention 2** (see [Installation](#-optional-flash-attention-2-installation))
2. **Select "flash_attention_2"** in the `attention_mode` parameter
3. **Run your workflow** - the system automatically applies the optimization

### **🔧 Technical Details**

- **Implementation**: Uses optimized attention kernels for better memory efficiency
- **Compatibility**: Works with all quantization modes (4-bit, 8-bit, FP16)
- **Integration**: Seamlessly integrates with existing workflows
- **Fallback**: Automatically falls back to SDPA if Flash Attention 2 is not available

### **📋 Requirements Checklist**

- [ ] flash-attn package installed
- [ ] Sufficient VRAM for your chosen model
- [ ] Compatible GPU (RTX 20 series or newer)

### **🐛 Troubleshooting**

**Flash Attention 2 not working?**
```bash
# Check installation
python -c "import flash_attn; print('Flash Attention 2 available')"

# Check GPU capability
python -c "import torch; print(f'GPU capability: {torch.cuda.get_device_capability()}')"
```

**Common Problems:**
- **"Flash Attention 2 not available"**: Install the package and check GPU compatibility
- **"CUDA not available"**: Ensure you have installed PyTorch compatible CUDA
- **"GPU capability insufficient"**: Flash Attention 2 requires RTX 20 series or newer

### **📚 References**

- [Flash Attention 2 GitHub](https://github.com/Dao-AILab/flash-attention)
- [Flash Attention 2 Paper](https://arxiv.org/abs/2308.06711)
- [Performance Benchmarks](https://github.com/Dao-AILab/flash-attention#performance)

## **🎬 WAN 2.2 Integration**

This enhanced version includes specialized prompts for **WAN 2.2** video generation, supporting both I2V (image-to-video) and T2V (text-to-video) workflows.

### **🎯 Available WAN 2.2 Prompts**

| Prompt Type | Use Case | Input | Output | Location |
|:---|:---|:---|:---|:---|
| **🍿 Wan 2.2 I2V** | Image-to-Video | Image + Text | 5-second cinematic timeline | QwenVL nodes |
| **🍿 Wan 2.2 T2V** | Text-to-Video | Text only | 5-second cinematic timeline | Prompt Enhancer nodes |

### **⚡ Features**

- **Cinematic Timeline Structure**: 5-second videos with second-by-second descriptions
- **Multilingual Support**: Italian/English input → English optimized output
- **Professional Scene Description**: Film-style direction including lighting, camera, composition
- **NSFW Handling**: Appropriate content filtering and description
- **WAN 2.2 Optimization**: Specifically formatted for best video generation results

### **📝 Output Format Example**

```
(At 0 seconds: A young woman stands facing a rack of clothes...)
(At 1 second: The blouse falls to the floor around her feet...)
(At 2 seconds: She reaches out with her right hand...)
(At 3 seconds: She turns her body slightly towards the mirror...)
(At 4 seconds: Lifting the hanger, she holds the dark fabric...)
(At 5 seconds: A subtle, thoughtful expression crosses her face...)
```

### **🔧 Usage**

1. **For I2V**: Use "🍿 Wan 2.2 I2V" preset in QwenVL nodes with image input
2. **For T2V**: Use "🍿 Wan 2.2 T2V" style in Prompt Enhancer nodes with text only
3. **For Storyboard**: Use "🍿 Wan Extended Storyboard" for seamless scene continuity
4. **For General Video**: Use "🎥 Wan Cinematic Video" for professional single-scene descriptions

### **🎨 Best Practices**

- Provide clear, descriptive input for better scene interpretation
- Use specific camera and lighting directions when possible
- Include mood and atmosphere details for cinematic results
- Leverage professional cinematography specs for optimal video quality
- The system automatically handles timeline optimization for WAN 2.2 presets

## **🎬 LTX 2.3 Integration**

This version includes new specialized presets for **LTX 2.3** video generation, supporting both I2V (image-to-video) and T2V (text-to-video) workflows with official prompting guides.

### **🎯 Available LTX 2.3 Prompts**

| Prompt Type | Use Case | Input | Output | Location |
|:---|:---|:---|:---|:---|
| **🎥 LTX 2.3 NSFW I2V** | Image-to-Video | Image + Text | Description of changes | QwenVL nodes |
| **🎥 LTX 2.3 NSFW T2V** | Text-to-Video | Text only | Complete scene description | Prompt Enhancer nodes |

### **⚡ Features**

- **Official Prompting Guide**: Core Actions, Visual Details, Audio for optimized generation
- **Multilingual Support**: Input in any language → English optimized output
- **Simplified Format**: No timeline, single fluid paragraph max 200 words
- **Professional Scene Description**: Film-style direction including lighting, camera, composition
- **NSFW Handling**: Full NSFW support for both presets
- **LTX 2.3 Optimization**: Specifically formatted for best video generation results

### **📝 Output Format Example**

```
A woman in a red dress walks slowly through a sunlit garden, her hands gently brushing against blooming roses as golden afternoon light filters through the leaves, creating dappled patterns on her flowing fabric while the camera follows her graceful movement with a smooth tracking shot.
```

### **🔧 Usage**

1. **For I2V**: Use "🎥 LTX 2.3 NSFW I2V" preset in QwenVL nodes with image input
2. **For T2V**: Use "🎥 LTX 2.3 NSFW T2V" style in Prompt Enhancer nodes with text only
3. **Prompting Guide**: Follow Core Actions, Visual Details, Audio for optimal results

### **🎨 Best Practices**

- Describe events and actions as they occur over time
- Include all visual details you want to appear in the video
- Describe sounds and dialogue needed for the scene
- Keep descriptions literal and precise
- Think like a film director describing a shot list

## **🗺️ Roadmap**

### **✅ Completed (v2.0.7)**

* ✅ Support for Qwen3-VL models.  
* ✅ GGUF backend support for faster inference.  
* ✅ Prompt Enhancer nodes for text-only workflows.  
* ✅ Flash Attention 2 integration for 2-3x performance boost.  
* ✅ WAN 2.2 I2V and T2V video generation prompts.  
* ✅ Extended Storyboard preset for scene continuity.  
* ✅ Professional cinematography specifications for all WAN 2.2 presets.  
* ✅ WAN family branding and consistent naming.  
* ✅ Extended Storyboard preset for seamless continuity generation.  
* ✅ Free abliterated models without token requirements.  
* ✅ Enhanced custom prompt logic across all nodes.  
* ✅ Comprehensive NSFW content generation support.  
* ✅ Optimized model ordering and quantization defaults.  
* ✅ Clean attention pipeline with SDPA stability.  
* ✅ Removed complexity for better model output reliability.  
* ✅ Smart prompt caching system for performance optimization.  
* ✅ Fixed Seed Mode for stable outputs regardless of media variations.  
* ✅ Persistent cache across ComfyUI restarts.  
* ✅ Code maintenance updates for future compatibility.

## **🙏 Credits**

* **Qwen Team**: [Alibaba Cloud](https://github.com/QwenLM) - For development and open-source powerful Qwen-VL models.  
* **ComfyUI**: [comfyanonymous](https://github.com/comfyanonymous/ComfyUI) - For incredible and extensible ComfyUI platform.  
* **llama-cpp-python**: [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) - GGUF backend with vision support used by GGUF nodes.  
* **GenorTG**: [GenorTG/ComfyUI-Genor-QwenVL-Mod](https://github.com/GenorTG/ComfyUI-Genor-QwenVL-Mod) - For innovative memory management improvements including `unload_after_run` parameter and prompt cache optimizations that prevent OOM errors in multi-node workflows.
* **Deaquay**: [Deaquay/ComfyUI-Qwen3.5-Uncensored](https://github.com/Deaquay/ComfyUI-Qwen3.5-Uncensored) - For automatic local model discovery (GGUF and HF auto-scan with extra_model_paths.yaml support), Qwen3.5 architecture detection, and the VRAM headroom and image-handling fixes ported in v2.4.
* **ComfyUI Integration**: [1038lab](https://github.com/1038lab) - Developer of this custom node.

## **👥 Author**

- **huchukato**
  - 🐙 [GitHub](https://github.com/huchukato)
  - 🐦 [X (Twitter)](https://twitter.com/huchukato)
  - 🎨 [Civitai](https://civitai.com/user/huchukato) - Check out my AI art models!

## **📜 License**

This repository code is released under [GPL-3.0 License](LICENSE).
