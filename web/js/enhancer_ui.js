import { app } from "/scripts/app.js";
import { injectForgeTheme, fxEl, fxGroupWidgets } from "./forge_ui.js";

// Forge UI pass for the QwenVL nodes: the rarely-touched inference/backend
// knobs collapse into styled sections — Pixaroma-style clean node body,
// ForgeHub palette. Values still serialize into the workflow.

const LAYOUTS = {
    QwenVL_Unified: [
        ["Advanced", ["max_tokens", "keep_model_loaded", "seed", "keep_last_prompt", "passthrough"]],
    ],
    QwenVL_Unified_Advanced: [
        ["Generation", ["max_tokens", "temperature", "top_p", "repetition_penalty", "num_beams", "seed", "keep_last_prompt", "passthrough"]],
        ["Backend", ["device", "quantization", "attention_mode", "use_torch_compile", "keep_model_loaded", "ctx", "n_batch", "gpu_layers", "image_max_tokens", "top_k", "pool_size", "frame_count"]],
    ],
    QwenVL_Unified_PromptEnhancer: [
        ["Advanced", ["max_tokens", "temperature", "top_p", "repetition_penalty", "english_output", "device", "quantization", "attention_mode", "use_torch_compile", "keep_model_loaded", "seed", "keep_last_prompt", "passthrough"]],
    ],
    AILab_QwenVL_PromptEnhancer: [
        ["Advanced", ["max_tokens", "temperature", "top_p", "repetition_penalty", "english_output", "device", "quantization", "attention_mode", "use_torch_compile", "keep_model_loaded", "seed", "keep_last_prompt", "passthrough"]],
    ],
    AILab_QwenVL_GGUF_PromptEnhancer: [
        ["Advanced", ["max_tokens", "temperature", "top_p", "repetition_penalty", "english_output", "device", "quantization", "attention_mode", "use_torch_compile", "keep_model_loaded", "seed", "keep_last_prompt", "passthrough"]],
    ],
};

app.registerExtension({
    name: "huchukato.forgeui.enhancer",

    beforeRegisterNodeDef(nodeType, nodeData) {
        const layout = LAYOUTS[nodeData.name];
        if (!layout) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = origCreated?.apply(this, arguments);
            injectForgeTheme();

            const panel = fxEl("div", "fx-panel");
            const refreshes = layout.map(([title, names], i) =>
                fxGroupWidgets(this, panel, title,
                    i === 0
                        ? names.concat((this.widgets ?? [])
                            .filter((w) => w.name === "control_after_generate")
                            .map((w) => w.name))
                        : names)
            );
            this.addDOMWidget("forge_advanced", "fxPanel", panel, {
                serialize: false,
                hideOnZoom: false,
            });
            this.__fxRefresh = () => refreshes.forEach((r) => r());
            requestAnimationFrame(() => this.setSize(this.computeSize()));
            return ret;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const ret = origConfigure?.apply(this, arguments);
            this.__fxRefresh?.();
            return ret;
        };
    },
});
