import { app } from "/scripts/app.js";
import { injectForgeTheme, fxEl, fxGroupWidgets } from "./forge_ui.js";

// Forge UI pass for the prompt enhancers: the rarely-touched inference knobs
// collapse into a styled "Advanced" section — Pixaroma-style clean node body,
// ForgeHub palette. Visible: model, prompt, style, tags, duration.

const ENHANCER_NODES = new Set([
    "QwenVL_Unified_PromptEnhancer",
    "AILab_QwenVL_PromptEnhancer",
    "AILab_QwenVL_GGUF_PromptEnhancer",
]);

const ADVANCED = [
    "max_tokens", "temperature", "top_p", "repetition_penalty",
    "english_output", "device", "quantization", "attention_mode",
    "use_torch_compile", "keep_model_loaded", "seed",
    "keep_last_prompt", "passthrough",
];

app.registerExtension({
    name: "huchukato.forgeui.enhancer",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!ENHANCER_NODES.has(nodeData.name)) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = origCreated?.apply(this, arguments);
            injectForgeTheme();

            const panel = fxEl("div", "fx-panel");
            const refresh = fxGroupWidgets(this, panel, "Advanced", ADVANCED);
            this.addDOMWidget("forge_advanced", "fxPanel", panel, {
                serialize: false,
                hideOnZoom: false,
            });
            this.__fxRefresh = refresh;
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
