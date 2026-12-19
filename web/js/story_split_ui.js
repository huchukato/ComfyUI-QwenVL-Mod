import { app } from "../../../scripts/app.js";
import { injectForgeTheme, fxEl, fxDOMPanel } from "./forge_ui.js";

// Story Split: after execution, render the 4 prompts inside the node itself
// (replaces the need for an external Show Text node downstream).
app.registerExtension({
    name: "qwenvl.story_split_ui",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "StorySplitNode") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = onNodeCreated?.apply(this, arguments);
            injectForgeTheme();
            const root = fxEl("div", "fx-panel fx-face");
            const out = fxEl("div", "fx-output");
            out.textContent = "(run the node to see the 4 split prompts)";
            root.append(out);
            fxDOMPanel(this, "story_split_view", root);
            this.__fxSplit = out;
            return ret;
        };
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (!message?.split_prompts || !this.__fxSplit) return;
            const parts = message.split_prompts ?? [];
            const debug = message.debug ?? "";
            this.__fxSplit.textContent =
                parts.map((p, i) => `── prompt_${i + 1} ──\n${p || "(empty)"}`).join("\n\n") +
                (debug ? `\n\n${debug}` : "");
        };
    },
});
