import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { injectForgeTheme, fxEl, fxGroupWidgets, fxHideWidget, fxDOMPanel } from "./forge_ui.js";

// Forge face for QwenVL_Unified: a single in-flow DOM body replaces the stock
// widget stack — same discipline as Pixaroma's faces, but everything stays in
// the widget flow so the Classic and Nodes 2.0 renderers draw it identically.
// Widgets stay alive underneath (hidden) so workflows serialize unchanged.

const FACE_NODES = new Set(["QwenVL_Unified"]);
const ADVANCED = ["frame_count", "max_tokens", "keep_model_loaded", "keep_last_prompt", "passthrough"];

// Growable reference-image slots, MiniMax-H3-style: always exactly one empty
// trailing image slot — connect it and the next appears, disconnect and the
// extras collapse. Slots beyond image3 ride into process() via **kwargs.
const MAX_IMAGES = 9;
const IMAGE_SLOT = /^image\d*$/;

function reindexLinks(node) {
    node.inputs.forEach((inp, idx) => {
        if (inp.link != null && node.graph?.links?.[inp.link]) {
            node.graph.links[inp.link].target_slot = idx;
        }
    });
}

function growImageInputs(node) {
    // Never mutate slots while a workflow is being deserialized: graph.links
    // isn't populated yet, so reindexLinks can't repair the shifted
    // target_slot indices and restored links land on the wrong input.
    if (app.configuringGraph) return;
    const slots = (node.inputs ?? []).filter((i) => IMAGE_SLOT.test(i.name ?? ""));
    for (let i = slots.length - 1; i > 0; i--) {
        if (slots[i].link == null && slots[i - 1].link == null) {
            node.removeInput(node.inputs.indexOf(slots[i]));
            slots.pop();
            reindexLinks(node);
        } else break;
    }
    const last = slots[slots.length - 1];
    if (last && last.link != null && slots.length < MAX_IMAGES) {
        node.addInput(`image${slots.length + 1}`, "IMAGE");
        // Keep `video` last: move the new slot above it and fix link
        // target_slot indices for every input that shifted.
        const videoIdx = node.inputs.findIndex((i) => i.name === "video");
        if (videoIdx >= 0 && videoIdx < node.inputs.length - 1) {
            const added = node.inputs.pop();
            node.inputs.splice(videoIdx, 0, added);
            reindexLinks(node);
        }
    }
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function shortModel(v) {
    return (v || "").replace(/^(GGUF|HF): /, "").replace(/\.gguf$/i, "");
}

function buildFace(node) {
    const syncs = [];
    const bind = (w, el, get, set) => {
        syncs.push(() => set(w.value));
        el.addEventListener("change", () => { w.value = get(); w.callback?.(w.value); });
    };

    const field = (label, ...els) => {
        const c = fxEl("div", "fx-col");
        c.append(fxEl("div", "fx-face-label", label), ...els);
        return c;
    };

    const root = fxEl("div", "fx-panel fx-face");

    // ── head: model + seed ─────────────────────────────────────────
    const head = fxEl("div", "fx-face-head");
    const modelW = findWidget(node, "model_name");
    const modelSel = fxEl("select", "fx-field");
    for (const v of modelW.options.values) {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = shortModel(v);
        modelSel.append(o);
    }
    bind(modelW, modelSel, () => modelSel.value, (v) => { modelSel.value = v; });
    head.append(field("Model", modelSel));

    const seedW = findWidget(node, "seed");
    const seedIn = fxEl("input", "fx-field fx-face-seed");
    seedIn.type = "number";
    seedIn.title = "seed";
    bind(seedW, seedIn, () => Number(seedIn.value), (v) => { seedIn.value = v; });
    const seedRow = fxEl("div", "fx-face-head");
    seedRow.append(seedIn);

    const ctrlW = findWidget(node, "control_after_generate");
    if (ctrlW?.options?.values) {
        const ctrl = fxEl("select", "fx-field fx-face-seed");
        for (const v of ctrlW.options.values) {
            const o = document.createElement("option");
            o.value = o.textContent = v;
            ctrl.append(o);
        }
        bind(ctrlW, ctrl, () => ctrl.value, (v) => { ctrl.value = v; });
        seedRow.append(ctrl);
    }
    const seedCol = field("Seed", seedRow);
    seedCol.style.flex = "0 0 auto";
    head.append(seedCol);
    root.append(head);

    // ── preset + camera ────────────────────────────────────────────
    const row2 = fxEl("div", "fx-face-head");
    const FACE_LABELS = { preset_prompt: "Preset", camera_tag: "Camera tag", style_tag: "Style tag" };
    for (const name of ["preset_prompt", "camera_tag", "style_tag"]) {
        const w = findWidget(node, name);
        if (!w) continue;
        const sel = fxEl("select", "fx-field");
        if (name === "preset_prompt") {
            const groups = new Map();
            for (const v of w.options.values) {
                const fam = v.includes(" › ") ? v.split(" › ")[0] : "Other";
                if (!groups.has(fam)) {
                    const g = document.createElement("optgroup");
                    g.label = fam;
                    groups.set(fam, g);
                    sel.append(g);
                }
                const o = document.createElement("option");
                o.value = o.textContent = v;
                groups.get(fam).append(o);
            }
        } else {
            for (const v of w.options.values) {
                const o = document.createElement("option");
                o.value = o.textContent = v;
                sel.append(o);
            }
        }
        sel.title = name.replace(/_/g, " ");
        bind(w, sel, () => sel.value, (v) => { sel.value = v; });
        row2.append(field(FACE_LABELS[name], sel));
    }
    root.append(row2);

    // ── idea textarea ──────────────────────────────────────────────
    root.append(fxEl("div", "fx-face-label", "Your idea"));
    const promptW = findWidget(node, "prompt");
    const idea = fxEl("textarea", "fx-textarea");
    idea.placeholder = "what you want, in plain words";
    idea.addEventListener("input", () => { promptW.value = idea.value; });
    syncs.push(() => { idea.value = promptW.value ?? ""; });
    // TagForge's completer writes via setRangeText — no input event fires, so
    // the widget can lag behind. Serialize straight from the textarea instead.
    if (promptW) promptW.serializeValue = () => (promptW.value = idea.value);
    root.append(idea);

    // ── duration segments + frame count ────────────────────────────
    const segRow = fxEl("div", "fx-face-head");
    const durW = findWidget(node, "duration");
    const frameW = findWidget(node, "frame_count");
    if (durW?.options?.values) {
        const seg = fxEl("div", "fx-seg");
        const paint = () => {
            for (const b of seg.children) b.classList.toggle("on", b.dataset.v === durW.value);
        };
        for (const v of durW.options.values) {
            const b = fxEl("button", "", String(v));
            b.type = "button";
            b.dataset.v = v;
            b.onclick = () => { durW.value = v; durW.callback?.(v); paint(); };
            seg.append(b);
        }
        syncs.push(paint);
        segRow.append(seg);
    }
    root.append(segRow);

    // ── output ─────────────────────────────────────────────────────
    root.append(fxEl("div", "fx-face-label", "Prompt"));
    const out = fxEl("div", "fx-output");
    root.append(out);

    // ── action bar ─────────────────────────────────────────────────
    const bar = fxEl("div", "fx-bar");
    const status = fxEl("span", "fx-status");
    const setStatus = (t) => { status.textContent = t; };

    const genBtn = fxEl("button", "fx-btn primary", "Generate");
    genBtn.type = "button";
    const reroll = fxEl("button", "fx-btn", "Re-roll");
    reroll.type = "button";
    const copyBtn = fxEl("button", "fx-btn", "Copy");
    copyBtn.type = "button";
    const freeBtn = fxEl("button", "fx-btn", "Free VRAM");
    freeBtn.type = "button";

    const wired = () => (node.inputs || []).some((i) => i.link != null);

    const generate = async () => {
        out.classList.remove("fx-error");
        if (wired()) {
            setStatus("queued");
            app.queuePrompt(0, 1);
            return;
        }
        genBtn.disabled = reroll.disabled = true;
        setStatus("generating…");
        try {
            const r = await api.fetchApi("/qwenvl/generate", {
                method: "POST",
                body: JSON.stringify({
                    model_name: modelW.value,
                    preset_prompt: findWidget(node, "preset_prompt")?.value,
                    camera_tag: findWidget(node, "camera_tag")?.value,
                    style_tag: findWidget(node, "style_tag")?.value,
                    prompt: promptW.value,
                    max_tokens: findWidget(node, "max_tokens")?.value,
                    keep_model_loaded: findWidget(node, "keep_model_loaded")?.value,
                    seed: seedW.value,
                    keep_last_prompt: findWidget(node, "keep_last_prompt")?.value,
                    passthrough: findWidget(node, "passthrough")?.value,
                    duration: durW?.value,
                    frame_count: frameW?.value,
                }),
            });
            const data = await r.json();
            if (data.error) throw new Error(data.error);
            out.textContent = data.text || "";
            setStatus("");
        } catch (e) {
            out.classList.add("fx-error");
            out.textContent = String(e.message || e);
            setStatus("failed");
        } finally {
            genBtn.disabled = reroll.disabled = false;
        }
    };

    genBtn.onclick = generate;
    reroll.onclick = () => {
        seedW.value = Math.floor(Math.random() * 2 ** 32);
        syncs.forEach((s) => s());
        generate();
    };
    copyBtn.onclick = () => navigator.clipboard?.writeText(out.textContent || "");
    freeBtn.onclick = async () => {
        freeBtn.disabled = true;
        try {
            await api.fetchApi("/qwenvl/chat/unload", { method: "POST", body: JSON.stringify({ backend: "all" }) });
            setStatus("VRAM freed");
        } catch { setStatus("unload failed"); }
        freeBtn.disabled = false;
    };

    bar.append(reroll, copyBtn, freeBtn, fxEl("span", "fx-spacer"), status, genBtn);
    root.append(bar);

    // ── advanced ───────────────────────────────────────────────────
    const refreshAdv = fxGroupWidgets(node, root, "Advanced", ADVANCED);
    syncs.push(refreshAdv);

    return { root, sync: () => syncs.forEach((s) => s()), out };
}

app.registerExtension({
    name: "huchukato.forgeui.face",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!FACE_NODES.has(nodeData.name)) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = origCreated?.apply(this, arguments);
            injectForgeTheme();

            for (const w of this.widgets ?? []) fxHideWidget(w);
            const face = buildFace(this);
            fxDOMPanel(this, "forge_face", face.root);
            this.__fxFace = face;
            face.sync();
            growImageInputs(this);
            // Forge look: dark header + body, replacing the family's teal theme.
            this.color = "#181827";
            this.bgcolor = "#10101b";
            const minW = () => this.setSize([Math.max(this.size?.[0] ?? 0, 550), this.size?.[1] ?? 140]);
            minW();
            // Serialized workflows restore their saved size after
            // onNodeCreated — re-apply the minimum once configure finishes.
            const conf = this.onConfigure;
            this.onConfigure = function () {
                const r = conf?.apply(this, arguments);
                minW();
                return r;
            };
            return ret;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const ret = origConfigure?.apply(this, arguments);
            // No growImageInputs here: during deserialize graph.links isn't
            // populated yet, so shifting input slots leaves stale target_slot
            // indices — links land on the wrong input (the "IMAGE on duration"
            // bug). Serialized inputs are already in the right shape.
            this.__fxFace?.sync();
            return ret;
        };

        const origConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const ret = origConn?.apply(this, arguments);
            growImageInputs(this);
            return ret;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const ret = origExecuted?.apply(this, arguments);
            const text = Object.values(output ?? {}).flat()?.find((v) => typeof v === "string");
            if (text && this.__fxFace) this.__fxFace.out.textContent = text;
            return ret;
        };
    },
});
