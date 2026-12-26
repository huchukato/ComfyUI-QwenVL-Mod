import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { injectForgeTheme, fxEl, fxGroupWidgets, fxHideWidget, fxDOMPanel, fxAccentButton, fxMenu } from "./forge_ui.js";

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
    // Stale widget-converted inputs (the old `prompt`, any COMBO socket left
    // by widget-to-input experiments) get dropped wherever they appear —
    // duplicated/pasted nodes carry them.
    for (let i = (node.inputs ?? []).length - 1; i >= 0; i--) {
        if (node.inputs[i].widget || node.inputs[i].name === "prompt") node.removeInput(i);
    }
    normalizeOutputs(node);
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
    // removeInput() does not shift link.target_slot for later inputs —
    // rebuild every slot mapping after any stale-slot removal.
    reindexLinks(node);
}

// Load-time repair: deserialized saves can carry unlinked holes in the image
// run or non-image inputs (video, prompt) sitting inside it — both render as
// phantom slots and shift the visible link targets. Linked image slots keep
// their order and renumber to image, image2..N; one empty trailing slot;
// every other input (video, …) goes back to the tail.
function normalizeImageInputs(node) {
    const inputs = node.inputs ?? [];
    const isImg = (i) => IMAGE_SLOT.test(i.name ?? "");
    // `prompt` was a short-lived experiment — stale copies in old saves get
    // dropped, linked or not, like any widget-converted input socket
    // (removeInput disconnects the wire cleanly).
    for (let i = inputs.length - 1; i >= 0; i--) {
        if (inputs[i].widget || inputs[i].name === "prompt") node.removeInput(i);
    }
    const kept = inputs.filter((i) => isImg(i) && i.link != null);
    const rest = inputs.filter((i) => !isImg(i));
    kept.forEach((inp, i) => {
        inp.name = i === 0 ? "image" : `image${i + 1}`;
    });
    node.inputs = [...kept, ...rest];
    if (kept.length < MAX_IMAGES) {
        node.addInput(kept.length === 0 ? "image" : `image${kept.length + 1}`, "IMAGE");
        const added = node.inputs.pop();
        node.inputs.splice(kept.length, 0, added);
    }
    normalizeOutputs(node);
    reindexLinks(node);
}

function syncWhenIdle(node) {
    if (!app.configuringGraph) return normalizeImageInputs(node);
    let tries = 0;
    const t = setInterval(() => {
        if (!app.configuringGraph || ++tries > 600) {
            clearInterval(t);
            if (!app.configuringGraph) normalizeImageInputs(node);
        }
    }, 50);
}

// Saves and duplicated nodes can carry stale outputs that no longer exist —
// COMBO sockets left by widget-to-output experiments: drop them and renumber
// origin_slot for every link that sat after.
const VALID_OUT = /^(prompt|duration)$/;
function normalizeOutputs(node) {
    let dirty = false;
    for (let i = (node.outputs ?? []).length - 1; i >= 0; i--) {
        if (!VALID_OUT.test(node.outputs[i].name ?? "")) {
            node.removeOutput(i);
            dirty = true;
        }
    }
    if (!dirty) return;
    node.outputs.forEach((o, i) => {
        (o.links ?? []).forEach((id) => {
            const l = node.graph?.links?.[id];
            if (l) l.origin_slot = i;
        });
    });
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function shortModel(v) {
    return (v || "").replace(/^(GGUF|HF): /, "").replace(/\.gguf$/i, "");
}

function buildFace(node) {
    const syncs = [];

    const field = (label, ...els) => {
        const c = fxEl("div", "fx-col");
        c.append(fxEl("div", "fx-face-label", label), ...els);
        return c;
    };

    // Styled combo mirroring a hidden widget — opens the zoom-aware menu.
    const combo = (w, mkItems, mkLabel) => {
        const b = fxEl("button", "fx-field fx-combo");
        b.type = "button";
        const paint = () => { b.textContent = mkLabel(w.value); b.title = w.value ?? ""; };
        b.onclick = (e) => {
            e.stopPropagation();
            fxMenu(b, mkItems(), w.value, (v) => { w.value = v; w.callback?.(v); paint(); });
        };
        syncs.push(paint);
        paint();
        return b;
    };

    const root = fxEl("div", "fx-panel fx-face");

    // ── head: model + seed ─────────────────────────────────────────
    const head = fxEl("div", "fx-face-head");
    const modelW = findWidget(node, "model_name");
    // Model list grouped by source + quant — "GGUF · Q4_K_M" families, "HF"
    // for safetensors. Same menu-group pattern as preset families below.
    const QUANT = /[._-](IQ\d+_[A-Z]+|Q\d+_K_[SML]|Q\d+_K|Q\d+_\d+|BF16|FP16|F16|FP8|F32)\s*$/i;
    head.append(field("Model", combo(modelW,
        () => {
            const fams = new Map();
            for (const v of modelW.options.values) {
                const gguf = /^GGUF:/i.test(v) || /\.gguf$/i.test(v);
                const q = shortModel(v).match(QUANT);
                const fam = gguf ? `GGUF · ${q ? q[1].toUpperCase() : "other"}` : "HF";
                if (!fams.has(fam)) fams.set(fam, []);
                fams.get(fam).push({ key: v, label: shortModel(v), title: v, group: fam });
            }
            return [...fams.values()].flat();
        },
        (v) => shortModel(v))));

    const seedW = findWidget(node, "seed");
    const seedIn = fxEl("input", "fx-field fx-face-seed");
    seedIn.type = "number";
    seedIn.title = "seed";
    syncs.push(() => {
        if (document.activeElement !== seedIn) seedIn.value = seedW.value ?? 0;
    });
    seedIn.addEventListener("change", () => {
        seedW.value = Number(seedIn.value);
        seedW.callback?.(seedW.value);
    });

    const seedCol = field("Seed", seedIn);
    seedCol.style.flex = "0 0 auto";
    const ctrlW = findWidget(node, "control_after_generate");
    if (ctrlW?.options?.values) {
        seedCol.append(combo(ctrlW, () => ctrlW.options.values, (v) => v));
    }
    head.append(seedCol);
    root.append(head);

    // ── preset + camera ────────────────────────────────────────────
    const row2 = fxEl("div", "fx-face-head");
    const FACE_LABELS = { preset_prompt: "Preset", camera_tag: "Camera tag", style_tag: "Style tag" };
    for (const name of ["preset_prompt", "camera_tag", "style_tag"]) {
        const w = findWidget(node, name);
        if (!w) continue;
        // Preset families ("Family › name") become menu groups.
        const mkItems = name === "preset_prompt"
            ? () => {
                const fams = new Map();
                for (const v of w.options.values) {
                    const i = v.indexOf(" › ");
                    const fam = i >= 0 ? v.slice(0, i) : "Other";
                    if (!fams.has(fam)) fams.set(fam, []);
                    fams.get(fam).push({ key: v, label: i >= 0 ? v.slice(i + 3) : v, group: fam });
                }
                return [...fams.values()].flat();
            }
            : () => w.options.values;
        row2.append(field(FACE_LABELS[name], combo(w, mkItems, (v) => v)));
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
    root.querySelector(".fx-section-head")?.append(fxAccentButton(node, root));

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
            // Forge look: muted violet header + dark body.
            this.color = "#342b63";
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
            this.color = "#342b63";
            this.bgcolor = "#10101b";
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

    loadedGraphNode(node) {
        if (FACE_NODES.has(node?.comfyClass)) syncWhenIdle(node);
    },
});
