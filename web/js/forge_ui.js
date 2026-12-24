// ═══════════════════════════════════════════════════════════════════════════════
// Forge UI — shared look for huchukato node packs (ForgeHub brand).
// Copy this file + css/forge_theme.css verbatim into every pack's web/ and import
// from the pack's own js. No cross-pack imports: each install is self-contained.
// ═══════════════════════════════════════════════════════════════════════════════

const STYLE_ID = "forge-theme-css";

/** Inject forge_theme.css once. Call before building any .fx-* elements. */
export function injectForgeTheme() {
    if (document.getElementById(STYLE_ID)) return;
    const link = document.createElement("link");
    link.id = STYLE_ID;
    link.rel = "stylesheet";
    link.href = new URL("../css/forge_theme.css", import.meta.url).href;
    document.head.appendChild(link);
}

/**
 * Create a DOM widget whose layout height tracks its element, in both
 * renderers. getMinHeight is the framework's own mechanism (computeLayoutSize
 * reads it), so Classic and Nodes 2.0 allocate the right space without hacks.
 * The ResizeObserver re-runs node sizing whenever the element grows/shrinks.
 */
export function fxDOMPanel(node, name, el) {
    // Measure an inner wrapper: the renderer can stretch `el` to the allocated
    // height, so reading el.offsetHeight feeds back into layout. The inner
    // box always reports content height.
    const inner = document.createElement("div");
    inner.className = "fx-measure";
    while (el.firstChild) inner.appendChild(el.firstChild);
    el.appendChild(inner);
    const widget = node.addDOMWidget(name, "fxPanel", el, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => inner.offsetHeight + 8,
    });
    try { widget.serializeValue = () => undefined; } catch {}
    node.onResize = () => {
        if (node.__fxAuto) return;
        node.__fxUserResized = true;
        try {
            node.properties = node.properties ?? {};
            node.properties.__fxUserResized = true;
        } catch {}
    };
    const autoSet = (w, h) => {
        node.__fxAuto = true;
        try { node.setSize([w, h]); } finally { node.__fxAuto = false; }
    };
    const apply = () => {
        // Vue renderer: the DOM widget's slot height is read from the stretched
        // el.offsetHeight — feed computedHeight the real content height instead
        widget.computedHeight = inner.offsetHeight + 8;
        const size = node.computeSize();
        const cur = node.size?.[1] ?? 0;
        if (node.__fxH === undefined) {
            node.__fxH = size[1];
            if (!node.properties?.__fxUserResized && Math.abs(cur - size[1]) > 2) {
                autoSet(Math.max(node.size?.[0] ?? 0, size[0]), size[1]);
            }
            return;
        }
        const delta = size[1] - node.__fxH;
        if (Math.abs(delta) <= 2) return;
        const userResized = node.__fxUserResized || node.properties?.__fxUserResized;
        const extra = userResized ? Math.max(0, cur - node.__fxH) : 0;
        autoSet(Math.max(node.size?.[0] ?? 0, size[0]), size[1] + extra);
        node.__fxH = size[1];
        node.setDirtyCanvas?.(true, true);
    };
    new ResizeObserver(apply).observe(inner);
    requestAnimationFrame(apply);
    apply();
    return widget;
}

export function fxEl(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
}

/** Collapsible section: header + body. `setOpen` resizes the node it lives in. */
export function fxSection(node, title, { open = false } = {}) {
    const section = fxEl("div", "fx-section");
    const head = fxEl("button", "fx-section-head");
    const caret = fxEl("span", "fx-caret", "▶");
    head.append(caret, fxEl("span", "", title));
    const count = fxEl("span", "fx-count");
    head.append(count);
    const body = fxEl("div", "fx-section-body");
    section.append(head, body);

    const setOpen = (v) => {
        body.hidden = !v;
        caret.classList.toggle("open", v);
        requestAnimationFrame(() => {
            if (!node) return;
            const size = node.computeSize();
            const delta = size[1] - (node.__fxH ?? size[1]);
            const cur = node.size?.[1] ?? 0;
            const userResized = node.__fxUserResized || node.properties?.__fxUserResized;
            const extra = userResized ? Math.max(0, cur - node.__fxH) : 0;
            node.__fxAuto = true;
            try {
                node.setSize?.([Math.max(node.size?.[0] ?? 0, size[0]), size[1] + extra]);
            } finally { node.__fxAuto = false; }
            node.__fxH = size[1];
        });
    };
    head.onclick = () => setOpen(body.hidden);
    setOpen(open);
    return { el: section, body, head, count, setOpen };
}

/** Collapse a widget out of the node body (value still serializes). */
export function fxHideWidget(widget) {
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    const orig = widget.callback;
    widget.callback = function (...a) { return orig?.apply(this, a); };
    return widget;
}

const label = (w) => w.label || w.name?.replace(/_/g, " ");

/** Segmented pill bar mirroring a combo widget — edits write back to widget.value. */
export function fxSegBar(widget) {
    const seg = fxEl("div", "fx-seg");
    const sync = () => {
        for (const b of seg.children) b.classList.toggle("on", b.dataset.v === String(widget.value));
    };
    for (const v of widget.options?.values ?? []) {
        const b = fxEl("button", "", String(v));
        b.type = "button";
        b.dataset.v = String(v);
        b.onclick = () => { widget.value = v; widget.callback?.(v); sync(); };
        seg.append(b);
    }
    sync();
    return { el: seg, sync };
}

/** Styled mirror of a hidden widget — edits write back to widget.value. */
export function fxMirrorWidget(widget) {
    const row = fxEl("div", "fx-row");
    row.append(fxEl("span", "fx-label", label(widget)));
    const type = widget.type;
    let input, sync;

    if (type === "combo" || Array.isArray(widget.options?.values)) {
        input = fxEl("select", "fx-field");
        for (const v of widget.options.values) {
            const o = document.createElement("option");
            o.value = o.textContent = v;
            input.append(o);
        }
        sync = () => { input.value = widget.value; };
        input.onchange = () => { widget.value = input.value; widget.callback?.(input.value); };
    } else if (type === "toggle" || typeof widget.value === "boolean") {
        input = fxEl("button", "fx-toggle");
        input.type = "button";
        sync = () => input.classList.toggle("on", !!widget.value);
        input.onclick = () => { widget.value = !widget.value; sync(); widget.callback?.(widget.value); };
    } else {
        input = fxEl("input", "fx-field");
        input.type = type === "number" || typeof widget.value === "number" ? "number" : "text";
        if (input.type === "number") {
            const o = widget.options || {};
            if (o.min != null) input.min = o.min;
            if (o.max != null) input.max = o.max;
            input.step = Number.isInteger(widget.value) ? 1 : "any";
        }
        sync = () => { input.value = widget.value ?? ""; };
        input.onchange = () => {
            widget.value = input.type === "number" ? Number(input.value) : input.value;
            widget.callback?.(widget.value);
        };
    }
    row.append(input);
    sync();
    return { el: row, sync };
}

/**
 * Move `names` widgets off the node into an .fx-section panel appended to
 * `container`. Returns a refresh() to re-sync mirrors after workflow load.
 */
export function fxGroupWidgets(node, container, sectionTitle, names) {
    const { el, body, count } = fxSection(node, sectionTitle);
    const mirrors = [];
    for (const name of names) {
        const w = node.widgets?.find((w) => w.name === name);
        if (!w) continue;
        fxHideWidget(w);
        const m = fxMirrorWidget(w);
        mirrors.push(m);
        body.append(m.el);
    }
    count.textContent = mirrors.length;
    container.append(el);
    return () => mirrors.forEach((m) => m.sync());
}
