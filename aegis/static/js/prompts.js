/**
 * Settings > Prompts: view and edit the prompts Aegis sends to LLMs.
 * Backed by /api/prompts (aegis/prompt_store.py). Edits apply to the next
 * model call; no restart needed.
 */
(function () {
  const state = { prompts: [], activeKey: null, loaded: false };

  const el = (id) => document.getElementById(id);

  function node(tag, className, text) {
    const n = document.createElement(tag);
    if (className) n.className = className;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function activePrompt() {
    return state.prompts.find((p) => p.key === state.activeKey) || null;
  }

  function isDirty() {
    const p = activePrompt();
    return !!p && el("promptEditor").value !== p.value;
  }

  async function loadPrompts() {
    try {
      const res = await fetch("/api/prompts");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      state.prompts = data.prompts || [];
      state.loaded = true;
      if (!state.activeKey && state.prompts.length) state.activeKey = state.prompts[0].key;
      renderList();
      renderEditor();
    } catch (err) {
      el("promptList").textContent = "Failed to load prompts: " + err.message;
    }
  }

  function renderList() {
    const list = el("promptList");
    list.replaceChildren();
    let lastGroup = null;
    state.prompts.forEach((p) => {
      if (p.group !== lastGroup) {
        lastGroup = p.group;
        list.appendChild(node("div", "prompt-group-label", p.group));
      }
      const item = node("button", "prompt-item" + (p.key === state.activeKey ? " active" : ""));
      item.type = "button";
      item.appendChild(node("span", "prompt-item-label", p.label));
      if (p.modified) item.appendChild(node("span", "prompt-badge-modified", "EDITED"));
      item.addEventListener("click", () => selectPrompt(p.key));
      list.appendChild(item);
    });
  }

  function selectPrompt(key) {
    if (key === state.activeKey) return;
    if (isDirty() && !window.confirm("Discard unsaved changes to this prompt?")) return;
    state.activeKey = key;
    renderList();
    renderEditor();
  }

  function renderEditor() {
    const p = activePrompt();
    if (!p) return;
    el("promptTitle").textContent = p.label;
    el("promptKey").textContent = p.key;
    el("promptDescription").textContent = p.description;
    el("promptEditor").value = p.value;
    el("promptPreviewWrap").style.display = "none";

    const chips = el("promptPlaceholders");
    chips.replaceChildren();
    const required = p.required_placeholders || [];
    const optional = p.optional_placeholders || [];
    if (!required.length && !optional.length) {
      chips.appendChild(node("span", "text-muted small font-monospace", "Sent verbatim (no placeholders)."));
    }
    required.forEach((ph) => {
      const c = node("span", "prompt-chip required", ph);
      c.title = "Required: the prompt cannot be saved without it";
      chips.appendChild(c);
    });
    optional.forEach((ph) => {
      const c = node("span", "prompt-chip", ph);
      c.title = "Optional";
      chips.appendChild(c);
    });
    updateStatus();
  }

  function updateStatus() {
    const p = activePrompt();
    if (!p) return;
    const status = el("promptStatus");
    const dirty = isDirty();
    if (dirty) {
      status.textContent = "UNSAVED CHANGES";
      status.className = "prompt-status dirty";
    } else if (p.modified) {
      status.textContent = "EDITED — differs from built-in default";
      status.className = "prompt-status modified";
    } else {
      status.textContent = "BUILT-IN DEFAULT";
      status.className = "prompt-status";
    }
    el("promptSaveBtn").disabled = !dirty;
    el("promptResetBtn").disabled = !p.modified && !dirty;
    el("promptCharCount").textContent = el("promptEditor").value.length + " chars";
  }

  function applyServerValue(key, value, modified) {
    const p = state.prompts.find((x) => x.key === key);
    if (!p) return;
    p.value = value;
    p.modified = modified;
    renderList();
    renderEditor();
  }

  async function savePrompt() {
    const p = activePrompt();
    if (!p) return;
    try {
      const res = await fetch("/api/prompts/" + encodeURIComponent(p.key), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: el("promptEditor").value }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      applyServerValue(p.key, data.value, data.modified);
      showToast("Prompt saved", "Applies to the next model call", "success");
    } catch (err) {
      showToast("Not saved", err.message, "danger");
    }
  }

  async function resetPrompt() {
    const p = activePrompt();
    if (!p) return;
    if (!window.confirm("Reset this prompt to the built-in default?")) return;
    try {
      const res = await fetch("/api/prompts/" + encodeURIComponent(p.key), { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      applyServerValue(p.key, data.value, false);
      showToast("Prompt reset", "Back to the built-in default", "info");
    } catch (err) {
      showToast("Reset failed", err.message, "danger");
    }
  }

  async function previewPrompt() {
    const p = activePrompt();
    if (!p) return;
    try {
      const res = await fetch("/api/prompts/" + encodeURIComponent(p.key) + "/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: el("promptEditor").value }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      el("promptPreview").textContent = data.rendered;
      el("promptPreviewWrap").style.display = "block";
    } catch (err) {
      showToast("Preview failed", err.message, "danger");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (!el("promptList")) return;
    loadPrompts();
    el("promptEditor").addEventListener("input", updateStatus);
    el("promptSaveBtn").addEventListener("click", savePrompt);
    el("promptResetBtn").addEventListener("click", resetPrompt);
    el("promptPreviewBtn").addEventListener("click", previewPrompt);
    // Cmd/Ctrl+S saves while the editor is focused.
    el("promptEditor").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (isDirty()) savePrompt();
      }
    });
    window.addEventListener("beforeunload", (e) => {
      if (isDirty()) {
        e.preventDefault();
        e.returnValue = "";
      }
    });
  });
})();
