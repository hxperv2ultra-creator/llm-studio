/* Local LLM Studio – single-page frontend (no frameworks, no build step). */
"use strict";

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const GB = 1024 ** 3;
function fmtBytes(b) {
  if (b == null || isNaN(b)) return "–";
  if (b >= GB) return (b / GB).toFixed(b >= 10 * GB ? 0 : 1) + " GB";
  if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(0) + " MB";
  return (b / 1024).toFixed(0) + " KB";
}
const FIT_TEXT = { great: "Runs Great", tight: "Tight Fit", disk: "Streams from Disk", too_large: "Too Large" };
const fmtTps = (t) => (t < 0.1 ? "<0.1" : t);
const badge = (fit) => `<span class="badge ${fit}">${FIT_TEXT[fit] || fit}</span>`;

async function api(path, opts = {}) {
  const init = { method: opts.method || (opts.body ? "POST" : "GET"), headers: {} };
  if (opts.body !== undefined) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(opts.body); }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error("Can't reach the app server. Is it still running?"); }
  let data = null;
  try { data = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const err = new Error((data && (data.error || data.warning || (data.detail && JSON.stringify(data.detail)))) || `HTTP ${res.status}`);
    err.status = res.status; err.data = data; throw err;
  }
  return data;
}

function toast(msg, kind = "", ms = 5000, actions = []) {
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.innerHTML = `<div>${esc(msg)}</div>`;
  if (actions.length) {
    const row = document.createElement("div"); row.className = "row";
    actions.forEach(([label, fn]) => { const b = document.createElement("button"); b.className = "btn small primary"; b.textContent = label; b.onclick = () => { fn(); t.remove(); }; row.append(b); });
    t.append(row);
  }
  $("#toasts").append(t);
  setTimeout(() => t.remove(), ms);
}

function confirmModal(title, html, okLabel = "OK", danger = false) {
  return new Promise((resolve) => {
    $("#modalTitle").textContent = title;
    $("#modalBody").innerHTML = html;
    const ok = $("#modalOk"), cancel = $("#modalCancel");
    ok.textContent = okLabel; ok.className = "btn " + (danger ? "danger" : "primary");
    $("#modal").hidden = false;
    const close = (v) => { $("#modal").hidden = true; ok.onclick = cancel.onclick = null; resolve(v); };
    ok.onclick = () => close(true); cancel.onclick = () => close(false);
  });
}

// ------------------------------------------------------------------ tabs
const TAB_TITLES = { chat: "Chat", models: "Get Models", huge: "Huge Models", shrink: "Shrink a Model", settings: "Settings" };
function setCrumb(name) {
  $("#crumbTitle").textContent = name === "chat" ? (current()?.title || "New chat") : TAB_TITLES[name];
}
function showTab(name) {
  state.tab = name;
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  setCrumb(name);
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "models") { loadRecommended(); refreshLocal(); }
  if (name === "shrink") refreshShrinkSources();
  if (name === "huge") loadHuge();
  if (name === "settings") { loadSettings(); loadAgentSettings(); loadUpdateSettings(); }
}
$$(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
document.addEventListener("click", (e) => {
  const g = e.target.closest("[data-goto]");
  if (g) { e.preventDefault(); showTab(g.dataset.goto); }
});

// ------------------------------------------------------------------ state
const state = { hw: null, models: [], loaded: null, jobs: [], recJobs: {}, seenDone: new Set(), generating: false, abort: null };
const prefs = Object.assign({ system: "", temp: 0.7, maxTok: 1024, ctx: null, kv: "q8_0", gpu: "auto", threads: "", model: "", agent: false },
  JSON.parse(localStorage.getItem("llm_prefs") || "{}"));
const savePrefs = () => localStorage.setItem("llm_prefs", JSON.stringify(prefs));

// ------------------------------------------------------------------ hardware
async function loadHardware() {
  try {
    const hw = await api("/api/hardware");
    state.hw = hw;
    const r = hw.recommendation;
    const gpuTxt = hw.gpus.length ? hw.gpus.map((g) => `${esc(g.name)}${g.vram_total && !g.unified ? " · " + fmtBytes(g.vram_total) : ""}`).join("<br>") : "None detected";
    const presetName = { ultralight: "Ultra-Light", balanced: "Balanced", high: "High Quality" }[r.preset];
    $("#hwCard").innerHTML = `
      <h3>🖥 Your computer</h3>
      <div class="hw-grid">
        <div class="stat"><div class="label">Total RAM</div><div class="value">${fmtBytes(hw.ram_total)}</div></div>
        <div class="stat"><div class="label">Free RAM now</div><div class="value">${fmtBytes(hw.ram_available)}</div></div>
        <div class="stat"><div class="label">CPU</div><div class="value" title="${esc(hw.cpu_name)}">${hw.cpu_physical} cores / ${hw.cpu_logical} threads</div></div>
        <div class="stat"><div class="label">GPU</div><div class="value" style="font-size:13px">${gpuTxt}</div></div>
        <div class="stat"><div class="label">Engine</div><div class="value">${esc(hw.backend)}</div></div>
      </div>
      <div class="reco">✅ <b>Recommendation:</b> models up to <b>~${r.max_params_b}B parameters</b> with the
        <b>${presetName}</b> preset (<code>${r.quant}</code>), context <b>${r.context.toLocaleString()}</b> tokens and a <code>q8_0</code> KV cache.</div>
      ${hw.tips.map((t) => `<div class="tip">⚠ ${esc(t)}</div>`).join("")}`;
    if (!prefs.ctx) { prefs.ctx = r.context; savePrefs(); }
    $("#ctxSelect").value = String(prefs.ctx);
    $("#gpuHint").textContent = hw.usable_gpu ? `Will use: ${hw.usable_gpu.name}` : "No usable GPU: runs on CPU.";
    $("#aboutBox").innerHTML = `llama-cpp-python ${esc(hw.llama_cpp_version || "not installed")} · ${esc(hw.os)} (${esc(hw.machine)}) · ${esc(hw.cpu_name)}`;
  } catch (e) { $("#hwCard").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}

// ------------------------------------------------------------------ resource monitor
async function pollStats() {
  try {
    const s = await api("/api/stats");
    const pct = s.ram_percent;
    $("#ramText").textContent = `${fmtBytes(s.ram_used)} / ${fmtBytes(s.ram_total)}`;
    const bar = $("#ramBar"); bar.style.width = pct + "%";
    bar.className = "bar-fill" + (pct > 90 ? " bad" : pct > 80 ? " warn" : "");
    $("#appMem").textContent = fmtBytes(s.app_rss);
    $("#monCpu").textContent = Math.round(s.cpu_percent) + "%";
    const m = s.model;
    state.loaded = m ? m.path : null;
    $("#monModel").textContent = m ? m.name : (s.loading ? "loading…" : "none");
    $("#monModel").title = m ? m.path : "";
    $("#monSize").textContent = m ? fmtBytes(m.file_size) + (m.quant ? ` (${m.quant})` : "") : "–";
    $("#monKv").textContent = m ? `${fmtBytes(m.kv_bytes)} · ${m.kv_type} · ${m.n_ctx.toLocaleString()} ctx` : "–";
    $("#monGpu").textContent = m ? (m.gpu_layers ? `${m.gpu_layers === -1 ? "all" : m.gpu_layers} layers` : "CPU only") : "–";
    $("#monTps").textContent = s.last_tps ? `${s.last_tps.toFixed(1)} tok/s` : "–";
    $("#liveDot").classList.toggle("on", s.generating);
    $("#unloadBtn").disabled = !m;
    $("#modelStatus").innerHTML = s.loading ? '<span class="spinner"></span> Loading…'
      : m ? `<span class="dot on"></span> ${esc(m.name)}` : "No model loaded";
    $("#loadBtn").textContent = m && $("#modelSelect").value === m.path ? "Reload" : "Load";
  } catch { $("#liveDot").classList.remove("on"); }
}
$("#unloadBtn").onclick = async () => {
  await api("/api/models/unload", { body: {} });
  toast("Model unloaded. RAM freed.", "ok");
  pollStats();
};

// ------------------------------------------------------------------ local models
async function refreshLocal() {
  try {
    const d = await api("/api/models/local");
    state.models = d.models;
    $("#modelsDir").textContent = d.models_dir;
    // chat selector
    const sel = $("#modelSelect"), cur = sel.value || prefs.model || d.loaded;
    sel.innerHTML = d.models.length ? d.models.filter((m) => m.ok).map((m) =>
      `<option value="${esc(m.path)}">${esc(m.name)} · ${m.quant || "?"} · ${fmtBytes(m.size)}</option>`).join("")
      : `<option value="">No models yet: get one in "Get Models"</option>`;
    if (cur && d.models.some((m) => m.path === cur)) sel.value = cur;
    // list
    $("#localList").innerHTML = d.models.length ? d.models.map((m) => `
      <div class="local">
        <div class="info"><div class="ellipsis"><b>${esc(m.name)}</b> ${m.path === d.loaded ? '<span class="badge great">loaded</span>' : ""}</div>
          <div class="sub">${m.ok ? `${m.quant || "?"} · ${fmtBytes(m.size)}${m.params_b ? ` · ${m.params_b}B params` : ""} · ${esc(m.architecture)}`
            : `<span style="color:var(--bad)">⚠ ${esc(m.error)}</span>`}${m.external ? " · linked file" : ""}</div></div>
        ${m.ok ? `<button class="btn small" data-chat="${esc(m.path)}">Chat</button><button class="btn small ghost" data-shrink="${esc(m.path)}">Shrink</button>` : ""}
        <button class="btn small danger" data-del="${esc(m.path)}">${m.external ? "Remove" : "Delete"}</button>
      </div>`).join("") : `<div class="muted">No models yet. Install one from the recommendations above.</div>`;
    const partialSize = d.partials.reduce((a, p) => a + p.size, 0);
    $("#partials").innerHTML = d.partials.length
      ? `${d.partials.length} unfinished download(s) using ${fmtBytes(partialSize)} (they resume if you install the same model again). <button class="btn small" id="cleanPartials">Delete them</button>` : "";
    const cp = $("#cleanPartials");
    if (cp) cp.onclick = async () => { try { const r = await api("/api/models/clean-partials", { body: {} }); toast(`Freed ${fmtBytes(r.freed)}`, "ok"); refreshLocal(); } catch (e) { toast(e.message, "error"); } };
    updateEstimate();
  } catch (e) { toast(e.message, "error"); }
}
$("#localList").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.chat) { $("#modelSelect").value = b.dataset.chat; showTab("chat"); loadModel(); }
  if (b.dataset.shrink) { showTab("shrink"); setTimeout(() => { $("#shrinkSource").value = b.dataset.shrink; shrinkPreview(); }, 200); }
  if (b.dataset.del) {
    const m = state.models.find((x) => x.path === b.dataset.del);
    const ok = await confirmModal(m.external ? "Remove from list?" : "Delete model?",
      m.external ? `<p>${esc(m.name)} will be removed from the list. The file itself stays where it is.</p>`
        : `<p>Delete <b>${esc(m.name)}</b> (${fmtBytes(m.size)}) from disk?</p>`, m.external ? "Remove" : "Delete", true);
    if (!ok) return;
    try { await api("/api/models/delete", { body: { path: b.dataset.del } }); toast("Done", "ok"); refreshLocal(); } catch (err) { toast(err.message, "error"); }
  }
});
$("#registerBtn").onclick = async () => {
  const path = $("#registerInput").value.trim();
  if (!path) return;
  try { await api("/api/models/register", { body: { path } }); $("#registerInput").value = ""; toast("Model added", "ok"); refreshLocal(); }
  catch (e) { toast(e.message, "error", 8000); }
};

// ------------------------------------------------------------------ load model
function loadParams() {
  return { path: $("#modelSelect").value, n_ctx: +$("#ctxSelect").value, kv_type: $("#kvSelect").value,
    gpu_mode: $("#gpuSelect").value, n_threads: $("#threadsInput").value ? +$("#threadsInput").value : null };
}
let estTimer;
function updateEstimate() {
  clearTimeout(estTimer);
  estTimer = setTimeout(async () => {
    const p = loadParams(), box = $("#estimateBox");
    if (!p.path) { box.textContent = "Pick a model to see how much memory it needs."; box.className = "estimate muted"; return; }
    try {
      const e = await api("/api/models/estimate", { body: p });
      const gpu = e.gpu_layers ? ` · GPU: ${e.gpu_layers === -1 ? "all" : e.gpu_layers + "/" + e.meta.n_layer} layers on ${esc(e.gpu_name)} (${fmtBytes(e.vram_need)} VRAM)` : " · runs on CPU";
      box.innerHTML = `Needs about <b>${fmtBytes(e.ram_need)}</b> RAM (weights ${fmtBytes(e.file_size)} + KV cache ${fmtBytes(e.kv_bytes)} + buffers ${fmtBytes(e.overhead_bytes)}). Free now: ${fmtBytes(e.ram_available)}${gpu}. Model max context: ${(e.meta.context_length || 0).toLocaleString()}.`;
      box.className = "estimate " + (!e.fits_total ? "bad" : !e.fits_now ? "warn" : "ok");
    } catch (err) { box.textContent = err.message; box.className = "estimate bad"; }
  }, 250);
}
["#modelSelect", "#ctxSelect", "#kvSelect", "#gpuSelect", "#threadsInput"].forEach((s) => $(s).addEventListener("change", () => {
  prefs.model = $("#modelSelect").value; prefs.ctx = +$("#ctxSelect").value; prefs.kv = $("#kvSelect").value;
  prefs.gpu = $("#gpuSelect").value; prefs.threads = $("#threadsInput").value; savePrefs(); updateEstimate();
}));
$("#optionsBtn").onclick = () => { $("#loadOptions").hidden = !$("#loadOptions").hidden; updateEstimate(); };
$("#optionsClose").onclick = () => { $("#loadOptions").hidden = true; };
$("#loadBtn2").onclick = () => loadModel(false);
// picking another model in the composer loads it right away
$("#modelSelect").addEventListener("change", () => {
  const v = $("#modelSelect").value;
  if (v && v !== state.loaded && !state.generating) loadModel(false);
});

async function loadModel(force = false) {
  const p = loadParams();
  if (!p.path) { toast("No model selected. Get one in the Get Models tab first.", "warn"); showTab("models"); return; }
  const btn = $("#loadBtn"); btn.disabled = true;
  $("#modelStatus").innerHTML = '<span class="spinner"></span> Loading model…';
  try {
    const r = await api("/api/models/load", { body: { ...p, force } });
    const m = r.model;
    toast(`Loaded ${m.name} in ${m.load_seconds}s` + (m.notes.length ? ". " + m.notes.join(" ") : ""), m.notes.length ? "warn" : "ok", 7000);
    if (state.hw && p.n_ctx !== m.n_ctx) toast(`Context was limited to ${m.n_ctx} (the model's maximum).`, "warn");
  } catch (e) {
    if (e.status === 409 && e.data && e.data.need_confirm) {
      const ok = await confirmModal("⚠ Not enough free memory", `<p>${esc(e.data.warning)}</p>`, "Load anyway", true);
      if (ok) { btn.disabled = false; return loadModel(true); }
    } else toast(e.message, "error", 10000);
  } finally { btn.disabled = false; pollStats(); refreshLocal(); }
}
$("#loadBtn").onclick = () => loadModel(false);

// ------------------------------------------------------------------ markdown
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/__([^_\n]+)__/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>").replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>")
    .replace(/~~([^~\n]+)~~/g, "<del>$1</del>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[+i]}</code>`);
}
function mdText(src) {
  const lines = esc(src).split("\n");
  let html = "", i = 0;
  const isList = (l) => /^\s*([-*+]|\d+[.)])\s+/.test(l);
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    let m;
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { const n = Math.min(m[1].length + 1, 6); html += `<h${n}>${inline(m[2])}</h${n}>`; i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { html += "<hr>"; i++; continue; }
    if (/^&gt;\s?/.test(l)) {
      const q = []; while (i < lines.length && /^&gt;\s?/.test(lines[i])) q.push(lines[i++].replace(/^&gt;\s?/, ""));
      html += `<blockquote>${q.map(inline).join("<br>")}</blockquote>`; continue;
    }
    if (l.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const row = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      const head = row(l); i += 2; const body = [];
      while (i < lines.length && lines[i].includes("|")) body.push(row(lines[i++]));
      html += `<table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      continue;
    }
    if (isList(l)) {
      const ordered = /^\s*\d+[.)]/.test(l); const items = [];
      while (i < lines.length && (isList(lines[i]) || (lines[i].trim() && /^\s{2,}/.test(lines[i])))) {
        if (isList(lines[i])) items.push(lines[i].replace(/^\s*([-*+]|\d+[.)])\s+/, ""));
        else items[items.length - 1] += "<br>" + lines[i].trim();
        i++;
      }
      const tag = ordered ? "ol" : "ul";
      html += `<${tag}>${items.map((it) => `<li>${inline(it)}</li>`).join("")}</${tag}>`; continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !isList(lines[i]) && !/^(#{1,6})\s/.test(lines[i]) && !/^&gt;/.test(lines[i])) para.push(lines[i++]);
    html += `<p>${para.map(inline).join("<br>")}</p>`;
  }
  return html;
}
function mdBlocks(src) {
  const parts = src.split(/```/);
  return parts.map((part, idx) => {
    if (idx % 2 === 0) return mdText(part);
    const nl = part.indexOf("\n");
    const lang = nl === -1 ? "" : part.slice(0, nl).trim();
    const code = nl === -1 ? part : part.slice(nl + 1);
    return `<div class="code"><div class="code-head"><span>${esc(lang || "code")}</span><button class="copy-code">Copy</button></div><pre><code>${esc(code.replace(/\n$/, ""))}</code></pre></div>`;
  }).join("");
}
const unesc = (s) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
const TOOL_ICON = { list_dir: "📂", read_file: "📄", write_file: "📝", edit_file: "✏️", make_dir: "📁", delete_path: "🗑", run_command: "⌨️" };
const AGENT_SPLIT = /(<tool\s+name="[a-z_]+"[^>]*?\/>|<tool\s+name="[a-z_]+"[^>]*>[\s\S]*?<\/tool>|<tool_result[^>]*>[\s\S]*?<\/tool_result>|<tool\s+name="[\s\S]*$)/;
function toolCard(tag) {
  const name = (tag.match(/name="([a-z_]+)"/) || [])[1] || "tool";
  const path = (tag.match(/path="([^"]*)"/) || [])[1] || "";
  const closed = /\/>$|<\/tool>$/.test(tag);
  let body = tag.replace(/^<tool[^>]*?(\/>|>)/, "").replace(/<\/tool>$/, "");
  if (name === "edit_file") body = body.replace(/<find>([\s\S]*?)<\/find>\s*<replace>([\s\S]*?)(<\/replace>|$)/, "− $1\n+ $2");
  const label = name === "run_command" ? body.trim().split("\n")[0] : path;
  return `<details class="tcard ${closed ? "" : "pending"}"><summary>${TOOL_ICON[name] || "🔧"} <b>${esc(name.replace("_", " "))}</b> <span class="tn">${esc(label)}</span>${closed ? "" : ' <span class="spinner"></span>'}</summary>${body.trim() ? `<pre>${esc(body)}</pre>` : ""}</details>`;
}
function resultCard(tag) {
  const status = (tag.match(/status="(\w+)"/) || [])[1] || "ok";
  const body = unesc(tag.replace(/^<tool_result[^>]*>/, "").replace(/<\/tool_result>$/, ""));
  const first = body.split("\n")[0];
  const icon = { ok: "✓", error: "✕", denied: "⛔" }[status] || "•";
  return `<details class="tcard ${status}"><summary>${icon} <span class="tn">${esc(first.slice(0, 140))}</span></summary>${body.includes("\n") ? `<pre>${esc(body)}</pre>` : ""}</details>`;
}
function renderMarkdown(src) {
  if (src.includes("<tool")) {
    const parts = src.split(AGENT_SPLIT);
    return parts.map((p, i) => {
      if (i % 2 === 0) return p.trim() ? renderPlain(p) : "";
      return p.startsWith("<tool_result") ? resultCard(p) : toolCard(p);
    }).join("");
  }
  return renderPlain(src);
}
function renderPlain(src) {
  let pre = "";
  const m = src.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
  if (m) {
    const done = !!m[2];
    if (m[1].trim()) pre = `<details class="think"${done ? "" : " open"}><summary>${done ? "💭 Thought process" : "💭 Thinking…"}</summary>${mdBlocks(m[1])}</details>`;
    src = src.slice(m[0].length);
  }
  return pre + mdBlocks(src);
}

// ------------------------------------------------------------------ chats (stored in this browser)
let chats = JSON.parse(localStorage.getItem("llm_chats") || "[]");
let currentId = localStorage.getItem("llm_current");
const saveChats = () => { try { localStorage.setItem("llm_chats", JSON.stringify(chats)); localStorage.setItem("llm_current", currentId || ""); } catch { toast("Browser storage is full: delete some old chats.", "warn"); } };
const current = () => chats.find((c) => c.id === currentId);
function newChat() {
  const c = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), title: "New chat", created: Date.now(), messages: [] };
  chats.unshift(c); currentId = c.id; saveChats(); renderChatList(); renderMessages(); $("#input").focus();
}
function ago(t) {
  const m = Math.floor((Date.now() - t) / 60000);
  if (m < 1) return "now"; if (m < 60) return m + "m"; const h = Math.floor(m / 60);
  if (h < 24) return h + "h"; const d = Math.floor(h / 24); return d < 30 ? d + "d" : Math.floor(d / 30) + "mo";
}
function renderChatList() {
  if (state.tab === "chat" || !state.tab) setCrumb("chat");
  $("#chatList").innerHTML = chats.map((c) => `<div class="chat-item ${c.id === currentId ? "active" : ""}" data-id="${c.id}">
    <span class="title">${esc(c.title)}</span><span class="age">${ago(c.updated || c.created)}</span><button class="del" data-delchat="${c.id}" title="Delete chat">✕</button></div>`).join("")
    || '<div class="muted" style="font-size:12.5px">No chats yet</div>';
}
$("#chatList").addEventListener("click", (e) => {
  const d = e.target.closest("[data-delchat]");
  if (d) {
    chats = chats.filter((c) => c.id !== d.dataset.delchat);
    if (currentId === d.dataset.delchat) currentId = chats[0]?.id || null;
    saveChats(); renderChatList(); renderMessages(); return;
  }
  const it = e.target.closest(".chat-item");
  if (it && !state.generating) { currentId = it.dataset.id; saveChats(); renderChatList(); renderMessages(); showTab("chat"); }
});
$("#newChatBtn").onclick = () => { if (!state.generating) { newChat(); showTab("chat"); } };

function msgHtml(m, idx) {
  const isUser = m.role === "user";
  const stats = m.stats ? `${m.stats.tokens} tokens · ${m.stats.tps} tok/s · ${m.stats.seconds}s${m.stats.finish === "stopped" ? " · stopped" : m.stats.finish === "length" ? " · hit max length" : ""}` : "";
  return `<div class="msg ${m.role}${m.error ? " error" : ""}" data-idx="${idx}">
    <div class="avatar">${isUser ? "🧑" : "🦙"}</div>
    <div class="bubble">
      ${m.info ? `<div class="info">ℹ ${esc(m.info)}</div>` : ""}
      <div class="content">${isUser ? esc(m.content) : renderMarkdown(m.content || "")}</div>
      ${!isUser ? `<div class="meta"><span>${stats}</span><button data-copy="${idx}">Copy</button>${idx === current().messages.length - 1 ? `<button data-regen="${idx}">↻ Regenerate</button>` : ""}</div>` : ""}
    </div></div>`;
}
function renderMessages() {
  const c = current(), box = $("#messages");
  $$(".msg", box).forEach((n) => n.remove());
  $("#emptyState").hidden = !!(c && c.messages.length);
  if (!c) return;
  box.insertAdjacentHTML("beforeend", c.messages.map(msgHtml).join(""));
  box.scrollTop = box.scrollHeight;
}
$("#messages").addEventListener("click", async (e) => {
  const cc = e.target.closest(".copy-code");
  if (cc) { await navigator.clipboard.writeText(cc.closest(".code").querySelector("code").textContent); cc.textContent = "Copied!"; setTimeout(() => (cc.textContent = "Copy"), 1200); return; }
  const cp = e.target.closest("[data-copy]");
  if (cp) { await navigator.clipboard.writeText(current().messages[+cp.dataset.copy].content); toast("Copied", "ok", 1500); return; }
  const rg = e.target.closest("[data-regen]");
  if (rg && !state.generating) { current().messages.pop(); saveChats(); renderMessages(); generate(); }
});

// ------------------------------------------------------------------ sending + streaming
const input = $("#input");
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 220) + "px"; });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); } });
$("#tempRange").oninput = () => { $("#tempVal").textContent = (+$("#tempRange").value).toFixed(2); prefs.temp = +$("#tempRange").value; savePrefs(); };
$("#maxTokSelect").onchange = () => { prefs.maxTok = +$("#maxTokSelect").value; savePrefs(); };
$("#systemPrompt").oninput = () => { prefs.system = $("#systemPrompt").value; savePrefs(); };

$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || state.generating) return;
  if (!state.loaded) { toast("Load a model first (pick one at the top and press Load).", "warn"); return; }
  if (!current()) newChat();
  const c = current();
  c.messages.push({ role: "user", content: text });
  if (c.title === "New chat") c.title = text.slice(0, 48);
  c.updated = Date.now();
  input.value = ""; input.style.height = "auto";
  saveChats(); renderChatList(); renderMessages(); generate();
});

function setGenerating(on) {
  state.generating = on;
  $("#sendBtn").hidden = on; $("#stopBtn").hidden = !on;
  $("#loadBtn").disabled = on;
}
$("#stopBtn").onclick = async () => {
  try { await api("/api/chat/stop", { body: {} }); } catch { /* ignore */ }
  if (state.abort) setTimeout(() => state.abort && state.abort.abort(), 1500);
};

async function generate() {
  const c = current();
  const history = c.messages.filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content }));
  const sys = $("#systemPrompt").value.trim();
  const payload = { messages: (sys ? [{ role: "system", content: sys }] : []).concat(history),
    temperature: +$("#tempRange").value, max_tokens: +$("#maxTokSelect").value, agent: !!prefs.agent };
  const msg = { role: "assistant", content: "" };
  c.messages.push(msg);
  renderMessages();
  const node = $$(".msg", $("#messages")).pop();
  const content = $(".content", node);
  content.classList.add("cursor");
  setGenerating(true);
  state.abort = new AbortController();
  let pending = false;
  const paint = () => {
    if (pending) return; pending = true;
    requestAnimationFrame(() => {
      pending = false;
      const box = $("#messages"), atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
      content.innerHTML = renderMarkdown(msg.content);
      if (atBottom) box.scrollTop = box.scrollHeight;
    });
  };
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), signal: state.abort.signal });
    if (!res.ok) { const d = await res.json().catch(() => ({})); throw new Error(d.error || (d.detail ? JSON.stringify(d.detail) : `HTTP ${res.status}`)); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.t === "token") { msg.content += ev.v; paint(); }
        else if (ev.t === "info") { msg.info = ev.v; }
        else if (ev.t === "done") { msg.stats = ev.v; }
        else if (ev.t === "error") { msg.content = ev.v; msg.error = true; }
        else if (ev.t === "approval") { showApproval(node, ev.v); }
        else if (ev.t === "tool_done") { const a = $(`.approval[data-call="${ev.v.id}"] .done`, node); if (a && !a.textContent) a.textContent = ev.v.status === "ok" ? "✓ Done" : ev.v.status; }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") { msg.stats = msg.stats || { tokens: 0, tps: 0, seconds: 0, finish: "stopped" }; }
    else { msg.content = msg.content ? msg.content + `\n\n⚠ ${e.message}` : e.message; msg.error = !msg.content || msg.error || !msg.stats; }
  } finally {
    state.abort = null;
    if (!msg.content && !msg.error) { msg.content = "_(no response)_"; }
    setGenerating(false);
    saveChats(); renderMessages(); pollStats();
  }
}

// ------------------------------------------------------------------ jobs (downloads / installs / shrink)
const STAGE_LABEL = { downloading: "Downloading", shrinking: "Shrinking", verifying: "Verifying", ready: "Ready" };
function jobHtml(j) {
  const idx = j.stages.indexOf(j.stage);
  const stages = j.stages.map((s, i) => `<span class="stage ${s === j.stage && j.status === "running" ? "cur" : (i < idx || j.status === "done") ? "done" : ""}">${(i < idx || j.status === "done") ? "✓ " : ""}${STAGE_LABEL[s] || s}</span>`).join("");
  const pct = Math.round(j.progress * 100);
  let sub = "";
  if (j.status === "running") {
    sub = j.bytes_total ? `${fmtBytes(j.bytes_done)} / ${fmtBytes(j.bytes_total)}` : "";
    if (j.stage === "downloading" && j.speed) sub += ` · ${fmtBytes(j.speed)}/s` + (j.bytes_total ? ` · ${Math.max(1, Math.round((j.bytes_total - j.bytes_done) / j.speed / 60))} min left` : "");
    if (j.stage === "shrinking") sub = `Shrinking… ${sub ? "output " + sub : ""}`;
  } else if (j.status === "done") {
    sub = j.result.after_size ? `${fmtBytes(j.result.before_size)} → ${fmtBytes(j.result.after_size)} (${j.result.saved_percent}% smaller)` : "Installed ✓";
  } else sub = esc(j.message);
  return `<div class="job ${j.status}" data-job="${j.id}">
    <div class="jt"><b title="${esc(j.title)}">${esc(j.title)}</b>
      ${j.status === "running" ? `<button class="btn small danger" data-cancel="${j.id}">Cancel</button>` : `<button class="btn small ghost" data-dismiss="${j.id}">✕</button>`}</div>
    ${stages ? `<div class="stages">${stages}</div>` : ""}
    ${j.status === "running" ? `<div class="bar"><div class="bar-fill" style="width:${pct}%"></div></div>` : ""}
    <div class="sub">${sub}</div>
    ${j.status === "done" && j.result.path ? `<div class="row"><button class="btn small primary" data-chatwith="${esc(j.result.path)}">Chat with it</button></div>` : ""}
  </div>`;
}
let jobTimer;
async function pollJobs() {
  clearTimeout(jobTimer);
  let running = false;
  try {
    const d = await api("/api/jobs");
    state.jobs = d.jobs;
    running = d.jobs.some((j) => j.status === "running");
    $("#jobTray").innerHTML = d.jobs.slice(0, 5).map(jobHtml).join("");
    for (const j of d.jobs) {
      if (j.status !== "running" && !state.seenDone.has(j.id)) {
        state.seenDone.add(j.id);
        if (j.status === "done") {
          refreshLocal();
          if (j.kind !== "shrink") toast(`✅ ${j.title} is installed and ready.`, "ok", 8000, [["Chat with it", () => chatWith(j.result.path)]]);
        }
        if (j.status === "error") toast(`${j.title}: ${j.message}`, "error", 12000);
      }
    }
    updateRecProgress();
    updateShrinkProgress();
  } catch { /* server restarting */ }
  jobTimer = setTimeout(pollJobs, running ? 1000 : 4000);
}
function chatWith(path) {
  refreshLocal().then(() => { $("#modelSelect").value = path; prefs.model = path; savePrefs(); showTab("chat"); loadModel(); });
}
$("#jobTray").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.cancel) { await api(`/api/jobs/${b.dataset.cancel}/cancel`, { body: {} }); pollJobs(); }
  if (b.dataset.dismiss) { await api(`/api/jobs/${b.dataset.dismiss}/dismiss`, { body: {} }); pollJobs(); }
  if (b.dataset.chatwith) chatWith(b.dataset.chatwith);
});
function trackJob(job) { state.seenDone.delete(job.id); pollJobs(); }

// ------------------------------------------------------------------ install plans (URL / search)
const PRESETS = {
  ultralight: { label: "Ultra-Light", order: ["IQ3_XS", "Q3_K_M", "IQ3_M", "Q3_K_S", "Q3_K_L"] },
  balanced: { label: "Balanced (Recommended)", order: ["Q4_K_M", "IQ4_XS", "Q4_K_S", "Q4_0"] },
  high: { label: "High Quality", order: ["Q6_K", "Q5_K_M", "Q5_K_S", "Q8_0"] },
  extreme: { label: "Extreme 2-bit (huge models)", order: ["IQ2_M", "IQ2_S", "IQ2_XS", "Q2_K", "IQ2_XXS", "IQ1_M", "IQ1_S"] },
};
function renderPlan(container, plan) {
  const optHtml = plan.options.map((o) => `<option value="${o.quant}" ${o.quant === plan.recommended_quant ? "selected" : ""}>${o.quant}${o.shrink_from ? ` (shrink from ${o.shrink_from})` : ""} · ${fmtBytes(o.result_size)} file · ~${fmtBytes(o.need_bytes)} RAM${o.est_tps != null ? ` · ≈${fmtTps(o.est_tps)} tok/s` : ""} · ${FIT_TEXT[o.fit]}${o.quant === plan.recommended_quant ? " ★ recommended" : ""}</option>`).join("");
  container.innerHTML = `<div class="plan">
    <h4>${esc(plan.model_name)}</h4>
    <div class="src">Source: <a href="${esc(plan.source_url)}" target="_blank" rel="noopener">${esc(plan.source_label)}</a></div>
    ${plan.notes.length ? `<ul class="notes">${plan.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}
    ${plan.warning ? `<div class="warnbox">⚠ ${esc(plan.warning)}</div>` : ""}
    <div class="presets">${Object.entries(PRESETS).filter(([k]) => k !== "extreme" || plan.huge).map(([k, p]) => `<button class="btn small" data-preset="${k}">${p.label}</button>`).join("")}</div>
    <label class="block">Quantization <select class="quantSel">${optHtml}</select></label>
    <div class="plan-grid"></div>
    <div class="warn-slot"></div>
    <label class="keep" hidden><input type="checkbox" class="keepSrc"> Keep the big original file after shrinking</label>
    ${plan.alternatives.length ? `<div class="muted" style="font-size:12.5px;margin-top:6px">Other sources: ${plan.alternatives.map((a) => `<a href="#" data-alt="${esc(a.repo)}">${esc(a.label)}</a>`).join(" · ")}</div>` : ""}
    <div class="row"><button class="btn primary installBtn">⬇ Install</button></div>
  </div>`;
  const sel = $(".quantSel", container);
  const update = () => {
    const o = plan.options.find((x) => x.quant === sel.value);
    $(".plan-grid", container).innerHTML = `
      <div class="stat"><div class="label">Download</div><div class="value">${fmtBytes(o.download_size)}</div></div>
      <div class="stat"><div class="label">Final size</div><div class="value">${fmtBytes(o.result_size)}</div></div>
      <div class="stat"><div class="label">RAM needed</div><div class="value">~${fmtBytes(o.need_bytes)}</div></div>
      <div class="stat"><div class="label">Fit</div><div class="value">${badge(o.fit)}</div></div>
      ${o.est_tps != null ? `<div class="stat"><div class="label">Speed (rough)</div><div class="value">≈ ${fmtTps(o.est_tps)} tok/s</div></div>` : ""}`;
    const warn = o.fit === "too_large" ? "This version is larger than your free memory. It may not load, or run very slowly. Choose a smaller quantization or model."
      : o.fit === "disk" ? "Doesn't fit in RAM: it would stream from your SSD at well under 1 word per second."
      : o.fit === "tight" ? "Tight fit: close other heavy apps before chatting." : "";
    $(".warn-slot", container).innerHTML = (warn ? `<div class="warnbox">⚠ ${warn}</div>` : "") +
      (o.shrink_from ? `<div class="muted" style="font-size:12.5px">This downloads the ${o.shrink_from} file (${fmtBytes(o.download_size)}) and shrinks it to ${o.quant} on your computer.</div>` : "");
    $(".keep", container).hidden = !o.shrink_from;
    $$("[data-preset]", container).forEach((b) => b.classList.toggle("sel", PRESETS[b.dataset.preset].order.includes(o.quant)));
  };
  sel.onchange = update; update();
  container.onclick = async (e) => {
    const pb = e.target.closest("[data-preset]");
    if (pb) {
      const avail = plan.options.map((o) => o.quant);
      let q = PRESETS[pb.dataset.preset].order.find((x) => avail.includes(x));
      if (pb.dataset.preset === "high") { // prefer Q6_K only if it fits comfortably
        const fit = (qq) => plan.options.find((o) => o.quant === qq)?.fit === "great";
        q = ["Q6_K", "Q5_K_M", "Q5_K_S", "Q8_0"].find((x) => avail.includes(x) && fit(x)) || q;
      }
      if (q) { sel.value = q; update(); } else toast(`No ${PRESETS[pb.dataset.preset].label} file in this repo.`, "warn");
      return;
    }
    const alt = e.target.closest("[data-alt]");
    if (alt) { e.preventDefault(); inspectUrl("https://huggingface.co/" + alt.dataset.alt, container); return; }
    if (e.target.closest(".installBtn")) {
      const o = plan.options.find((x) => x.quant === sel.value);
      if ((o.fit === "too_large" || o.fit === "disk") && !(await confirmModal("Model too large", `<p>${esc(plan.model_name)} ${o.quant} needs ~${fmtBytes(o.need_bytes)} but you have about ${fmtBytes(plan.budget_bytes)} usable. Install anyway?</p>`, "Install anyway", true))) return;
      try {
        const r = await api("/api/install/start", { body: { plan_id: plan.id, quant: o.quant, keep_source: $(".keepSrc", container).checked } });
        trackJob(r.job);
        container.innerHTML = `<div class="muted" style="margin-top:10px">⬇ Installing ${esc(plan.model_name)} ${o.quant}… progress is shown at the bottom-right. It will appear in your model list when done.</div>`;
      } catch (err) { toast(err.message, "error", 10000); }
    }
  };
}
async function inspectUrl(url, container) {
  container.innerHTML = `<div class="muted" style="margin-top:10px"><span class="spinner"></span> Inspecting… (checking releases, files, README and Hugging Face)</div>`;
  try { renderPlan(container, await api("/api/install/inspect", { body: { url } })); }
  catch (e) { container.innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}
$("#inspectBtn").onclick = () => { const u = $("#urlInput").value.trim(); if (u) inspectUrl(u, $("#inspectResult")); else toast("Paste a GitHub or Hugging Face URL first.", "warn"); };
$("#urlInput").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#inspectBtn").click(); });

// ------------------------------------------------------------------ search
async function doSearch() {
  const q = $("#searchInput").value.trim(); if (!q) return;
  const box = $("#searchResults");
  box.innerHTML = '<div class="muted"><span class="spinner"></span> Searching…</div>';
  try {
    const d = await api("/api/hub/search?q=" + encodeURIComponent(q));
    box.innerHTML = d.results.length ? d.results.map((r) => `<div class="result" data-repo="${esc(r.id)}">
      <div class="head"><span class="ellipsis"><b>${esc(r.id)}</b> ${r.trusted ? '<span class="badge neutral">trusted uploader</span>' : ""}</span>
      <span class="muted" style="font-size:12px">⬇ ${(r.downloads || 0).toLocaleString()}</span>
      <button class="btn small" data-view="${esc(r.id)}">Choose size</button></div><div class="plan-slot"></div></div>`).join("")
      : '<div class="muted">No GGUF models found. Try a simpler name, e.g. "qwen 7b".</div>';
  } catch (e) { box.innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}
$("#searchBtn").onclick = doSearch;
$("#searchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") doSearch(); });
$("#searchResults").addEventListener("click", async (e) => {
  const v = e.target.closest("[data-view]"); if (!v) return;
  const slot = $(".plan-slot", v.closest(".result"));
  slot.innerHTML = '<div class="muted"><span class="spinner"></span> Reading file list…</div>';
  try { renderPlan(slot, await api("/api/hub/repo?repo=" + encodeURIComponent(v.dataset.view))); }
  catch (err) { slot.innerHTML = `<div class="errbox">${esc(err.message)}</div>`; }
});

// ------------------------------------------------------------------ recommendations
let recLoaded = 0;
async function loadRecommended(force) {
  if (!force && Date.now() - recLoaded < 60000) return;
  recLoaded = Date.now();
  try {
    const d = await api("/api/recommended");
    $("#recIntro").innerHTML = `Ranked for your PC (about <b>${fmtBytes(d.budget_bytes)}</b> usable memory right now). Edit <code>recommended_models.json</code> to change this list.`;
    $("#recList").innerHTML = d.categories.map((c) => `<div class="cat-title">${esc(c.name)}</div><div class="rec-grid">${c.models.map((m) => `
      <div class="rec ${m.fit}" data-rec="${esc(m.id)}">
        <div class="top"><span class="name">${esc(m.name)}</span>${badge(m.fit)}</div>
        <div class="desc">${esc(m.description)}</div>
        <div class="facts"><span>${m.params_b}B params</span><span><code>${m.quant}</code></span><span>~${fmtBytes(m.download_bytes)} download</span><span>~${fmtBytes(m.need_bytes)} RAM</span></div>
        <div class="rec-action"><button class="btn small ${m.fit === "too_large" ? "" : "primary"}" data-install="${esc(m.id)}" data-quant="${m.quant}">⬇ Install</button></div>
      </div>`).join("")}</div>`).join("");
    updateRecProgress();
  } catch (e) { $("#recList").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}
async function onRecClick(e) {
  const b = e.target.closest("[data-install]");
  if (b) {
    const card = b.closest(".rec");
    if ((card.classList.contains("too_large") || card.classList.contains("disk")) && !(await confirmModal("Too large for your RAM", "<p>This model doesn't fit in your free memory. It can only run by streaming from your SSD (well under 1 word per second), or may not load at all. Install anyway?</p>", "Install anyway", true))) return;
    b.disabled = true; b.innerHTML = '<span class="spinner"></span> Preparing…';
    try {
      const r = await api("/api/recommended/install", { body: { id: b.dataset.install, quant: b.dataset.quant } });
      state.recJobs[b.dataset.install] = r.job.id;
      if (r.plan_note) toast(r.plan_note, "", 7000);
      trackJob(r.job);
    } catch (err) { toast(err.message, "error", 10000); b.disabled = false; b.textContent = "⬇ Install"; }
  }
  const c = e.target.closest("[data-reccancel]");
  if (c) { await api(`/api/jobs/${c.dataset.reccancel}/cancel`, { body: {} }); pollJobs(); }
  const pv = e.target.closest("[data-preview]");
  if (pv) {
    $("#hugePlanCard").hidden = false;
    $("#hugePlanCard").scrollIntoView({ behavior: "smooth" });
    $("#hugePlan").innerHTML = '<div class="muted"><span class="spinner"></span> Reading available sizes from Hugging Face…</div>';
    try { renderPlan($("#hugePlan"), await api("/api/recommended/plan?id=" + encodeURIComponent(pv.dataset.preview))); }
    catch (err) { $("#hugePlan").innerHTML = `<div class="errbox">${esc(err.message)}</div>`; }
  }
}
$("#recList").addEventListener("click", onRecClick);
$("#hugeList").addEventListener("click", onRecClick);
$("#hugePlanClose").onclick = () => { $("#hugePlanCard").hidden = true; };

// ------------------------------------------------------------------ huge models
let hugeLoaded = 0;
async function loadHuge(force) {
  if (!force && Date.now() - hugeLoaded < 60000) return;
  hugeLoaded = Date.now();
  try {
    const d = await api("/api/huge");
    const m = d.max_dense_b, hw = state.hw;
    const line = (b, q) => b ? `<b>~${b}B</b> at <code>${q}</code>` : `none at <code>${q}</code>`;
    $("#hugeIntro").innerHTML = `<h3>🐘 What your PC can handle</h3>
      <div class="hw-grid">
        <div class="stat"><div class="label">Usable RAM now</div><div class="value">${fmtBytes(d.ram_budget)}</div></div>
        <div class="stat"><div class="label">Usable GPU VRAM</div><div class="value">${d.vram_budget ? fmtBytes(d.vram_budget) : "none"}</div></div>
        <div class="stat"><div class="label">Total for models</div><div class="value">${fmtBytes(d.budget_bytes)}</div></div>
        <div class="stat"><div class="label">Engine</div><div class="value">${esc(hw ? hw.backend : "")}</div></div>
      </div>
      <div class="reco">Biggest dense model that fits in memory: ${line(m.Q4_K_M, "Q4_K_M")} · ${line(m.IQ3_XXS, "IQ3_XXS")} · ${line(m.IQ2_M, "IQ2_M")}.
        MoE models (marked <span class="tag">MoE</span>) give you the most quality per second.</div>
      <div class="tip">⚠ Huge models are large downloads (10–130 GB) and slow on CPU. Make sure you have the disk space, and read the tips at the bottom.</div>`;
    $("#hugeList").innerHTML = d.categories.map((c) => `<div class="cat-title">${esc(c.name)}</div><div class="rec-grid">${c.models.map((x) => `
      <div class="rec ${x.fit}" data-rec="${esc(x.id)}">
        <div class="top"><span class="name">${esc(x.name)}</span>${badge(x.fit)}</div>
        <div class="desc">${esc(x.description)}</div>
        <div class="facts"><span>${x.params_b}B params</span>${x.moe ? `<span class="tag">MoE · ${x.active_b}B active</span>` : ""}
          <span><code>${x.quant}</code></span><span>~${fmtBytes(x.download_bytes)} download</span><span>~${fmtBytes(x.need_bytes)} RAM</span>
          <span>≈ ${fmtTps(x.est_tps)} tok/s</span></div>
        <div class="rec-action row" style="margin-top:2px">
          <button class="btn small" data-preview="${esc(x.id)}">Choose size…</button>
          <button class="btn small ${x.fit === "great" || x.fit === "tight" ? "primary" : ""}" data-install="${esc(x.id)}" data-quant="${x.quant}">⬇ Install ${x.quant}</button>
        </div>
      </div>`).join("")}</div>`).join("");
    updateRecProgress();
  } catch (e) { $("#hugeList").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; $("#hugeIntro").innerHTML = ""; }
}
function updateRecProgress() {
  for (const [rid, jid] of Object.entries(state.recJobs)) {
    const card = $(`.rec[data-rec="${CSS.escape(rid)}"]`); if (!card) continue;
    const j = state.jobs.find((x) => x.id === jid); const slot = $(".rec-action", card);
    if (!j) continue;
    if (j.status === "running") {
      slot.innerHTML = `<div class="inline-progress"><div class="meter-label"><span>${STAGE_LABEL[j.stage] || j.stage}…</span><span>${Math.round(j.progress * 100)}%</span></div>
        <div class="bar"><div class="bar-fill" style="width:${Math.round(j.progress * 100)}%"></div></div>
        <button class="btn small danger" style="margin-top:6px" data-reccancel="${j.id}">Cancel</button></div>`;
    } else {
      slot.innerHTML = j.status === "done" ? `<button class="btn small primary" data-chatwith-rec="${esc(j.result.path)}">✅ Installed · Chat</button>`
        : `<span style="color:var(--bad);font-size:12px">${esc(j.status === "cancelled" ? "Cancelled" : j.message)}</span> <button class="btn small" data-install="${esc(rid)}" data-quant="">Retry</button>`;
      delete state.recJobs[rid];
    }
  }
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-chatwith-rec]"); if (b) chatWith(b.dataset.chatwithRec); });

// ------------------------------------------------------------------ shrink tab
let shrinkSel = null, shrinkJob = null;
async function refreshShrinkSources() {
  await refreshLocal();
  const sel = $("#shrinkSource"), cur = sel.value;
  sel.innerHTML = '<option value="">— choose a model —</option>' + state.models.filter((m) => m.ok).map((m) =>
    `<option value="${esc(m.path)}">${esc(m.name)} · ${m.quant || "?"} · ${fmtBytes(m.size)}</option>`).join("");
  if (cur) sel.value = cur;
}
async function shrinkPreview() {
  const path = $("#shrinkSource").value;
  shrinkSel = null; $("#shrinkBtn").disabled = true; $("#shrinkTargets").innerHTML = ""; $("#shrinkInfo").textContent = "";
  if (!path) return;
  try {
    const d = await api("/api/shrink/preview", { body: { path } });
    $("#shrinkInfo").innerHTML = `Source: <b>${d.quant || "?"}</b>, ${fmtBytes(d.size)}${d.params_b ? `, ${d.params_b}B parameters` : ""}. Choose a target:`;
    $("#shrinkTargets").innerHTML = d.targets.map((t) => {
      const disabled = t.quant === d.quant || t.est_size >= d.size;
      return `<div class="target ${disabled ? "disabled" : ""}" data-q="${t.quant}" ${t.warning ? `data-warn="${esc(t.warning)}"` : ""}>
        <div class="q">${t.quant}</div><div class="lbl">${esc(t.label)}</div><div class="d">${esc(t.desc)}</div>
        <div class="d">≈ ${fmtBytes(t.est_size)} (${Math.round(100 * (1 - t.est_size / d.size))}% smaller)</div></div>`;
    }).join("");
  } catch (e) { $("#shrinkInfo").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}
$("#shrinkSource").onchange = shrinkPreview;
$("#shrinkTargets").addEventListener("click", (e) => {
  const t = e.target.closest(".target"); if (!t || t.classList.contains("disabled")) return;
  $$(".target").forEach((x) => x.classList.toggle("sel", x === t));
  shrinkSel = t.dataset.q; $("#shrinkBtn").disabled = false;
  if (t.dataset.warn) toast(t.dataset.warn, "warn", 8000);
});
$("#shrinkBtn").onclick = async () => {
  if (!shrinkSel) return;
  try {
    const r = await api("/api/shrink/start", { body: { path: $("#shrinkSource").value, target: shrinkSel } });
    shrinkJob = r.job.id; $("#shrinkResult").innerHTML = ""; $("#shrinkBtn").disabled = true; trackJob(r.job);
  } catch (e) { toast(e.message, "error", 10000); }
};
function updateShrinkProgress() {
  if (!shrinkJob) return;
  const j = state.jobs.find((x) => x.id === shrinkJob); if (!j) return;
  if (j.status === "running") {
    $("#shrinkProgress").innerHTML = `<div class="inline-progress" style="margin-top:12px"><div class="meter-label"><span>Shrinking to ${esc(shrinkSel)}… (this can take a few minutes)</span><span>${Math.round(j.progress * 100)}%</span></div>
      <div class="bar"><div class="bar-fill" style="width:${Math.round(j.progress * 100)}%"></div></div>
      <button class="btn small danger" style="margin-top:6px" data-cancel-shrink="${j.id}">Cancel</button></div>`;
    return;
  }
  $("#shrinkProgress").innerHTML = ""; $("#shrinkBtn").disabled = !shrinkSel;
  if (j.status === "done") {
    const r = j.result, max = Math.max(r.before_size, r.after_size);
    $("#shrinkResult").innerHTML = `<div class="compare">
      <div><b>✅ Done in ${r.seconds}s:</b> ${esc(r.path.split(/[\\/]/).pop())}</div>
      <div class="line"><span>Before</span><div class="b" style="width:${100 * r.before_size / max}%"></div><span>${fmtBytes(r.before_size)} ${r.source_quant || ""}</span></div>
      <div class="line"><span>After</span><div class="b after" style="width:${100 * r.after_size / max}%"></div><span>${fmtBytes(r.after_size)} ${r.target}</span></div>
      <div class="muted">Saved ${r.saved_percent}% (${fmtBytes(r.before_size - r.after_size)}).</div>
      <div class="row"><button class="btn primary" data-chatwith-rec="${esc(r.path)}">Chat with it</button></div></div>`;
  } else $("#shrinkResult").innerHTML = `<div class="errbox">${esc(j.message)}</div>`;
  shrinkJob = null;
}
document.addEventListener("click", async (e) => { const b = e.target.closest("[data-cancel-shrink]"); if (b) { await api(`/api/jobs/${b.dataset.cancelShrink}/cancel`, { body: {} }); pollJobs(); } });

// ------------------------------------------------------------------ settings
async function loadSettings() {
  try {
    const s = await api("/api/settings");
    $("#hfHint").textContent = s.hf_token_set ? `(saved: ${s.hf_token_hint})` : "(not set)";
    $("#ghHint").textContent = s.github_token_set ? `(saved: ${s.github_token_hint})` : "(not set)";
  } catch (e) { toast(e.message, "error"); }
}
$("#saveSettingsBtn").onclick = async () => {
  const body = {};
  if ($("#hfToken").value.trim()) body.hf_token = $("#hfToken").value.trim();
  if ($("#ghToken").value.trim()) body.github_token = $("#ghToken").value.trim();
  if (!Object.keys(body).length) { toast("Nothing to save: type a token first.", "warn"); return; }
  await api("/api/settings", { body }); $("#hfToken").value = $("#ghToken").value = "";
  toast("Saved", "ok"); loadSettings();
};
$("#clearTokensBtn").onclick = async () => { await api("/api/settings", { body: { hf_token: "", github_token: "" } }); toast("Tokens cleared", "ok"); loadSettings(); };
$("#clearChatsBtn").onclick = async () => {
  if (!(await confirmModal("Delete all chats?", "<p>This removes every saved conversation from this browser.</p>", "Delete all", true))) return;
  chats = []; currentId = null; saveChats(); renderChatList(); renderMessages();
};

// ------------------------------------------------------------------ agent mode
function showApproval(node, v) {
  const box = document.createElement("div");
  box.className = "approval" + (v.protected ? " protected" : "");
  box.dataset.call = v.id;
  box.innerHTML = `<div class="at">${v.protected ? "🔒 Review required: " : "🛠 Allow? "}${esc(v.title)}</div>
    ${v.detail ? `<div class="ad">${esc(v.detail)}</div>` : ""}
    ${v.where ? `<div class="muted" style="font-size:12px">in ${esc(v.where)}</div>` : ""}
    ${v.reason ? `<div class="ar">⚠ ${esc(v.reason)}</div>` : ""}
    ${v.preview ? `<pre>${esc(v.preview)}</pre>` : ""}
    <div class="row">
      <button class="btn small primary" data-ap="1">${v.protected ? "Approve once" : "Allow"}</button>
      <button class="btn small danger" data-ap="0">Deny</button>
      ${v.protected ? "" : `<button class="btn small ghost" data-ap="always">Always allow ${esc(v.name.replace("_", " "))}</button>`}
    </div><div class="done"></div>`;
  box.onclick = async (e) => {
    const b = e.target.closest("[data-ap]"); if (!b) return;
    const approve = b.dataset.ap !== "0", always = b.dataset.ap === "always";
    $$("button", box).forEach((x) => (x.disabled = true));
    $(".done", box).textContent = approve ? "Approved, running…" : "Denied.";
    try { await api("/api/agent/approve", { body: { id: v.id, approve, always } }); } catch (err) { toast(err.message, "error"); }
    $(".row", box).remove();
  };
  $(".bubble", node).append(box);
  const m = $("#messages"); m.scrollTop = m.scrollHeight;
}
async function updateAgentUI() {
  $("#agentToggle").classList.toggle("on", !!prefs.agent);
  $("#agentToggle").textContent = prefs.agent ? "🛠 Agent: on" : "🛠 Agent";
  $("#agentHint").hidden = !prefs.agent;
  if (prefs.agent) {
    try {
      const a = await api("/api/agent/settings");
      const term = { allow: "commands run automatically", ask: "asks before commands", deny: "no commands" }[a.tools.run_command];
      $("#agentHint").innerHTML = `Agent can create &amp; edit files in <code>${esc(a.workspace)}</code> · ${term}${a.sandbox ? " · sandbox on" : ""} · 🔒 protected actions always ask you · <a href="#" data-goto="settings">Permissions</a>`;
    } catch { /* ignore */ }
  }
}
$("#agentToggle").onclick = () => {
  prefs.agent = !prefs.agent; savePrefs(); updateAgentUI();
  if (prefs.agent) toast("Agent mode on: the AI can now work with files. Works best with 7B+ instruct models (Qwen 2.5/3, Llama 3.1).", "", 7000);
};

let agentCfg = null;
async function loadAgentSettings() {
  try {
    agentCfg = await api("/api/agent/settings");
    $("#presetSel").value = agentCfg.preset;
    $("#presetNote").textContent = agentCfg.preset === "custom" ? "Modified." : "";
    $("#wsInput").value = agentCfg.workspace;
    $("#outsideSel").value = agentCfg.outside_policy;
    $("#termSel").value = agentCfg.tools.run_command;
    $("#sandboxChk").checked = agentCfg.sandbox;
    $("#outsideSel").disabled = agentCfg.sandbox;
    $("#toolCount").textContent = Object.keys(agentCfg.tool_info).length;
    $("#toolsPanel").innerHTML = Object.entries(agentCfg.tool_info).map(([k, d]) => `<div class="trow">
      <div><span class="tn">${TOOL_ICON[k] || ""} ${k}</span> <span class="muted">${esc(d)}</span></div>
      <div class="seg">${["allow", "ask", "deny"].map((p) => `<button class="${p} ${agentCfg.tools[k] === p ? "sel" : ""}" data-tool="${k}" data-perm="${p}">${p[0].toUpperCase() + p.slice(1)}</button>`).join("")}</div></div>`).join("");
  } catch (e) { toast(e.message, "error"); }
}
async function saveAgent(body) {
  try { agentCfg = await api("/api/agent/settings", { body }); await loadAgentSettings(); updateAgentUI(); }
  catch (e) { toast(e.message, "error"); loadAgentSettings(); }
}
$("#presetSel").onchange = () => saveAgent({ preset: $("#presetSel").value, apply_preset: true });
$("#outsideSel").onchange = () => saveAgent({ outside_policy: $("#outsideSel").value });
$("#termSel").onchange = () => saveAgent({ tools: { run_command: $("#termSel").value } });
$("#sandboxChk").onchange = () => saveAgent({ sandbox: $("#sandboxChk").checked });
$("#toolsOpen").onclick = () => { $("#toolsPanel").hidden = !$("#toolsPanel").hidden; $("#toolsOpen").textContent = $("#toolsPanel").hidden ? "Open" : "Close"; };
$("#toolsPanel").onclick = (e) => { const b = e.target.closest("[data-tool]"); if (b) saveAgent({ tools: { [b.dataset.tool]: b.dataset.perm } }); };
$("#wsSave").onclick = () => saveAgent({ workspace: $("#wsInput").value }).then(() => toast("Workspace saved", "ok"));
$("#wsOpen").onclick = async () => { try { await api("/api/agent/open-workspace", { body: {} }); } catch (e) { toast(e.message, "error"); } };

// ------------------------------------------------------------------ updates
async function applyUpdate(info) {
  const ok = await confirmModal(`Update to ${info.latest}?`,
    `<p>The app will download the new version from <b>${esc(info.repo)}</b>, back up the current one, and restart.
     Your models, settings and chats are kept.</p>${info.notes ? `<pre style="white-space:pre-wrap;max-height:200px;overflow:auto">${esc(info.notes)}</pre>` : ""}`, "Update now");
  if (!ok) return;
  toast("Updating…", "", 4000);
  try {
    const r = await api("/api/update/apply", { body: {} });
    const extra = (r.kept_lists.length ? ` Your edited ${r.kept_lists.join(", ")} were kept (new versions saved as .new).` : "") +
      (r.deps_changed ? " New dependencies will be installed the next time you use the start script." : "");
    await restartApp(`Updated ${r.from} → ${r.to}.${extra}`);
  } catch (e) { toast(e.message, "error", 10000); }
}
async function restartApp(msg) {
  toast(msg + " Restarting…", "ok", 10000);
  try { await api("/api/update/restart", { body: {} }); } catch { /* server is going down */ }
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    try { const h = await fetch("/api/health"); if (h.ok) { location.reload(); return; } } catch { /* not up yet */ }
  }
  toast("The app didn't come back automatically. Close it and run the start script again.", "warn", 15000);
}
function showUpdateBanner(info) {
  const b = $("#updateBanner");
  if (!info || !info.available || localStorage.getItem("llm_skip_update") === info.latest) { b.hidden = true; return; }
  b.hidden = false;
  b.innerHTML = `<b>⬆ Update available: ${esc(info.latest)}</b> <span class="muted">(you have ${esc(info.current)})</span>
    <span class="notes">${esc((info.notes || "").split("\n")[0])}</span>
    <button class="btn small primary" id="ubNow">Update now</button><button class="btn small ghost" id="ubLater">Later</button>`;
  $("#ubNow").onclick = () => applyUpdate(info);
  $("#ubLater").onclick = () => { localStorage.setItem("llm_skip_update", info.latest); b.hidden = true; };
}
async function loadUpdateSettings() {
  try {
    const s = await api("/api/update/status");
    $("#verText").textContent = "v" + s.current;
    $("#updRepo").value = s.repo || "";
    $("#updAuto").checked = s.auto_check;
    $("#updRollback").disabled = !s.backups.length;
    $("#rbText").textContent = s.backups.length ? `Restore ${s.backups[0].name.split("-")[0]} (backup from before the last update).` : "No backup yet (made automatically before each update).";
  } catch (e) { toast(e.message, "error"); }
}
$("#updCheck").onclick = async () => {
  $("#updText").innerHTML = '<span class="spinner"></span> Checking…';
  try {
    const r = await api("/api/update/check?force=true");
    if (!r.configured) $("#updText").textContent = r.message;
    else if (r.error) $("#updText").textContent = r.error;
    else if (r.available) { $("#updText").textContent = `Version ${r.latest} is available.`; localStorage.removeItem("llm_skip_update"); showUpdateBanner(r); applyUpdate(r); }
    else $("#updText").textContent = `You're up to date (${r.current}).`;
  } catch (e) { $("#updText").textContent = e.message; }
};
$("#updRepoSave").onclick = async () => { try { await api("/api/update/options", { body: { repo: $("#updRepo").value } }); toast("Saved", "ok"); loadUpdateSettings(); } catch (e) { toast(e.message, "error"); } };
$("#updAuto").onchange = () => api("/api/update/options", { body: { auto_check: $("#updAuto").checked } });
$("#updRollback").onclick = async () => {
  if (!(await confirmModal("Roll back?", "<p>Restore the previous version of the app's code? Models, settings and chats are not affected.</p>", "Roll back", true))) return;
  try { const r = await api("/api/update/rollback", { body: {} }); await restartApp(`Restored ${r.restored}.`); } catch (e) { toast(e.message, "error"); }
};

// ------------------------------------------------------------------ init
(function init() {
  $("#systemPrompt").value = prefs.system;
  $("#tempRange").value = prefs.temp; $("#tempVal").textContent = (+prefs.temp).toFixed(2);
  $("#maxTokSelect").value = String(prefs.maxTok);
  $("#kvSelect").value = prefs.kv; $("#gpuSelect").value = prefs.gpu; $("#threadsInput").value = prefs.threads || "";
  if (prefs.ctx) $("#ctxSelect").value = String(prefs.ctx);
  if (!current()) currentId = chats[0]?.id || null;
  renderChatList(); renderMessages(); updateAgentUI();
  loadHardware().then(refreshLocal);
  pollStats(); setInterval(pollStats, 1500);
  pollJobs();
  api("/api/update/status").then((s) => { if (s.auto_check && s.repo) api("/api/update/check").then(showUpdateBanner).catch(() => {}); }).catch(() => {});
})();
