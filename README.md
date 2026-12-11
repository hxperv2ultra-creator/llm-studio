# 🦙 Local LLM Studio

Run open-source AI chat models (Llama, Qwen, Mistral, Gemma, Phi, DeepSeek…) **privately on your own computer**, even with little RAM.
The app checks your hardware, recommends models that fit, downloads them already shrunk (4-bit GGUF), can shrink models itself,
and gives you a clean chat window with a live memory monitor.

Everything runs locally. Nothing you type leaves your computer.

---

## 1. Install and start (one command)

You need **Python 3.10, 3.11 or 3.12** (3.12 recommended) and an internet connection for the first start.

### Windows
1. Install Python 3.12 from <https://www.python.org/downloads/>. In the installer, **tick "Add python.exe to PATH"**.
2. Unzip this folder somewhere (e.g. `Documents\local-llm-app`).
3. Double-click **`start.bat`**.

### macOS
1. Install Python 3.12 from <https://www.python.org/downloads/> (or `brew install python@3.12`).
2. Open **Terminal**, go to the folder and run:
   ```bash
   cd ~/Downloads/local-llm-app      # wherever you put it
   bash start.sh
   ```

### Linux
```bash
cd local-llm-app
bash start.sh
```
(If Python's venv module is missing on Ubuntu/Debian: `sudo apt install python3-venv`.)

**First start** takes a few minutes: it creates a private Python environment in `.venv` and installs everything
(a pre-built llama.cpp engine, so no compiler is needed). Later starts take seconds.
Your browser opens at **http://127.0.0.1:8000** automatically. Press `Ctrl+C` in the terminal window to stop the app.

Options: `bash start.sh --port 9000`, `bash start.sh --no-browser` (on Windows: `start.bat --port 9000`).

### GPU acceleration
| Hardware | What happens |
|---|---|
| **Apple Silicon (M1–M4)** | Metal GPU build is installed automatically. |
| **NVIDIA GPU** | The start script tries the CUDA build automatically (needs a recent NVIDIA driver; CUDA wheels support Python 3.10–3.12). If it can't load, it falls back to CPU. |
| **No GPU / other GPU** | CPU build. Works everywhere, just slower. |

To force the CPU build: set `LLM_APP_CPU_ONLY=1` before starting. To redo the install: delete the `.venv` folder and start again.

---

## 2. Using the app

The window works like a modern AI app: conversations on the left, the chat in the middle, and a message box at the bottom
with the **model picker**, **⚙ options** (context, KV cache, GPU, temperature, system prompt) and the **🛠 Agent** switch.

1. **📦 Get Models** → look at **"Your computer"** for the recommendation, then press **Install** on a model in
   **"Recommended for Your PC"** (green **Runs Great** badge = safe choice). Progress shows at the bottom-right; Cancel any time.
2. When it's done, press **Chat with it** (or pick it in the model picker under the message box; it loads automatically).
3. Type and press Enter. **■** stops the answer. **⏏ Unload model** (sidebar) frees the RAM instantly.

### Other ways to add models
- **Add Model from GitHub URL**: paste a GitHub repo *or* Hugging Face link and press **Auto-Install**. The app:
  1. looks for `.gguf` files in the repo's **Releases** and files,
  2. otherwise reads the **README/config files** for linked Hugging Face models (preferring trusted GGUF uploaders such as
     bartowski, unsloth, ggml-org, lmstudio-community and the official org),
  3. if only original (unquantized) weights are linked, finds a ready-made **GGUF conversion** on Hugging Face,
  4. if only a big F16/BF16/Q8_0 GGUF exists, offers to **download and shrink it** on your PC to the best size for your RAM.

  You get a preview card (model, source, download size, RAM needed, recommended quantization with a dropdown, and a warning
  if it won't fit) before anything is downloaded.
- **Search Hugging Face**: search any GGUF model, press **Choose size**, pick a preset (Ultra-Light / Balanced / High Quality).
- **My Models → Add a local .gguf**: register a file you already have (it is not copied). Or just drop `.gguf` files into the `models/` folder.

### 🐘 Huge Models
A separate tab for big models (20B–671B): MoE models like **Qwen 3 30B-A3B**, **gpt-oss 20B/120B** and **Llama 4 Scout**,
dense 24–32B and 70B+ models (**Qwen 3 32B, Gemma 3 27B, Llama 3.3 70B, Qwen 2.5 72B**), and frontier-scale ones
(**Qwen 3 235B, DeepSeek R1 671B**). For each one the app:
- picks the best quantization that fits your RAM (+ GPU VRAM), going down to 2-bit `IQ2_M`/`IQ2_XXS` for the biggest models,
- shows a badge: **Runs Great**, **Tight Fit**, **Streams from Disk** (bigger than RAM: runs via mmap from your SSD, well under
  1 word/s) or **Too Large**,
- gives a rough speed estimate (tokens/second), and a **Choose size…** preview with every available file.

GPU + CPU split is automatic, and MoE models are highlighted because they're the fastest way to run "huge" on a normal PC.
Edit `huge_models.json` to change the list (same format as `recommended_models.json`, plus `active_b` and `kv_mb_per_1k`).

### 🛠 Agent mode: let the AI create files and run commands
Press **🛠 Agent** in the message box. The AI can then **list, read, create, edit and delete files** and **run terminal commands**
(cmd/PowerShell on Windows, bash/zsh on Mac/Linux). It works in a **workspace folder** (default `~/LocalLLMStudio-Workspace`,
change it in Settings) and every action shows up in the chat as a card with the result. Works best with 7B+ instruct models
(Qwen 2.5/3, Llama 3.1, Qwen Coder).

**Settings → Agent Permissions** (same idea as agent IDEs):
| Setting | Options |
|---|---|
| Security Preset | **Full access (protected)** (default), Balanced, Safe, or Custom |
| Outside of workspace file access | Allow / Ask / Deny |
| Terminal Command Auto Execution | Always Proceed / Always Ask / Off |
| Sandbox Mode | file tools limited to the workspace, and every command needs approval |
| Tool Permissions | Allow / Ask / Deny for each tool |

**🔒 Protected actions always need your review**, in every preset, even with "Always Proceed" or "Always allow". This check runs
in the app's backend before anything executes, so the AI can't skip it, and "Always allow" is never offered for these. Protected:
- system folders: `C:\Windows`, Program Files, ProgramData, boot/recovery, startup programs; `/etc`, `/usr`, `/System`, `/Library`, `/boot`… on Mac/Linux,
- the registry, boot settings, services, scheduled tasks, firewall/Defender, user accounts, environment variables,
- deleting folders or files outside the workspace, and any delete/format/wipe command (`rm`, `del`, `rd`, `Remove-Item`, `format`, `diskpart`…),
- admin rights (`sudo`, `runas`), installing software system-wide, shutdown/restart, force-killing programs,
- download-and-run (`curl … | sh`, `iex`), hidden/encoded commands, and scripts in the workspace that do any of the above,
- your keys and shell config (`~/.ssh`, `~/.aws`, `.bashrc`…) and the app's own folder (so it can't change its own permissions).

Honest limits: detection is pattern-based and errs on the side of asking, but no pattern list catches everything a program could
do. For code you don't trust, turn on **Sandbox Mode** or **Safe**, and read approval cards before pressing Approve.

### Shrink a Model
The **🗜 Shrink a Model** tab re-quantizes any GGUF in your list (e.g. F16 → Q4_K_M) with a progress bar and a before/after size
comparison. It uses llama.cpp's own quantizer (`llama_model_quantize`, the same code as the `llama-quantize` tool) that ships inside
llama-cpp-python, so nothing extra is needed. For best quality shrink from F16/BF16/Q8_0, not from an already small file.

### Chat features
Streaming replies, Markdown and code blocks with Copy buttons, collapsible "thinking" for reasoning models (DeepSeek-R1, Qwen 3),
Regenerate, multiple saved chats (stored in your browser), system prompt, temperature and max-reply length.
Long conversations are automatically trimmed (oldest messages first) to fit the context window.

### Load options (⚙ Options next to Load)
- **Context length**: how much text the model can "see" at once. More context = more RAM. 4k–8k is plenty for chat.
- **KV cache**: `q8_0` (default) halves the conversation memory with no noticeable quality change; `q4_0` saves more.
- **GPU offload**: Auto puts as many layers on your GPU as fit and keeps the rest on the CPU.
- The box below shows how much RAM the model will need **before** you load it. If it doesn't fit, you get a warning and must confirm.

### ⬆ Automatic updates
The app checks its GitHub repository (set in `update.json` or **Settings → Updates**) when it opens. If there's a newer
release, a banner shows what's new with **Update now** / **Later**. Nothing is installed until you confirm. Updating:
- downloads the new version, backs up the current code to `data/backups/`, replaces only the app's code files and restarts,
- never touches `models/`, `data/` (settings, permissions, tokens) or your chats,
- keeps your own edits to `recommended_models.json` / `huge_models.json` (the new version is saved next to them as `.new`),
- reinstalls dependencies on the next start if `requirements.txt` changed.
**Roll back** in Settings restores the previous version. For a private repository, add a GitHub token (read access) in Settings.

To publish an update yourself: bump `VERSION` in `app/version.py`, push, and create a GitHub release tagged `vX.Y.Z`.

---

## 3. How it keeps RAM low but quality high

A model's weights are normally stored as 16-bit numbers: a 7B model is about **15 GB**. This app uses three techniques:

| Technique | What it does | Saving |
|---|---|---|
| **4/5-bit K-quant GGUF** (`Q4_K_M`, `IQ4_XS`, `Q5_K_M`) | Stores weights in small blocks with their own scales, and keeps the most sensitive tensors at higher precision (mixed 4/6-bit). | 7B: 15 GB → **4.7 GB** (Q4_K_M, −69%), 5.4 GB (Q5_K_M, −64%), 3.8 GB (Q3_K_M, −75%) |
| **Quantized KV cache** (`q8_0`) | The "memory" of the conversation is stored in 8-bit instead of 16-bit (uses flash attention). | −47% of context memory (e.g. 1 GB → 0.53 GB for 8B at 8k context) |
| **Memory-mapping (mmap)** | The model file is mapped, not copied, into memory. The OS loads pages on demand and there is never a second copy. | Instant loads, no RAM spike while loading |

Why quality survives: neural-network weights are mostly small, smoothly distributed numbers. Block-wise quantization with per-block
scales captures them very accurately; K-quants spend extra bits on the layers that matter most (attention values, some feed-forward
layers). Published llama.cpp measurements show Q4_K_M raises perplexity (prediction error) by only about 1–3% versus the original 16-bit
model on 7–8B models, and Q5_K_M by about 1% or less. Below ~3.5 bits per weight quality drops faster, which is why **Q4_K_M is the default** and Ultra-Light is only suggested
when nothing else fits. A bigger model at Q4 almost always beats a smaller model at Q8.

Other safety nets: the app estimates RAM (weights + KV cache + compute buffers) from the GGUF header before loading, warns you when it
won't fit, offloads only as many layers to the GPU as fit in VRAM, and falls back to safer settings (no flash attention, then CPU-only)
if a fast setting fails to load.

---

## 4. Architecture

```
Browser (single page: app/static/index.html + app.js + style.css)
   │  JSON / streaming NDJSON over http://127.0.0.1 only
FastAPI server (app/main.py)
   ├── hardware.py   RAM/CPU/GPU detection, memory budget, recommendations
   ├── engine.py     load/unload, streaming chat, agent loop, stop, context trimming (llama-cpp-python)
   ├── agent.py      file/terminal tools, permissions, protected-action review, approvals
   ├── updater.py    GitHub update check, backup, install, rollback, restart
   ├── installer.py  GitHub/HF URL inspection, install plans, recommended list, install jobs
   ├── hub.py        Hugging Face REST API (search, file lists, GGUF grouping)
   ├── jobs.py       background jobs, resumable downloads (HTTP Range), cancel + cleanup
   ├── shrink.py     quantization in a separate process (cancellable)
   ├── gguf_meta.py  tiny GGUF header reader (params, layers, quant type, integrity check)
   └── net.py        stdlib HTTP client (tokens never forwarded to other hosts)
models/   downloaded & shrunk models          data/   settings.json, agent_settings.json, linked models
recommended_models.json / huge_models.json   the curated lists (edit freely)
```

---

## 5. Editing the recommended list

Open `recommended_models.json` in any text editor. Each entry:

```json
{
  "id": "qwen2.5-7b",                       // unique id
  "name": "Qwen 2.5 7B Instruct",
  "category": "Best Overall",               // must match one of "categories"
  "params_b": 7.6,                          // size in billions of parameters (used for RAM estimates)
  "repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",  // Hugging Face repo with GGUF files
  "description": "One line about what it's best at.",
  "search": "Qwen2.5-7B-Instruct",          // optional: fallback search if the repo disappears
  "quant": "Q4_K_M"                         // optional: force a quantization
}
```
Reload the Get Models tab to see your changes.

---

## 6. Tokens (optional) and privacy

- **Hugging Face token**: needed only for *gated* models (you must first accept the model's license on huggingface.co).
  Create a "Read" token at <https://huggingface.co/settings/tokens> and paste it in **⚙ Settings**.
- **GitHub token**: only if you inspect many GitHub repos and hit GitHub's rate limit (60 requests/hour without a token).
- Tokens are stored in `data/settings.json` on your computer and only sent to huggingface.co / api.github.com.
- The server listens on `127.0.0.1` only, so other devices on your network can't use it, and it rejects requests from other websites.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Reinstall Python and tick **Add python.exe to PATH**. |
| "llama-cpp-python failed to load" (Windows) | Install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), delete `.venv`, run `start.bat` again. |
| Install tries to compile and fails | Use Python 3.10–3.12 (pre-built engines exist for these), delete `.venv`, start again. |
| "Not enough free memory" warning | Close browsers/games, lower Context length, choose `q4_0` KV cache, or install a smaller quantization (Q3_K_M) or a smaller model. |
| A new model family fails to load ("unknown architecture") | Update the engine: delete `.venv` and start again (installs the newest llama-cpp-python). |
| Download stopped | Press Install again: it resumes where it stopped. **My Models** shows unfinished downloads and lets you delete them. |
| Very slow replies | Normal on CPU for 7B+ models (2–10 words/s). Try a 3–4B model, or use a GPU build. |
| GitHub repo "not supported" | It doesn't contain or link to GGUF model weights. Paste the model's Hugging Face URL instead. Original safetensors weights can be converted online at <https://huggingface.co/spaces/ggml-org/gguf-my-repo>. |
| Port 8000 busy | The app picks the next free port automatically; the terminal shows the address. |
