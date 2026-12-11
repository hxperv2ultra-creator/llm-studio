"""Agent mode: lets the model create/read/edit files and (optionally) run terminal
commands on your PC, controlled by permission settings.

The model calls tools with simple XML-like tags, which small local models follow
far more reliably than JSON (no escaping of file contents needed):

  <tool name="list_dir" path="."/>
  <tool name="read_file" path="notes/todo.md"/>
  <tool name="write_file" path="notes/todo.md">file content</tool>
  <tool name="edit_file" path="app.py"><find>old text</find><replace>new text</replace></tool>
  <tool name="make_dir" path="src/utils"/>
  <tool name="run_command">python --version</tool>
"""
from __future__ import annotations

import html
import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .config import DATA_DIR

AGENT_FILE = DATA_DIR / "agent_settings.json"
DEFAULT_WORKSPACE = Path.home() / "LocalLLMStudio-Workspace"

TOOLS = {
    "list_dir": "List files and folders",
    "read_file": "Read a text file",
    "write_file": "Create or overwrite a file",
    "edit_file": "Replace text inside a file",
    "make_dir": "Create a folder",
    "delete_path": "Delete a file or folder",
    "run_command": "Run a terminal command (cmd / PowerShell / bash)",
}
PERMS = ("allow", "ask", "deny")

# Protected actions (system folders, registry, deletes, installs, reboots...) ALWAYS need the user's
# review, in every preset, even with "Always proceed". See protected_reason() below.
PRESETS = {
    "full": {"outside_policy": "allow", "sandbox": False,
             "tools": {k: "allow" for k in TOOLS}},
    "balanced": {"outside_policy": "ask", "sandbox": False,
                 "tools": {"list_dir": "allow", "read_file": "allow", "write_file": "allow", "edit_file": "allow",
                           "make_dir": "allow", "delete_path": "ask", "run_command": "ask"}},
    "safe": {"outside_policy": "deny", "sandbox": True,
             "tools": {"list_dir": "allow", "read_file": "allow", "write_file": "ask", "edit_file": "ask",
                       "make_dir": "ask", "delete_path": "ask", "run_command": "deny"}},
}
DEFAULTS = {"preset": "full", "workspace": str(DEFAULT_WORKSPACE), **PRESETS["full"]}

MAX_READ = 100_000
MAX_WRITE = 2_000_000
MAX_OUTPUT = 8_000
CMD_TIMEOUT = 120
MAX_STEPS = 12

_lock = threading.Lock()


# ------------------------------------------------------------------ settings

def load_agent_settings() -> dict:
    data = json.loads(json.dumps(DEFAULTS))
    if AGENT_FILE.exists():
        try:
            saved = json.loads(AGENT_FILE.read_text("utf-8"))
            data.update({k: v for k, v in saved.items() if k in DEFAULTS and k != "tools"})
            data["tools"].update({k: v for k, v in (saved.get("tools") or {}).items() if k in TOOLS and v in PERMS})
        except (OSError, ValueError):
            pass
    return data


def save_agent_settings(update: dict) -> dict:
    with _lock:
        cur = load_agent_settings()
        if update.get("preset") in PRESETS and update.get("apply_preset"):
            cur.update(json.loads(json.dumps(PRESETS[update["preset"]])))
            cur["preset"] = update["preset"]
        else:
            changed = False
            if update.get("outside_policy") in PERMS:
                cur["outside_policy"] = update["outside_policy"]; changed = True
            if isinstance(update.get("sandbox"), bool):
                cur["sandbox"] = update["sandbox"]; changed = True
            for k, v in (update.get("tools") or {}).items():
                if k in TOOLS and v in PERMS:
                    cur["tools"][k] = v; changed = True
            if changed:
                cur["preset"] = next((n for n, p in PRESETS.items()
                                      if p["outside_policy"] == cur["outside_policy"] and p["sandbox"] == cur["sandbox"]
                                      and p["tools"] == cur["tools"]), "custom")
        if isinstance(update.get("workspace"), str) and update["workspace"].strip():
            ws = Path(update["workspace"].strip().strip('"')).expanduser()
            if ws.exists() and not ws.is_dir():
                raise RuntimeError("Workspace must be a folder.")
            cur["workspace"] = str(ws.resolve())
        AGENT_FILE.write_text(json.dumps(cur, indent=2), "utf-8")
        return cur


def workspace() -> Path:
    ws = Path(load_agent_settings()["workspace"]).expanduser()
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


# ------------------------------------------------------------------ prompt

def system_prompt(user_system: str = "") -> str:
    s = load_agent_settings()
    ws = workspace()
    allowed = [n for n, p in s["tools"].items() if p != "deny"]
    lines = [
        "You are a helpful assistant running locally on the user's computer, with tools to work with files.",
        f"Your working folder (workspace) is: {ws}",
        "Use relative paths (they are inside the workspace).",
        "",
        "To use a tool, write ONE tool tag and then STOP writing. The tool result will be sent back to you.",
        "Available tools:",
    ]
    examples = {
        "list_dir": '<tool name="list_dir" path="."/>',
        "read_file": '<tool name="read_file" path="notes.txt"/>',
        "write_file": '<tool name="write_file" path="hello.py">print("Hello")\n</tool>   (full file content between the tags)',
        "edit_file": '<tool name="edit_file" path="hello.py"><find>Hello</find><replace>Hi</replace></tool>',
        "make_dir": '<tool name="make_dir" path="src"/>',
        "delete_path": '<tool name="delete_path" path="old_notes.txt"/>',
        "run_command": "<tool name=\"run_command\">python hello.py</tool>",
    }
    for n in allowed:
        lines.append(f"- {n}: {TOOLS[n]}. Example: {examples[n]}")
    lines += [
        "",
        "Rules: only use a tool when the user asks for something that needs it. Never invent tool results.",
        "Write complete file contents (no placeholders). After the work is done, briefly tell the user what you did.",
    ]
    if user_system.strip():
        lines += ["", "Additional instructions from the user:", user_system.strip()]
    return "\n".join(lines)


# ------------------------------------------------------------------ parsing

TOOL_RE = re.compile(
    r'<tool\s+name="(?P<name>[a-z_]+)"(?P<attrs>[^>]*?)(?:/>|>(?P<body>[\s\S]*?)</tool>)', re.I)
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')


def find_tool_call(text: str):
    """Return (match, call) for the first complete tool tag in text, else (None, None)."""
    m = TOOL_RE.search(text)
    if not m:
        return None, None
    attrs = dict(ATTR_RE.findall(m.group("attrs") or ""))
    body = m.group("body")
    call = {"id": uuid.uuid4().hex[:10], "name": m.group("name").lower(), "path": attrs.get("path", ""),
            "body": body if body is not None else ""}
    if call["name"] == "edit_file":
        f = re.search(r"<find>([\s\S]*?)</find>", call["body"])
        r = re.search(r"<replace>([\s\S]*?)</replace>", call["body"])
        call["find"] = f.group(1) if f else ""
        call["replace"] = r.group(1) if r else ""
    if call["name"] == "write_file" and call["body"].startswith("\n"):
        call["body"] = call["body"][1:]
    return m, call


def history_to_messages(messages: list[dict]) -> list[dict]:
    """Assistant messages contain <tool_result> blocks inline; split them into proper turns."""
    out = []
    for m in messages:
        if m["role"] != "assistant" or "<tool_result" not in m["content"]:
            out.append(m)
            continue
        parts = re.split(r"(<tool_result[^>]*>[\s\S]*?</tool_result>)", m["content"])
        for p in parts:
            if not p.strip():
                continue
            if p.startswith("<tool_result"):
                body = re.sub(r"^<tool_result[^>]*>|</tool_result>$", "", p)
                out.append({"role": "user", "content": "[Tool result]\n" + html.unescape(body)})
            else:
                out.append({"role": "assistant", "content": p})
    # merge consecutive same-role messages (some chat templates require alternation)
    merged: list[dict] = []
    for m in out:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
            merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + "\n\n" + m["content"]}
        else:
            merged.append(dict(m))
    return merged


# ------------------------------------------------------------------ permission checks

def _resolve(path: str) -> Path:
    ws = workspace()
    p = Path(path.strip() or ".").expanduser()
    if not p.is_absolute():
        p = ws / p
    return p.resolve()


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


# ------------------------------------------------------------------ protected actions (always reviewed)

from .config import ROOT as APP_ROOT  # noqa: E402

_HOME = Path.home()


def _protected_roots() -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = [(APP_ROOT.resolve(), "this app's own folder (incl. its permission settings)")]
    if os.name == "nt":
        sysroot = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        drive = Path(sysroot.drive + "\\")
        for p, why in [
            (sysroot, "the Windows system folder"),
            (Path(os.environ.get("ProgramFiles", drive / "Program Files")), "Program Files"),
            (Path(os.environ.get("ProgramFiles(x86)", drive / "Program Files (x86)")), "Program Files (x86)"),
            (Path(os.environ.get("ProgramData", drive / "ProgramData")), "ProgramData"),
            (drive / "Boot", "boot files"), (drive / "Recovery", "recovery files"),
            (drive / "System Volume Information", "system restore data"), (drive / "$Recycle.Bin", "the recycle bin"),
            (_HOME / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup", "startup programs"),
            (_HOME / "AppData" / "Local" / "Microsoft", "Microsoft app data"),
        ]:
            roots.append((p, why))
    else:
        for p in ["/etc", "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/boot", "/sys", "/proc", "/dev",
                  "/var", "/opt", "/root", "/snap", "/System", "/Library", "/Applications", "/private", "/cores"]:
            roots.append((Path(p), f"the system folder {p}"))
        roots += [(_HOME / "Library" / "LaunchAgents", "startup agents"), (_HOME / ".config" / "autostart", "autostart"),
                  (_HOME / ".config" / "systemd", "user services")]
    for name in (".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".bashrc", ".bash_profile", ".zshrc",
                 ".profile", ".zprofile", ".gitconfig", ".npmrc", ".pypirc", ".netrc"):
        roots.append((_HOME / name, f"the sensitive file/folder ~/{name}"))
    return roots


def _norm(p: Path) -> str:
    return os.path.normcase(str(p))


def protected_path_reason(p: Path) -> str | None:
    """Why touching this path is a major change (None if it isn't)."""
    np = _norm(p)
    if p == Path(p.anchor) or p == _HOME:
        return "the whole drive root or your home folder"
    for root, why in _protected_roots():
        nr = _norm(root)
        if np == nr or np.startswith(nr.rstrip("\\/") + os.sep):
            return why
    return None


# Command patterns that always need review. Matching is deliberately broad: a false alarm only
# means one extra click, a miss could damage the system.
_CMD_RULES: list[tuple[str, str]] = [
    (r"\b(rm|rmdir|del|erase|rd|unlink|shred|rimraf|trash)\b|remove-item|\bri\b|-delete\b|clear-content|git\s+clean|git\s+reset\s+--hard|git\s+push\s+.*--force",
     "deletes or overwrites files"),
    (r"\b(format|diskpart|mkfs\S*|fdisk|parted|gdisk|wipefs|dd)\b|diskutil\s+(erase|partition|zero)|cipher\s+/w|clear-disk|initialize-disk|format-volume",
     "formats or modifies disks"),
    (r"\breg(\.exe)?\s+(add|delete|import|load|restore|copy)|regedit|hklm:|hkcu:|hkey_|set-itemproperty|new-itemproperty|remove-itemproperty",
     "changes the Windows registry"),
    (r"\b(bcdedit|bootrec|bcdboot|efibootmgr|grub-install|update-grub|nvram|csrutil|spctl)\b", "changes boot or system-security settings"),
    (r"\b(sudo|su|doas|runas|pkexec|gsudo)\b|-verb\s+runas", "runs with administrator/root rights"),
    (r"\b(takeown|icacls|cacls|attrib|chown|chgrp|setfacl)\b|\bchmod\b.*(-r\b|777|/\s*$)", "changes file ownership or permissions"),
    (r"\b(net\s+(user|localgroup|share|accounts)|useradd|userdel|usermod|passwd|dscl|lusrmgr)\b", "changes user accounts"),
    (r"\b(shutdown|reboot|restart-computer|stop-computer|halt|poweroff|logoff)\b|init\s+[06]", "shuts down or restarts the computer"),
    (r"\b(systemctl|service|launchctl|schtasks|crontab|sc(\.exe)?\s+(create|delete|config|stop)|new-service|set-service|at\s+\d)",
     "changes system services or scheduled tasks"),
    (r"\b(taskkill|pkill|killall|stop-process)\b|\bkill\s+-9", "force-kills programs"),
    (r"\b(apt|apt-get|dpkg|yum|dnf|pacman|zypper|snap|flatpak|winget|choco|scoop|msiexec|softwareupdate|installer)\b|brew\s+(install|uninstall|remove)|\b(pip|pip3|npm|pnpm|yarn)\s+.*(-g\b|--global|--user\b)",
     "installs or removes software system-wide"),
    (r"set-executionpolicy|\bsetx\b|\[environment\]::setenvironmentvariable|netsh|set-mppreference|add-mppreference|vssadmin|wbadmin|wmic|bitsadmin|certutil|\bfirewall",
     "changes system security, network or environment settings"),
    (r"(curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)[^|]*\|\s*(sh|bash|zsh|iex|python|powershell|pwsh)|\biex\b|invoke-expression|-enc(odedcommand)?\b|frombase64string|base64\s+(-d|--decode)",
     "downloads and runs code, or runs hidden (encoded) commands"),
    (r"127\.0\.0\.1|localhost|/api/agent|agent_settings", "talks to this app's own controls"),
    (r"\\windows\\|system32|syswow64|program\s*files|programdata|/etc/|/usr/|/system/|/library/|/boot/|/bin/|/sbin/|~/\.ssh|\.ssh[/\\]|\.bashrc|\.zshrc|\.profile",
     "touches a protected system location"),
    (r">\s*/dev/sd|>\s*\\\\\.\\physicaldrive|:\(\)\s*\{", "writes directly to a disk or runs a fork bomb"),
]
_CMD_RES = [(re.compile(rx, re.I), why) for rx, why in _CMD_RULES]


_SCRIPT_EXT = (".py", ".js", ".mjs", ".cjs", ".ts", ".bat", ".cmd", ".ps1", ".sh", ".bash", ".zsh", ".vbs", ".rb", ".pl", ".php")
_SCRIPT_RISK = re.compile(
    r"shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir|\.unlink\(|send2trash|winreg|_winreg|ctypes|os\.system|"
    r"subprocess|os\.popen|fs\.(rm|rmdir|unlink)|rmSync|unlinkSync|child_process|exec\(|eval\(|"
    r"File\.Delete|Directory\.Delete|FileUtils\.rm|Registry", re.I)


def _script_reason(cmd: str) -> str | None:
    """If the command runs a script file, check what the script does (so the model can't hide a
    dangerous action inside a file it wrote and then run it)."""
    ws = workspace()
    for tok in re.findall(r'"([^"]+)"|\'([^\']+)\'|(\S+)', cmd):
        t = next(x for x in tok if x)
        if not t.lower().endswith(_SCRIPT_EXT):
            continue
        p = Path(t).expanduser()
        p = (p if p.is_absolute() else ws / p).resolve()
        if not p.is_file():
            continue
        try:
            code = p.read_text("utf-8", errors="replace")[:300_000]
        except OSError:
            continue
        hits = [why for rx, why in _CMD_RES if rx.search(code)]
        if _SCRIPT_RISK.search(code):
            hits.append("deletes files, edits the registry or starts other programs")
        if hits:
            return f"This runs the script {p.name}, which " + " and ".join(dict.fromkeys(hits)) + "."
    return None


def protected_reason(call: dict) -> str | None:
    """Major / system-critical actions. These ALWAYS require the user's review, no matter which
    preset or 'always allow' setting is active. Enforced here in the backend, not only in the UI."""
    name = call["name"]
    if name == "run_command":
        cmd = call["body"]
        hits = [why for rx, why in _CMD_RES if rx.search(cmd)]
        if hits:
            return "This command " + " and ".join(dict.fromkeys(hits)) + "."
        return _script_reason(cmd)
    p = _resolve(call["path"])
    why = protected_path_reason(p)
    if why and name not in ("list_dir", "read_file"):
        return f"This changes {why}."
    if why and name == "read_file" and any(k in _norm(p) for k in (".ssh", ".gnupg", ".aws", ".azure", ".netrc", ".npmrc", ".pypirc", ".kube", ".docker")):
        return f"This reads {why}, which can contain passwords or keys."
    if name == "delete_path":
        if p.is_dir():
            n = sum(1 for _ in p.rglob("*")) if _inside(p, workspace()) else -1
            return f"This deletes a whole folder{f' ({n} items)' if n >= 0 else ''}."
        if not _inside(p, workspace()):
            return "This deletes a file outside the workspace."
    if name in ("write_file", "edit_file") and p.exists() and not _inside(p, workspace()):
        return "This overwrites an existing file outside the workspace."
    if name == "write_file" and p.suffix.lower() in (".bat", ".cmd", ".ps1", ".vbs", ".reg", ".sh", ".command", ".plist",
                                                     ".service", ".desktop", ".lnk", ".scr", ".exe", ".msi", ".dll") \
            and not _inside(p, workspace()):
        return "This creates an executable/script file outside the workspace."
    return None


def decide(call: dict) -> tuple[str, str]:
    """Return (decision, reason): decision is allow | ask | deny.
    Sets call["protected"] = True when the action must be reviewed regardless of settings."""
    s = load_agent_settings()
    name = call["name"]
    if name not in TOOLS:
        return "deny", f"Unknown tool '{name}'."
    perm = s["tools"].get(name, "ask")
    if perm == "deny":
        return "deny", f"The '{name}' tool is turned off in Agent permissions."
    outside_reason = ""
    if name != "run_command":
        p = _resolve(call["path"])
        if not _inside(p, workspace()):
            if s["sandbox"]:
                return "deny", f"Sandbox mode is on: {p} is outside the workspace."
            pol = s["outside_policy"]
            if pol == "deny":
                return "deny", f"Access outside the workspace is blocked ({p})."
            if pol == "ask":
                perm, outside_reason = "ask", f"Outside the workspace: {p}"
    elif s["sandbox"] and perm == "allow":
        perm = "ask"  # sandbox: never run commands without approval
    prot = protected_reason(call)
    if prot:
        call["protected"] = True
        return "ask", prot  # can't be skipped: not by presets, "Always proceed" or "always allow"
    return perm, outside_reason


def describe(call: dict) -> dict:
    """Short preview for the approval card."""
    name = call["name"]
    if name == "run_command":
        return {"title": "Run command", "detail": call["body"].strip(), "where": str(workspace())}
    p = _resolve(call["path"])
    if name == "write_file":
        exists = p.exists()
        return {"title": ("Overwrite file" if exists else "Create file"), "detail": str(p),
                "preview": call["body"][:4000], "size": len(call["body"].encode("utf-8"))}
    if name == "edit_file":
        return {"title": "Edit file", "detail": str(p), "preview": f"- {call['find'][:1500]}\n+ {call['replace'][:1500]}"}
    if name == "make_dir":
        return {"title": "Create folder", "detail": str(p)}
    if name == "delete_path":
        return {"title": "Delete " + ("folder" if p.is_dir() else "file"), "detail": str(p)}
    return {"title": TOOLS.get(name, name), "detail": str(p)}


# ------------------------------------------------------------------ execution

def execute(call: dict) -> tuple[str, str]:
    """Run an approved tool. Returns (status, text) where status is ok | error."""
    name = call["name"]
    try:
        if name == "run_command":
            return _run_command(call["body"].strip())
        p = _resolve(call["path"])
        if name == "list_dir":
            if not p.is_dir():
                return "error", f"Not a folder: {p}"
            items = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:300]
            lines = [f"{'[dir] ' if i.is_dir() else ''}{i.name}{'' if i.is_dir() else f'  ({i.stat().st_size} bytes)'}"
                     for i in items]
            return "ok", f"{p}:\n" + ("\n".join(lines) or "(empty)")
        if name == "read_file":
            if not p.is_file():
                return "error", f"File not found: {p}"
            data = p.read_bytes()[:MAX_READ]
            if b"\x00" in data[:4000]:
                return "error", "That looks like a binary file; only text files can be read."
            text = data.decode("utf-8", "replace")
            more = " (truncated)" if p.stat().st_size > MAX_READ else ""
            return "ok", f"{p}{more}:\n{text}"
        if name == "write_file":
            content = call["body"]
            if len(content.encode("utf-8")) > MAX_WRITE:
                return "error", "File content is too large (max 2 MB)."
            p.parent.mkdir(parents=True, exist_ok=True)
            existed = p.exists()
            p.write_text(content, "utf-8", newline="")
            return "ok", f"{'Overwrote' if existed else 'Created'} {p} ({len(content.encode('utf-8'))} bytes)."
        if name == "edit_file":
            if not p.is_file():
                return "error", f"File not found: {p}"
            text = p.read_text("utf-8", errors="replace")
            if not call["find"]:
                return "error", "edit_file needs <find>…</find> text."
            n = text.count(call["find"])
            if n == 0:
                return "error", "The <find> text was not found in the file. Read the file first and copy the text exactly."
            p.write_text(text.replace(call["find"], call["replace"], 1), "utf-8", newline="")
            return "ok", f"Edited {p} (replaced 1 of {n} match{'es' if n > 1 else ''})."
        if name == "make_dir":
            p.mkdir(parents=True, exist_ok=True)
            return "ok", f"Folder ready: {p}"
        if name == "delete_path":
            import shutil
            if not p.exists():
                return "error", f"Not found: {p}"
            if p == workspace():
                return "error", "Refusing to delete the whole workspace."
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
            return "ok", f"Deleted {p}"
        return "error", f"Unknown tool {name}"
    except PermissionError:
        return "error", "Permission denied by the operating system."
    except OSError as e:
        return "error", f"{e.__class__.__name__}: {e}"


def _run_command(cmd: str) -> tuple[str, str]:
    if not cmd:
        return "error", "Empty command."
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, shell=True, cwd=workspace(), capture_output=True, text=True,
                              timeout=CMD_TIMEOUT, stdin=subprocess.DEVNULL, errors="replace",
                              creationflags=0x08000000 if os.name == "nt" else 0)
    except subprocess.TimeoutExpired:
        return "error", f"Command timed out after {CMD_TIMEOUT}s."
    out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    if len(out) > MAX_OUTPUT:
        out = out[:MAX_OUTPUT // 2] + "\n…(output truncated)…\n" + out[-MAX_OUTPUT // 2:]
    return ("ok" if proc.returncode == 0 else "error"), \
        f"$ {cmd}\n(exit code {proc.returncode}, {time.time() - t0:.1f}s)\n{out.strip() or '(no output)'}"


# ------------------------------------------------------------------ approvals

class Approvals:
    """Pending approval requests, answered from the UI via /api/agent/approve."""

    def __init__(self):
        self._pending: dict[str, dict] = {}

    def request(self, call_id: str) -> dict:
        ev = {"event": threading.Event(), "answer": None}
        self._pending[call_id] = ev
        return ev

    def answer(self, call_id: str, approve: bool, always: bool = False) -> bool:
        ev = self._pending.get(call_id)
        if not ev:
            return False
        ev["answer"] = {"approve": approve, "always": always}
        ev["event"].set()
        return True

    def wait(self, call_id: str, stop: threading.Event, timeout: float = 600) -> dict:
        ev = self._pending[call_id]
        t0 = time.time()
        try:
            while not ev["event"].wait(0.25):
                if stop.is_set() or time.time() - t0 > timeout:
                    return {"approve": False, "always": False, "timeout": True}
            return ev["answer"]
        finally:
            self._pending.pop(call_id, None)

    def cancel_all(self):
        for ev in list(self._pending.values()):
            ev["answer"] = {"approve": False, "always": False}
            ev["event"].set()


approvals = Approvals()


def allow_always(tool: str):
    """'Always allow' for a tool. Protected actions still need review afterwards (see decide())."""
    s = load_agent_settings()
    tools = dict(s["tools"])
    tools[tool] = "allow"
    save_agent_settings({"tools": tools})


def result_tag(status: str, text: str) -> str:
    return f'<tool_result status="{status}">{html.escape(text, quote=False)}</tool_result>'
