"""Background jobs (downloads, shrinking, installs) with progress + cancel.

Downloads stream into "<file>.part" and support HTTP range resume: if the app
is closed mid-download, the next attempt continues where it stopped. Pressing
Cancel deletes the partial file so it doesn't waste disk space.
"""
from __future__ import annotations

import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from .config import MB, MODELS_DIR
from .net import HttpError, open_url


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, kind: str, title: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.title = title
        self.status = "running"  # running | done | error | cancelled
        self.stage = "starting"
        self.stages: list[str] = []
        self.progress = 0.0
        self.bytes_done = 0
        self.bytes_total = 0
        self.speed = 0.0
        self.message = ""
        self.result: dict = {}
        self.created = time.time()
        self.finished: float | None = None
        self._cancel = threading.Event()
        self._cleanup: list[Callable[[], None]] = []         # run on error or cancel
        self._cancel_cleanup: list[Callable[[], None]] = []  # run on cancel only (e.g. .part files)

    def check_cancel(self):
        if self._cancel.is_set():
            raise Cancelled()

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
            "stage": self.stage, "stages": self.stages, "progress": round(self.progress, 4),
            "bytes_done": self.bytes_done, "bytes_total": self.bytes_total, "speed": self.speed,
            "message": self.message, "result": self.result, "created": self.created,
        }


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def start_job(kind: str, title: str, fn: Callable[[Job], dict | None], stages: list[str] | None = None) -> Job:
    job = Job(kind, title)
    job.stages = stages or []
    with _lock:
        _jobs[job.id] = job

    def runner():
        try:
            res = fn(job)
            job.result = res or {}
            job.status = "done"
            job.stage = "ready"
            job.progress = 1.0
        except Cancelled:
            job.status = "cancelled"
            job.message = "Cancelled. Partial files were removed."
            _run_cleanup(job, cancelled=True)
        except Exception as e:  # report every failure to the UI
            job.status = "error"
            job.message = str(e) or e.__class__.__name__
            _run_cleanup(job)
        finally:
            job.finished = time.time()

    threading.Thread(target=runner, daemon=True, name=f"job-{job.id}").start()
    return job


def _run_cleanup(job: Job, cancelled: bool = False):
    for fn in job._cleanup + (job._cancel_cleanup if cancelled else []):
        try:
            fn()
        except Exception:
            pass


def list_jobs() -> list[dict]:
    now = time.time()
    with _lock:
        # forget finished jobs after 30 minutes
        for jid in [j.id for j in _jobs.values() if j.finished and now - j.finished > 1800]:
            del _jobs[jid]
        return [j.to_dict() for j in sorted(_jobs.values(), key=lambda j: j.created, reverse=True)]


def get_job(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def cancel_job(job_id: str) -> bool:
    job = _jobs.get(job_id)
    if not job or job.status != "running":
        return False
    job._cancel.set()
    return True


def dismiss_job(job_id: str) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job and job.status != "running":
            del _jobs[job_id]


# ------------------------------------------------------------------ downloads

def ensure_disk_space(target_dir: Path, needed: int):
    free = shutil.disk_usage(target_dir).free
    if needed and free < needed + 500 * MB:
        raise RuntimeError(
            f"Not enough disk space: need {needed / 1024**3:.1f} GB, only {free / 1024**3:.1f} GB free "
            f"in {target_dir}.")


def download_file(job: Job, url: str, dest: Path, expected_size: int | None,
                  done_before: int = 0, grand_total: int | None = None) -> Path:
    """Stream url -> dest with resume support. Updates job progress.

    done_before/grand_total let several files share one progress bar.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        return dest  # already downloaded
    part = dest.with_name(dest.name + ".part")
    job._cancel_cleanup.append(lambda p=part: p.unlink(missing_ok=True))

    attempts = 0
    while True:
        attempts += 1
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            resp = open_url(url, headers=headers, timeout=60)
        except HttpError as e:
            if e.status == 416 and have:  # already complete
                break
            if e.status in (401, 403):
                raise RuntimeError(
                    "Access denied by the server. This model may be gated: accept its license on "
                    "huggingface.co and add your Hugging Face token in Settings.") from None
            if e.status == 404:
                raise RuntimeError(f"File not found: {url}") from None
            if attempts < 4 and e.status in (0, 429, 500, 502, 503, 504):
                time.sleep(2 * attempts)
                continue
            raise RuntimeError(f"Download failed ({e.status}): {str(e)[:200]}") from None

        with resp:
            status = getattr(resp, "status", 200)
            if have and status != 206:  # server ignored Range -> start over
                have = 0
                mode = "wb"
            else:
                mode = "ab" if have else "wb"
            length = resp.headers.get("Content-Length")
            total = expected_size or ((int(length) + have) if length else 0)
            job.bytes_total = grand_total or total
            last_t, last_b = time.time(), have
            try:
                with open(part, mode) as f:
                    got = have
                    while True:
                        job.check_cancel()
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        job.bytes_done = done_before + got
                        if job.bytes_total:
                            job.progress = min(job.bytes_done / job.bytes_total, 0.999)
                        now = time.time()
                        if now - last_t >= 1:
                            job.speed = (got - last_b) / (now - last_t)
                            last_t, last_b = now, got
            except Cancelled:
                raise
            except (OSError, TimeoutError) as e:
                if isinstance(e, OSError) and e.errno == 28:
                    raise RuntimeError("Disk is full.") from None
                if attempts < 6:  # connection dropped: resume
                    time.sleep(2)
                    continue
                raise RuntimeError(f"Download interrupted: {e}. Press install again to resume.") from None
        break

    size = part.stat().st_size
    if expected_size and size != expected_size:
        if size > expected_size:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file is larger than expected ({size} vs {expected_size}); removed it.")
        raise RuntimeError("Download stopped early. Press install again to resume where it left off.")
    part.replace(dest)
    return dest


def partial_downloads() -> list[dict]:
    out = []
    for p in MODELS_DIR.rglob("*.part"):
        try:
            out.append({"path": str(p), "size": p.stat().st_size})
        except OSError:
            pass
    return out


def clean_partials() -> int:
    freed = 0
    active = {j.id for j in _jobs.values() if j.status == "running"}
    if active:
        raise RuntimeError("Wait for running downloads to finish (or cancel them) before cleaning up.")
    for item in partial_downloads():
        try:
            Path(item["path"]).unlink()
            freed += item["size"]
        except OSError:
            pass
    return freed
