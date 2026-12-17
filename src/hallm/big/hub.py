"""Off-cluster copies of the 124M run on the Hugging Face Hub (UHeM disks are not backed up).

Layout in the repo, per run (`<run>` = the out_dir's name, e.g. 124M-A0-s1337):
    <run>/final_tpp<T>.pt, <run>/result_tpp<T>.json   finished points: ADD-ONLY, never overwritten
    <run>/latest/main.pt, <run>/latest/branch.pt       rolling copy of the newest training state
    <run>/latest/state.json, <run>/metrics.jsonl, <run>/config.json, <run>/plan.json

Uploads run on a background thread so training never waits; a failed upload is logged and retried
at the next call, never raised into the training loop. Rolling files are snapshotted by hard link
first, so the trainer can replace its checkpoint while the old one is still uploading.
"""

from __future__ import annotations

import os
import queue
import threading
import traceback
from pathlib import Path


class HubSync:
    def __init__(self, repo_id: str, run_dir: Path, api=None, log=print) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.api, self.repo_id, self.run_dir, self.log = api, repo_id, Path(run_dir), log
        self.prefix = self.run_dir.name
        self.staging = self.run_dir / "_upload"
        self.staging.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue = queue.Queue()
        self.failed: list[str] = []
        self.t = threading.Thread(target=self._worker, daemon=True)
        self.t.start()

    # -- public ---------------------------------------------------------------------------------
    def final(self, local: Path, name: str | None = None, snapshot: bool = False,
              delete_after: bool = False) -> None:
        """A file that must never change on the Hub (a finished point, a branch base): uploaded once,
        skipped if already there. `snapshot` hard-links it first (the trainer may replace the original);
        `delete_after` removes the local file once the Hub has it (saves the 25 GB project disk)."""
        local = Path(local)
        if snapshot:
            local = self._snap(local, name or local.name)
        kind = "final-del" if (delete_after or snapshot) else "final"
        self.q.put((kind, local, f"{self.prefix}/{name or local.name}"))

    def _snap(self, local: Path, name: str) -> Path:
        snap = self.staging / name.replace("/", "__")
        if snap.exists():
            snap.unlink()
        try:
            os.link(local, snap)
        except OSError:
            import shutil

            shutil.copy2(local, snap)
        return snap

    def rolling(self, local: Path, name: str | None = None) -> None:
        """Newest copy of a file that keeps changing (checkpoint, metrics, state)."""
        local = Path(local)
        if not local.exists():
            return
        snap = self._snap(local, "rolling__" + (name or local.name))
        self.q.put(("rolling", snap, f"{self.prefix}/{name or local.name}"))

    def flush(self, timeout: float | None = None) -> None:
        """Wait until every queued upload has been tried (end of a job)."""
        self.q.join()

    def fetch_latest(self, dest: Path) -> list[str]:
        """Restore the rolling training state from the Hub into `dest` (a lost or fresh disk).
        Returns the files restored."""
        from huggingface_hub import hf_hub_download

        got = []
        for name in ("latest/state.json", "latest/main.pt", "latest/branch.pt"):
            path = f"{self.prefix}/{name}"
            if self.api.file_exists(self.repo_id, path):
                p = hf_hub_download(self.repo_id, path, local_dir=self.staging / "_fetch")
                target = Path(dest) / Path(name).name
                os.replace(p, target)
                got.append(target.name)
        return got

    # -- worker ---------------------------------------------------------------------------------
    def _worker(self) -> None:
        while True:
            kind, local, path = self.q.get()
            try:
                if kind.startswith("final") and self.api.file_exists(self.repo_id, path):
                    self.log(f"[hub] skip {path}: already on the Hub")
                else:
                    self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path,
                                         repo_id=self.repo_id, commit_message=f"{kind}: {path}")
                    self.log(f"[hub] uploaded {path}")
                if kind in ("rolling", "final-del") and self.api.file_exists(self.repo_id, path):
                    local.unlink(missing_ok=True)
            except Exception:
                self.failed.append(path)
                self.log(f"[hub] FAILED {path} (training continues)\n{traceback.format_exc(limit=2)}")
            finally:
                self.q.task_done()
