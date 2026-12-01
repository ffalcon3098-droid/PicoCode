#!/usr/bin/env python3
"""
Zero-dependency Windows Named Pipe bridge to VELIQ Dock Agent Center.
Speaks VELIQ's exact newline-delimited PipeRequest JSON protocol on:
    \\\\.\\pipe\\veliq-agent-events

Completely fail-silent when VELIQ is not running (adds ~0ms overhead).
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any

PIPE_PATH = r"\\.\pipe\veliq-agent-events"


def _pipe_exchange(payload: dict[str, Any], *, timeout_s: float = 2.0, pipe_path: str = PIPE_PATH) -> dict[str, Any] | None:
    """Send a single newline-delimited JSON request to VELIQ's Named Pipe and parse response."""
    if os.name != "nt":
        return None
    result_box: list[dict[str, Any] | None] = [None]

    def _worker() -> None:
        try:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            with open(pipe_path, "r+b", buffering=0) as pipe:
                pipe.write(raw)
                pipe.flush()
                chunks: list[bytes] = []
                while True:
                    b = pipe.read(4096)
                    if not b:
                        break
                    chunks.append(b)
                    if b"\n" in b or sum(len(c) for c in chunks) > 65536:
                        break
                line = b"".join(chunks).decode("utf-8", errors="replace").strip()
                if line:
                    result_box[0] = json.loads(line)
        except Exception:
            result_box[0] = None

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    return result_box[0]


class VeliqBridge:
    """Lightweight session-scoped client for VELIQ Dock Agent Center."""

    def __init__(
        self,
        provider: str = "picocode",
        workspace_path: str = "",
        session_id: str | None = None,
        *,
        pipe_path: str = PIPE_PATH,
    ) -> None:
        self.provider = provider
        self.workspace_path = str(workspace_path or "")
        self.session_id = session_id or f"{provider}-{uuid.uuid4().hex[:10]}"
        self.pipe_path = pipe_path
        self._lock = threading.Lock()
        self._enabled = (os.name == "nt") and (os.environ.get("VELIQ_BRIDGE", "1").strip() != "0")

    def set_workspace(self, workspace_path: str) -> None:
        with self._lock:
            self.workspace_path = str(workspace_path or "")

    def ping(self) -> bool:
        if not self._enabled:
            return False
        resp = _pipe_exchange({"op": "ping"}, timeout_s=0.35, pipe_path=self.pipe_path)
        return bool(resp and resp.get("ok"))

    def is_available(self) -> bool:
        return self.ping()

    def set_status(self, state: str, label: str = "", *, blocking: bool = False) -> bool:
        """
        Emit live status to VELIQ Dock (`working`, `needs_approval`, `done`, `error`, `idle`).
        Runs asynchronously by default so agent latency is 0ms.
        """
        if not self._enabled:
            return False
        with self._lock:
            ws = self.workspace_path
            sid = self.session_id
            prov = self.provider
            pp = self.pipe_path
        req = {
            "op": "set_status",
            "state": state,
            "workspace_path": ws or None,
            "session_id": sid,
            "label": (label or "").strip()[:140] or None,
            "provider": prov,
        }
        if blocking:
            resp = _pipe_exchange(req, timeout_s=0.6, pipe_path=pp)
            return bool(resp and resp.get("ok"))
        threading.Thread(target=_pipe_exchange, args=(req,), kwargs={"timeout_s": 0.6, "pipe_path": pp}, daemon=True).start()
        return True

    def request_approval(
        self,
        title: str,
        command: str = "",
        *,
        tool_name: str = "run_command",
        timeout_secs: int = 90,
        approval_id: str | None = None,
    ) -> bool | None:
        """
        Surface an inline [Allow / Deny] ribbon directly on VELIQ Dock & LAN Companion.
        Returns True (approved), False (denied), or None (VELIQ unavailable / timeout).
        """
        if not self._enabled:
            return None
        with self._lock:
            ws = self.workspace_path
            sid = self.session_id
            prov = self.provider
            pp = self.pipe_path
        req = {
            "op": "request_approval",
            "title": (title or "Approve action")[:120],
            "command": (command or "")[:240] or None,
            "workspace_path": ws or None,
            "tool_name": tool_name,
            "timeout_secs": max(5, min(300, int(timeout_secs))),
            "provider": prov,
            "session_id": sid,
            "approval_id": approval_id,
        }
        resp = _pipe_exchange(req, timeout_s=float(timeout_secs) + 2.0, pipe_path=pp)
        if not resp or not isinstance(resp, dict):
            return None
        data = resp.get("data") if isinstance(resp.get("data"), dict) else {}
        behavior = str(data.get("behavior") or resp.get("message") or "").lower()
        if behavior == "allow" or data.get("approved") is True:
            return True
        if behavior == "deny":
            return False
        return None

    def cancel_approval(self, approval_id: str | None = None, *, reason: str = "resolved_locally") -> None:
        """Immediately dismiss a pending approval ribbon on VELIQ Dock."""
        if not self._enabled:
            return
        with self._lock:
            sid = self.session_id
            pp = self.pipe_path
        req = {
            "op": "cancel_approval",
            "approval_id": approval_id,
            "session_id": None if approval_id else sid,
            "reason": reason,
        }
        threading.Thread(target=_pipe_exchange, args=(req,), kwargs={"timeout_s": 0.6, "pipe_path": pp}, daemon=True).start()

    def list_tasks(self) -> list[dict[str, Any]]:
        if not self._enabled:
            return []
        with self._lock:
            ws = self.workspace_path
            pp = self.pipe_path
        resp = _pipe_exchange({"op": "task_list", "workspace_path": ws or None}, timeout_s=0.8, pipe_path=pp)
        if resp and resp.get("ok") and isinstance(resp.get("data"), list):
            return resp["data"]
        return []
