#!/usr/bin/env python3
"""Shared utilities for AI Infra Daily Radar & On-Demand Paper/Repo Fetcher.

Zero third-party dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import json
import os
import re
import ssl
import tempfile
import unicodedata
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import urlsplit

try:
    from zoneinfo import ZoneInfo

    TZ = ZoneInfo("Asia/Shanghai")
except Exception:  # Windows Python without tzdata package installed
    TZ = timezone(timedelta(hours=8))

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt
else:
    msvcrt = None


USER_AGENT = "ai-infra-radar/1.0 (+https://github.com/Fizzmy/ai-infra-radar)"
WECOM_TEXT_MAX_BYTES = 1950
WECOM_MD_MAX_BYTES = 3900
FEISHU_TEXT_MAX_BYTES = 18000


class RadarError(Exception):
    """Domain error raised for configuration, network, or parsing failures."""


def clean(value: Any) -> str:
    """Normalize Unicode compatibility forms and trim surrounding whitespace."""
    return "" if value is None else unicodedata.normalize("NFKC", str(value)).strip()


def now_bj() -> datetime:
    """Return current Beijing time (Asia/Shanghai, UTC+8)."""
    return datetime.now(TZ)


def canonical_arxiv_id(raw_id: str) -> str:
    """Normalize an arXiv URL or versioned ID to its canonical unversioned form."""
    text = clean(raw_id)
    text = re.sub(r"^https?://arxiv\.org/(?:abs|pdf|html)/", "", text)
    text = re.sub(r"\.pdf$", "", text)
    text = re.sub(r"v\d+$", "", text)
    return text.strip("/")


def apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of config with optional environment-variable overrides.

    Environment variables (when set and non-empty) override config.json values:
      - WECOM_WEBHOOK_URL
      - FEISHU_WEBHOOK_URL
      - LLM_API_BASE, LLM_API_KEY, LLM_MODEL
      - GITHUB_TOKEN
    """
    merged: dict[str, Any] = {
        **config,
        "wecom": dict(config.get("wecom") or {}),
        "feishu": dict(config.get("feishu") or {}),
        "llm": dict(config.get("llm") or {}),
        "github": dict(config.get("github") or {}),
    }
    env_map = (
        ("WECOM_WEBHOOK_URL", "wecom", "webhook_url"),
        ("FEISHU_WEBHOOK_URL", "feishu", "webhook_url"),
        ("LLM_API_BASE", "llm", "api_base"),
        ("LLM_API_KEY", "llm", "api_key"),
        ("LLM_MODEL", "llm", "model"),
        ("GITHUB_TOKEN", "github", "token"),
    )
    for env_key, section, field in env_map:
        val = clean(os.environ.get(env_key))
        if val:
            merged[section][field] = val
    return merged


def write_private(path: Path, content: str) -> None:
    """Atomically write a UTF-8 file with owner-only permissions on Unix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            if os.name != "nt":
                os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    """Atomically serialize JSON data with UTF-8 encoding."""
    write_private(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


@contextmanager
def exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Acquire a non-blocking cross-platform file lock (fcntl on Unix, msvcrt on Windows)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        if fcntl is not None:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RadarError("另一个雷达任务正在运行。") from exc
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
        else:
            lock_file.seek(0)
            if lock_path.stat().st_size == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RadarError("另一个雷达任务正在运行。") from exc
            try:
                yield
            finally:
                lock_file.seek(0)
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass


def build_ssl_context() -> ssl.SSLContext:
    """Create a strict TLS context using system roots plus optional SSL_CERT_FILE / certifi."""
    ctx = ssl.create_default_context()
    ca_file = clean(os.environ.get("SSL_CERT_FILE") or "")
    if ca_file and Path(ca_file).is_file():
        try:
            ctx.load_verify_locations(cafile=ca_file)
        except OSError:
            pass
    try:
        import certifi  # type: ignore

        ctx.load_verify_locations(cafile=certifi.where())
    except (ImportError, OSError):
        pass
    return ctx


def http_request(
    url: str,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    json_body: Optional[dict[str, Any]] = None,
    timeout: int = 30,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTPS/HTTP request using stdlib urllib with safe error handling."""
    req_headers: dict[str, str] = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
    }
    if headers:
        req_headers.update(headers)
    data = None
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    ctx = build_ssl_context()
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ctx) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", str(exc))
        raise RadarError(f"网络请求失败（{urlsplit(url).netloc}）：{reason}") from exc


def extract_llm_text(payload: dict[str, Any]) -> str:
    """Extract assistant text from OpenAI Chat Completions or Responses API payloads."""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return clean(content)
        if isinstance(content, list):
            parts = [clean(p.get("text")) for p in content if isinstance(p, dict) and p.get("text")]
            if parts:
                return "\n".join(parts)
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return clean(payload["output_text"])
    output = payload.get("output")
    if isinstance(output, list):
        parts = []
        for item in output:
            if not isinstance(item, dict):
                continue
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(clean(block["text"]))
        if parts:
            return "\n".join(parts)
    return ""


def call_llm(
    llm_config: dict[str, Any],
    system_prompt: str,
    user_content: str,
    timeout: int = 60,
) -> str:
    """Invoke an OpenAI-compatible LLM endpoint (/chat/completions and/or /responses)."""
    if not llm_config.get("enabled"):
        return ""
    api_base = clean(llm_config.get("api_base"))
    api_key = clean(llm_config.get("api_key"))
    model = clean(llm_config.get("model"))
    if not (api_base and api_key and model):
        raise RadarError("llm.enabled 为 true，但 api_base / api_key / model 未配置完整。")

    api_style = clean(llm_config.get("api_style") or "auto").lower()
    temperature = llm_config.get("temperature", 0.2)
    base = api_base.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}

    attempts: list[tuple[str, dict[str, Any]]] = []
    if api_style in {"auto", "chat_completions", "chat"}:
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if temperature is not None:
            body["temperature"] = temperature
        attempts.append((f"{base}/chat/completions", body))
    if api_style in {"auto", "responses"}:
        attempts.append((
            f"{base}/responses",
            {
                "model": model,
                "instructions": system_prompt,
                "input": user_content,
            },
        ))

    last_err = ""
    for url, req_body in attempts:
        try:
            status, _, raw = http_request(url, method="POST", headers=headers, json_body=req_body, timeout=timeout)
            text = raw.decode("utf-8", errors="replace")
            if status != 200:
                last_err = f"HTTP {status} ({urlsplit(url).path}): {text[:220]}"
                continue
            payload = json.loads(text)
            content = extract_llm_text(payload)
            if content:
                return content
            last_err = f"返回中未找到文本 ({urlsplit(url).path})"
        except Exception as exc:
            last_err = f"{urlsplit(url).path}: {exc}"
    raise RadarError(f"LLM 调用失败：{last_err}")


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from LLM text (handles ```json fences)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from LLM output.")
    return parsed


def chunk_blocks(title: str, blocks: list[str], max_bytes: int = WECOM_TEXT_MAX_BYTES) -> list[str]:
    """Split text blocks into UTF-8 byte-bounded messages with automatic (i/N) pagination."""
    title_reserve = len((title + " (99/99)\n").encode("utf-8"))
    body_budget = max(512, max_bytes - title_reserve)

    safe_blocks: list[str] = []
    for block in blocks:
        if len(block.encode("utf-8")) <= body_budget:
            safe_blocks.append(block)
        else:
            cur = ""
            for line in block.splitlines():
                candidate = f"{cur}\n{line}" if cur else line
                if len(candidate.encode("utf-8")) > body_budget and cur:
                    safe_blocks.append(cur)
                    cur = line
                else:
                    cur = candidate
            if cur:
                safe_blocks.append(cur)

    pages: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for block in safe_blocks:
        sep = 1 if current else 0
        b_len = len(block.encode("utf-8"))
        if current and current_bytes + sep + b_len > body_budget:
            pages.append(current)
            current = [block]
            current_bytes = b_len
        else:
            current.append(block)
            current_bytes += sep + b_len
    if current:
        pages.append(current)

    total = len(pages)
    out = []
    for idx, page_blocks in enumerate(pages, start=1):
        heading = f"{title} ({idx}/{total})" if total > 1 else title
        out.append(heading + "\n" + "\n".join(page_blocks))
    return out


def send_wecom(webhook_url: str, content: str, fmt: str = "wechat") -> None:
    """Push a text or markdown message to an Enterprise WeChat (WeCom) group webhook."""
    if not webhook_url:
        raise RadarError("未配置 wecom.webhook_url，请在 config.json 或 WECOM_WEBHOOK_URL 中填写企业微信群机器人地址。")
    if fmt == "markdown":
        body: dict[str, Any] = {"msgtype": "markdown", "markdown": {"content": content}}
    else:
        body = {"msgtype": "text", "text": {"content": content}}
    status, _, raw = http_request(webhook_url, method="POST", json_body=body, timeout=20)
    try:
        resp = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RadarError(f"企微 Webhook 返回异常（HTTP {status}）。") from exc
    if status != 200 or resp.get("errcode") != 0:
        raise RadarError(f"企微推送失败（errcode={resp.get('errcode')}）：{resp.get('errmsg')}")


def send_feishu(webhook_url: str, content: str) -> None:
    """Push a plain-text message to a Feishu / Lark custom bot webhook."""
    if not webhook_url:
        raise RadarError("未配置 feishu.webhook_url，请在 config.json 或 FEISHU_WEBHOOK_URL 中填写飞书自定义机器人地址。")
    body = {"msg_type": "text", "content": {"text": content}}
    status, _, raw = http_request(webhook_url, method="POST", json_body=body, timeout=20)
    try:
        resp = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RadarError(f"飞书 Webhook 返回异常（HTTP {status}）。") from exc
    code = resp.get("code", resp.get("StatusCode"))
    if status != 200 or code not in (0, None):
        raise RadarError(f"飞书推送失败（code={code}）：{resp.get('msg') or resp.get('StatusMessage')}")
