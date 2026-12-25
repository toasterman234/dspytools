"""Executor MCP authentication - OAuth device flow + token storage.

Executor's MCP endpoint uses OAuth bearer tokens (RFC 9728 protected-resource
metadata -> RFC 8414 authorization-server metadata). Agents run headless, so
the device-code flow is used: no browser and no localhost redirect on the
agent machine. Tokens are stored at ``config_dir()/executor_token.json`` with
mode 0600.

Network access is injected (``get`` / ``post`` / ``sleep``) so the flow is
fully testable without the network; ``urllib_json`` is the default.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dspytools.config.settings import config_dir
from dspytools.core._io import read_json, write_json
from dspytools.core.logging_config import get_logger

_log = get_logger(__name__)

DEFAULT_MCP_URL = "https://mcp.executor.sh/mcp"
DEFAULT_SCOPE = "mcp offline_access"
_POLL_SAFETY_SECONDS = 900.0

JsonGet = Callable[[str], dict[str, Any]]
JsonPost = Callable[[str, dict[str, Any]], dict[str, Any]]
Sleep = Callable[[float], None]


class OAuthError(RuntimeError):
    """An OAuth error response (RFC 6749 §5.2) or a missing capability."""

    def __init__(self, error: str, description: str = ""):
        self.error = error
        self.description = description
        super().__init__(f"{error}: {description}" if description else error)


@dataclass
class ExecutorToken:
    """One authorized Executor MCP connection."""

    access_token: str
    refresh_token: str | None = None
    expires_at: float = 0.0
    client_id: str | None = None
    token_endpoint: str | None = None
    scope: str = DEFAULT_SCOPE

    def expired(self, skew: float = 60.0) -> bool:
        return bool(self.expires_at) and time.time() > (self.expires_at - skew)


# ── storage ─────────────────────────────────────────────────────────────


def token_path() -> Path:
    return config_dir() / "executor_token.json"


#: Ready-to-use MCP config written after a successful login.
GATEWAY_CONFIG_NAME = "gateway-mcp.json"


def gateway_config_path() -> Path:
    return config_dir() / GATEWAY_CONFIG_NAME


def write_gateway_config(url: str = DEFAULT_MCP_URL, path: Path | None = None) -> Path:
    """Write an MCP config whose Executor entry reads the stored bearer token."""
    p = path or gateway_config_path()
    write_json(
        p,
        {
            "mcpServers": {
                "executor": {
                    "url": url,
                    "headers": {"Authorization": "Bearer ${EXECUTOR_TOKEN}"},
                }
            }
        },
    )
    return p


def load_token(path: Path | None = None) -> ExecutorToken | None:
    p = path or token_path()
    if not p.exists():
        return None
    data = read_json(p)
    known = set(ExecutorToken.__dataclass_fields__)
    return ExecutorToken(**{k: v for k, v in data.items() if k in known})


def save_token(token: ExecutorToken, path: Path | None = None) -> Path:
    p = path or token_path()
    write_json(p, asdict(token))
    p.chmod(0o600)
    return p


# ── HTTP (injectable) ────────────────────────────────────────────────────


def urllib_json(method: str, url: str, payload: dict | None = None) -> dict[str, Any]:
    """Minimal JSON HTTP helper; OAuth error bodies become OAuthError."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "dspytools-mcp-client/0.1")
    return _open_json(req)


def urllib_form(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Form-encoded POST for OAuth endpoints (RFC 6749/8628 use forms)."""
    data = urllib.parse.urlencode(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "dspytools-mcp-client/0.1")
    return _open_json(req)


def _open_json(req: urllib.request.Request) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as err:
        body = err.read() or b"{}"
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {}
        if "error" in parsed:
            raise OAuthError(parsed["error"], parsed.get("error_description", "")) from err
        raise


def get_json(url: str) -> dict[str, Any]:
    return urllib_json("GET", url)


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    return urllib_json("POST", url, payload)


def post_form(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    return urllib_form(url, payload)


# ── discovery + device flow ─────────────────────────────────────────────


def discover(mcp_url: str = DEFAULT_MCP_URL, get: JsonGet = get_json) -> dict[str, Any]:
    """Discover authorization-server metadata for an MCP endpoint URL."""
    base = mcp_url.split("?")[0].rstrip("/")
    root = base.removesuffix("/mcp")
    resource = get(f"{root}/.well-known/oauth-protected-resource/mcp")
    servers = resource.get("authorization_servers") or []
    if not servers:
        raise OAuthError("invalid_metadata", "no authorization server advertised")
    issuer = servers[0].rstrip("/")
    # RFC 8414 puts the metadata on the issuer, but Executor serves it on the
    # MCP host - try the resource origin first, then the issuer.
    errors: list[str] = []
    for candidate in (
        f"{root}/.well-known/oauth-authorization-server",
        f"{issuer}/.well-known/oauth-authorization-server",
    ):
        try:
            meta = get(candidate)
        except Exception as err:  # noqa: BLE001 - try the next candidate
            errors.append(f"{candidate}: {err}")
            continue
        meta["_resource"] = resource
        return meta
    raise OAuthError("discovery_failed", "; ".join(errors))


def register_client(
    meta: dict[str, Any], post: JsonPost = post_json, client_name: str = "dspytools"
) -> str:
    """Register a public client for the device flow; returns the client_id."""
    endpoint = meta.get("registration_endpoint")
    if not endpoint:
        raise OAuthError("registration_not_supported", "no registration_endpoint")
    resp = post(
        endpoint,
        {
            "client_name": client_name,
            "grant_types": [
                "urn:ietf:params:oauth:grant-type:device_code",
                "refresh_token",
            ],
            "token_endpoint_auth_method": "none",
            "scope": DEFAULT_SCOPE,
        },
    )
    return str(resp["client_id"])


def start_device_flow(
    meta: dict[str, Any],
    client_id: str,
    post: JsonPost = post_form,
    resource: str | None = None,
) -> dict[str, Any]:
    endpoint = meta.get("device_authorization_endpoint")
    if not endpoint:
        raise OAuthError("device_flow_not_supported", "no device_authorization_endpoint")
    payload: dict[str, Any] = {"client_id": client_id, "scope": DEFAULT_SCOPE}
    target = resource or (meta.get("_resource") or {}).get("resource")
    if target:
        payload["resource"] = target  # RFC 8707: name the target resource
    return post(endpoint, payload)


def poll_for_token(
    meta: dict[str, Any],
    client_id: str,
    device: dict[str, Any],
    post: JsonPost = post_form,
    sleep: Sleep = time.sleep,
    clock: Callable[[], float] = time.time,
) -> ExecutorToken:
    """Poll the token endpoint until the owner approves (device flow)."""
    token_endpoint = meta["token_endpoint"]
    interval = float(device.get("interval") or 5)
    deadline = clock() + float(device.get("expires_in") or 600) + _POLL_SAFETY_SECONDS
    resource = (meta.get("_resource") or {}).get("resource")
    while clock() < deadline:
        sleep(interval)
        payload: dict[str, Any] = {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": device["device_code"],
            "client_id": client_id,
        }
        if resource:
            payload["resource"] = resource
        try:
            resp = post(token_endpoint, payload)
        except OAuthError as err:
            if err.error == "authorization_pending":
                continue
            if err.error == "slow_down":
                interval += 5
                continue
            raise
        return ExecutorToken(
            access_token=str(resp["access_token"]),
            refresh_token=resp.get("refresh_token"),
            expires_at=clock() + float(resp.get("expires_in") or 0),
            client_id=client_id,
            token_endpoint=token_endpoint,
        )
    raise TimeoutError("device authorization timed out")


def refresh(
    token: ExecutorToken, post: JsonPost = post_form, clock: Callable[[], float] = time.time
) -> ExecutorToken:
    """Exchange a refresh token for a new access token."""
    if not (token.refresh_token and token.token_endpoint and token.client_id):
        raise OAuthError("no_refresh_token", "run `dspytools agent login executor` again")
    resp = post(
        token.token_endpoint,
        {
            "grant_type": "refresh_token",
            "refresh_token": token.refresh_token,
            "client_id": token.client_id,
        },
    )
    return ExecutorToken(
        access_token=str(resp["access_token"]),
        refresh_token=resp.get("refresh_token", token.refresh_token),
        expires_at=clock() + float(resp.get("expires_in") or 0),
        client_id=token.client_id,
        token_endpoint=token.token_endpoint,
        scope=token.scope,
    )


def login(
    mcp_url: str = DEFAULT_MCP_URL,
    get: JsonGet = get_json,
    post: JsonPost = post_json,
    post_form_fn: JsonPost = post_form,
    sleep: Sleep = time.sleep,
    echo: Callable[[str], None] = print,
    store: Path | None = None,
    gateway_path: Path | None = None,
) -> ExecutorToken:
    """Run the device flow end to end, store the token, return it.

    ``post`` is the JSON transport (client registration); ``post_form_fn`` is
    the form-encoded transport (device authorization, token polling).
    """
    meta = discover(mcp_url, get=get)
    client_id = register_client(meta, post=post)
    device = start_device_flow(meta, client_id, post=post_form_fn)
    url = device.get("verification_uri_complete") or device.get("verification_uri")
    echo(f"Open {url} and approve code {device.get('user_code', '')}")
    token = poll_for_token(meta, client_id, device, post=post_form_fn, sleep=sleep)
    save_token(token, path=store)
    default_gateway = (store.parent / GATEWAY_CONFIG_NAME) if store else None
    write_gateway_config(mcp_url, path=gateway_path or default_gateway)
    return token


# ── header resolution for MCP server configs ───────────────────────────


_UNSET: Any = object()


def resolve_headers(
    headers: dict[str, str] | None,
    token: ExecutorToken | None = _UNSET,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Expand ``${VAR}`` in header values; EXECUTOR_TOKEN uses the stored token.

    ``token`` defaults to the stored token; pass ``None`` explicitly to skip
    token substitution (env-only expansion).
    """
    environment = {**os.environ, **(env or {})}
    stored = load_token() if token is _UNSET else token
    out: dict[str, str] = {}
    for key, value in (headers or {}).items():
        missing: list[str] = []

        def _sub(match: re.Match[str], missing: list[str] = missing) -> str:
            name = match.group(1)
            if name == "EXECUTOR_TOKEN" and stored is not None:
                return stored.access_token
            resolved = environment.get(name, "")
            if not resolved:
                missing.append(name)
            return resolved

        expanded = re.sub(r"\$\{([A-Z0-9_]+)\}", _sub, str(value))
        if expanded and not missing:
            out[key] = expanded
        elif missing:
            _log.debug("header_skipped_unresolved", header=key, variables=missing)
    return out
