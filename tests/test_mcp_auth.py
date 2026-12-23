"""Executor MCP auth contracts: token storage, header resolution, device flow."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dspytools.mcp.auth import (
    ExecutorToken,
    OAuthError,
    discover,
    load_token,
    login,
    poll_for_token,
    refresh,
    register_client,
    resolve_headers,
    save_token,
    start_device_flow,
    write_gateway_config,
)


class TestTokenStorage(unittest.TestCase):
    def test_roundtrip_and_mode(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "tok.json"
            token = ExecutorToken(
                access_token="a",
                refresh_token="r",
                expires_at=123.0,
                client_id="c",
                token_endpoint="https://auth/token",
            )
            save_token(token, path=path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(load_token(path), token)

    def test_missing(self):
        with TemporaryDirectory() as td:
            self.assertIsNone(load_token(Path(td) / "nope.json"))

    def test_write_gateway_config(self):
        with TemporaryDirectory() as td:
            path = write_gateway_config(
                "https://mcp.example/mcp", path=Path(td) / "gw.json"
            )
            cfg = json.loads(path.read_text())
            entry = cfg["mcpServers"]["executor"]
            self.assertEqual(entry["url"], "https://mcp.example/mcp")
            self.assertEqual(
                entry["headers"]["Authorization"], "Bearer ${EXECUTOR_TOKEN}"
            )


class TestHeaderResolution(unittest.TestCase):
    def test_expands_env_and_token(self):
        token = ExecutorToken(access_token="tok-123")
        headers = resolve_headers(
            {
                "Authorization": "Bearer ${EXECUTOR_TOKEN}",
                "X-Other": "${OTHER_VAR}",
                "X-Missing": "${NOPE}",
            },
            token=token,
            env={"OTHER_VAR": "v"},
        )
        self.assertEqual(headers, {"Authorization": "Bearer tok-123", "X-Other": "v"})

    def test_empty_without_sources(self):
        self.assertEqual(
            resolve_headers({"Authorization": "Bearer ${EXECUTOR_TOKEN}"}, token=None, env={}),
            {},
        )


class TestDeviceFlow(unittest.TestCase):
    def _meta(self):
        return {
            "authorization_servers": ["https://auth"],
            "registration_endpoint": "https://auth/register",
            "device_authorization_endpoint": "https://auth/device",
            "token_endpoint": "https://auth/token",
        }

    def test_discover(self):
        meta = self._meta()
        seen = []

        def get(url):
            seen.append(url)
            if url.endswith("/.well-known/oauth-protected-resource/mcp"):
                return {"authorization_servers": ["https://auth"]}
            if url == "https://mcp.example/.well-known/oauth-authorization-server":
                raise RuntimeError("403")  # resource origin may refuse
            if url == "https://auth/.well-known/oauth-authorization-server":
                return dict(meta)
            raise AssertionError(url)

        got = discover("https://mcp.example/mcp", get=get)
        self.assertEqual(got["token_endpoint"], "https://auth/token")
        # resource origin first, issuer second
        self.assertEqual(seen[1], "https://mcp.example/.well-known/oauth-authorization-server")
        self.assertEqual(seen[2], "https://auth/.well-known/oauth-authorization-server")

    def test_register_and_start(self):
        posts = []

        def post(url, payload):
            posts.append((url, payload))
            if url.endswith("/register"):
                return {"client_id": "cid"}
            return {
                "device_code": "dc",
                "user_code": "UC",
                "verification_uri": "https://verify",
                "interval": 1,
            }

        meta = self._meta()
        self.assertEqual(register_client(meta, post=post), "cid")
        device = start_device_flow(meta, "cid", post=post)
        self.assertEqual(device["device_code"], "dc")

    def test_poll_pending_then_success(self):
        responses = [
            OAuthError("authorization_pending"),
            {"access_token": "at", "refresh_token": "rt", "expires_in": 3600},
        ]

        def post(url, payload):
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        sleeps = []
        token = poll_for_token(
            self._meta(),
            "cid",
            {"device_code": "dc", "interval": 1, "expires_in": 10},
            post=post,
            sleep=sleeps.append,
            clock=lambda: 0.0,
        )
        self.assertEqual(token.access_token, "at")
        self.assertEqual(token.refresh_token, "rt")
        self.assertEqual(len(sleeps), 2)

    def test_poll_slow_down_increases_interval(self):
        responses = [OAuthError("slow_down"), {"access_token": "at", "expires_in": 1}]

        def post(url, payload):
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        sleeps = []
        poll_for_token(
            self._meta(),
            "cid",
            {"device_code": "dc", "interval": 2, "expires_in": 10},
            post=post,
            sleep=sleeps.append,
            clock=lambda: 0.0,
        )
        self.assertEqual(sleeps, [2, 7])  # slow_down adds 5s

    def test_refresh(self):
        token = ExecutorToken(
            access_token="old",
            refresh_token="rt",
            client_id="cid",
            token_endpoint="https://auth/token",
        )

        def post(url, payload):
            self.assertEqual(payload["grant_type"], "refresh_token")
            self.assertEqual(payload["refresh_token"], "rt")
            return {"access_token": "new", "expires_in": 60}

        out = refresh(token, post=post, clock=lambda: 100.0)
        self.assertEqual(out.access_token, "new")
        self.assertEqual(out.expires_at, 160.0)

    def test_login_end_to_end(self):
        echo = []
        with TemporaryDirectory() as td:
            store = Path(td) / "tok.json"

            def get(url):
                if "protected-resource" in url:
                    return {"authorization_servers": ["https://auth"]}
                return self._meta()

            def post(url, payload):
                if url.endswith("/register"):
                    return {"client_id": "cid"}
                if url.endswith("/device"):
                    return {
                        "device_code": "dc",
                        "user_code": "UC-123",
                        "verification_uri": "https://verify",
                        "interval": 0.1,
                    }
                return {"access_token": "at", "refresh_token": "rt", "expires_in": 60}

            token = login(
                "https://mcp.example/mcp",
                get=get,
                post=post,
                post_form_fn=post,
                sleep=lambda s: None,
                echo=echo.append,
                store=store,
            )
            self.assertEqual(token.access_token, "at")
            self.assertTrue(any("UC-123" in line for line in echo))
            self.assertEqual(load_token(store).access_token, "at")
            gateway = json.loads((store.parent / "gateway-mcp.json").read_text())
            self.assertEqual(
                gateway["mcpServers"]["executor"]["url"], "https://mcp.example/mcp"
            )


if __name__ == "__main__":
    unittest.main()
