"""Smallbrain discovery and submission API for the existing PiPER runner.

This process does not control hardware. It only submits fixed actions to the
authenticated runner and returns the runner's submission snapshot.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
from pathlib import Path
import ssl
from urllib.parse import urlsplit
import uuid

import aiohttp
from aiohttp import web


TOOL_ACTIONS = {
    "smallbrain.grasp_bottle": "grasp_bottle",
    "smallbrain.grasp_bag": "grasp_bag",
}
DESCRIPTIONS = {
    "smallbrain.grasp_bottle": "提交一次 PiPER 瓶子抓取、转运、释放并回零任务；running 仅表示已受理。",
    "smallbrain.grasp_bag": "提交一次 PiPER 袋子抓取、转运、释放并回零任务；running 仅表示已受理。",
}
INPUT_SCHEMA = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "status": {"const": "running"},
            },
            "required": ["status"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "status": {"const": "failed"},
                "error": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "minLength": 1},
                        "message": {"type": "string", "minLength": 1},
                    },
                    "required": ["code", "message"],
                    "additionalProperties": False,
                },
            },
            "required": ["status", "error"],
            "additionalProperties": False,
        },
    ],
}


def contract(tool_id: str, public_base_url: str) -> dict:
    if tool_id not in TOOL_ACTIONS:
        raise KeyError(tool_id)
    return {
        "tool_id": tool_id,
        "description": DESCRIPTIONS[tool_id],
        "api_url": f"{public_base_url.rstrip('/')}/api/tools/{tool_id}",
        "input_schema": INPUT_SCHEMA,
        "output_schema": OUTPUT_SCHEMA,
    }


def validate_input(value: object) -> str:
    if not isinstance(value, dict) or set(value) != {"invocation_id"}:
        raise ValueError("请求体只能包含平台注入的 invocation_id")
    invocation_id = value["invocation_id"]
    if (not isinstance(invocation_id, str) or not invocation_id.strip()
            or len(invocation_id) > 256):
        raise ValueError("invocation_id 必须是非空且不超过 256 字符的字符串")
    return invocation_id


def runner_request_id(invocation_id: str) -> str:
    """Stable UUID for the runner's idempotency journal, across HTTP retries."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "smallbrain-grasp:" + invocation_id))


class RunnerClient:
    def __init__(self, url: str, token: str, certificate: Path):
        if not url.startswith("wss://") or not token or not certificate.is_file():
            raise ValueError("runner 必须使用 WSS、Bearer Token 和可信证书")
        self.url = url
        self.token = token
        self.certificate = certificate

    async def submit(self, action: str, request_id: str) -> dict:
        context = ssl.create_default_context(cafile=str(self.certificate))
        # The deployed runner certificate is pinned above, but its hostname may
        # differ from the loopback address used for this local connection.
        context.check_hostname = False
        timeout = aiohttp.ClientTimeout(total=12, connect=5, sock_connect=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(
                self.url,
                headers={"Authorization": "Bearer " + self.token},
                ssl=context,
                heartbeat=5,
                max_msg_size=65536,
            ) as ws:
                return await self._submit_ws(ws, action, request_id)

    async def _submit_ws(self, ws, action: str, request_id: str) -> dict:
        await ws.send_json({"version": 1, "type": "hello", "request_id": str(uuid.uuid4())})
        hello = await self._receive(ws, {"hello_ack"})
        if hello.get("type") == "error":
            return hello
        if action not in hello.get("capabilities", ()):
            return {"type": "error", "error": {"code": "ACTION_UNAVAILABLE", "message": "runner 未开放该抓取动作"}}
        await ws.send_json({
            "version": 1,
            "type": "run",
            "request_id": request_id,
            "action": action,
            "params": {"headless": True, "speed_percent": 18, "planning_timeout_s": 120},
        })
        return await self._receive(ws, {"accepted"})

    @staticmethod
    async def _receive(ws: aiohttp.ClientWebSocketResponse, wanted: set[str]) -> dict:
        while True:
            message = await ws.receive_json()
            if not isinstance(message, dict):
                raise RuntimeError("runner 返回非对象消息")
            if message.get("type") in wanted or message.get("type") == "error":
                return message


def create_app(public_base_url: str, bearer_token: str, submitter) -> web.Application:
    parsed = urlsplit(public_base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("", "/") or not bearer_token):
        raise ValueError("需要绝对 public_base_url 和 API Bearer Token")
    app = web.Application(client_max_size=8192)

    async def list_tools(_request):
        return web.json_response({"tools": [contract(item, public_base_url) for item in TOOL_ACTIONS]})

    async def get_tool(request):
        tool_id = request.match_info["tool_id"]
        if tool_id not in TOOL_ACTIONS:
            raise web.HTTPNotFound()
        return web.json_response(contract(tool_id, public_base_url))

    async def call_tool(request):
        tool_id = request.match_info["tool_id"]
        if tool_id not in TOOL_ACTIONS:
            raise web.HTTPNotFound()
        supplied = request.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied, "Bearer " + bearer_token):
            raise web.HTTPUnauthorized()
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            body = await request.json()
            invocation_id = validate_input(body)
        except (ValueError, UnicodeDecodeError) as exc:
            return web.json_response(
                {"status": "failed", "error": {"code": "INVALID_INPUT", "message": str(exc)}},
                status=400,
            )
        request_id = runner_request_id(invocation_id)
        logging.info("grasp submit tool_id=%s invocation_id=%s runner_request_id=%s",
                     tool_id, invocation_id, request_id)
        try:
            response = await asyncio.wait_for(submitter.submit(TOOL_ACTIONS[tool_id], request_id), timeout=15)
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError, RuntimeError, TypeError):
            logging.warning("grasp submit uncertain tool_id=%s invocation_id=%s", tool_id, invocation_id)
            return web.json_response({
                "invocation_id": invocation_id,
                "status": "failed",
                "error": {"code": "SUBMISSION_UNCERTAIN", "message": "runner 响应不可用；任务可能已受理，请查询状态后再决定是否重试"},
            })
        if (response.get("type") == "accepted"
                and response.get("request_id") == request_id
                and isinstance(response.get("job_id"), str)
                and response["job_id"]):
            logging.info("grasp accepted tool_id=%s invocation_id=%s runner_job_id=%s",
                         tool_id, invocation_id, response["job_id"])
            return web.json_response({"invocation_id": invocation_id, "status": "running"})
        error = response.get("error") or {}
        logging.warning("grasp rejected tool_id=%s invocation_id=%s code=%s",
                        tool_id, invocation_id, error.get("code"))
        return web.json_response({
            "invocation_id": invocation_id,
            "status": "failed",
            "error": {
                "code": str(error.get("code") or "RUNNER_REJECTED")[:128],
                "message": str(error.get("message") or "runner 未受理请求")[:512],
            },
        })

    app.router.add_get("/tools", list_tools)
    app.router.add_get("/tools/{tool_id}", get_tool)
    app.router.add_post("/api/tools/{tool_id}", call_tool)
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8896)
    parser.add_argument("--public-base-url", required=True)
    parser.add_argument("--runner-url", default="wss://127.0.0.1:8765/ws")
    parser.add_argument("--runner-cert", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()
    api_token = os.environ.get("SMALLBRAIN_GRASP_API_TOKEN", "")
    runner_token = os.environ.get("PIPER_RUNNER_TOKEN", "")
    if not args.public_base_url.startswith("https://"):
        parser.error("生产服务的 public-base-url 必须使用 HTTPS")
    client = RunnerClient(args.runner_url, runner_token, args.runner_cert)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(args.cert, args.key)
    web.run_app(create_app(args.public_base_url, api_token, client), host=args.host, port=args.port, ssl_context=tls)


if __name__ == "__main__":
    main()
