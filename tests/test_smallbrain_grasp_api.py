"""HTTP contract checks that never connect to a robot or camera."""

import asyncio
import sys
from pathlib import Path
import unittest
import uuid

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.smallbrain_grasp_api.server import (
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    TOOL_ACTIONS,
    contract,
    create_app,
    RunnerClient,
    runner_request_id,
)


class FakeSubmitter:
    def __init__(self):
        self.calls = []
        self.accepted = {}

    async def submit(self, action, request_id):
        self.calls.append((action, request_id))
        if request_id in self.accepted:
            if self.accepted[request_id] != action:
                return {"type": "error", "error": {"code": "ID_CONFLICT", "message": "请求编号已用于其他动作"}}
            return {"type": "accepted", "request_id": request_id, "job_id": "job-1", "duplicate": True}
        if self.accepted:
            return {"type": "error", "error": {"code": "BUSY", "message": "机械臂已有任务"}}
        self.accepted[request_id] = action
        return {"type": "accepted", "request_id": request_id, "job_id": "job-1"}


class FakeWebSocket:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)

    async def receive_json(self):
        return next(self.replies)


class GraspApiTest(unittest.TestCase):
    def test_runner_protocol_uses_fixed_action_parameters(self):
        async def run():
            request_id = str(uuid.uuid4())
            ws = FakeWebSocket([
                {"type": "hello_ack", "capabilities": ["grasp_bottle", "grasp_bag"]},
                {"type": "progress", "message": "another event"},
                {"type": "accepted", "request_id": request_id, "job_id": "job-1"},
            ])
            client = RunnerClient.__new__(RunnerClient)
            response = await client._submit_ws(ws, "grasp_bag", request_id)
            self.assertEqual(response["type"], "accepted")
            self.assertEqual(ws.sent[0]["type"], "hello")
            self.assertEqual(ws.sent[1], {
                "version": 1, "type": "run", "request_id": request_id,
                "action": "grasp_bag",
                "params": {"headless": True, "speed_percent": 18, "planning_timeout_s": 120},
            })

        asyncio.run(run())

    def test_discovery_contracts_and_submission_behavior(self):
        asyncio.run(self._run())

    async def _run(self):
        submitter = FakeSubmitter()
        app = create_app("http://127.0.0.1:8896", "test-token", submitter)
        async with TestServer(app) as server, TestClient(server) as client:
            response = await client.get("/tools")
            assert response.status == 200
            rows = (await response.json())["tools"]
            assert {row["tool_id"] for row in rows} == set(TOOL_ACTIONS)
            assert INPUT_SCHEMA["additionalProperties"] is False
            assert INPUT_SCHEMA["properties"] == {}
            assert len(OUTPUT_SCHEMA["oneOf"]) == 2
            assert all("invocation_id" not in branch["properties"] for branch in OUTPUT_SCHEMA["oneOf"])
            for row in rows:
                detail = await client.get("/tools/" + row["tool_id"])
                assert detail.status == 200
                assert await detail.json() == row
                assert row == contract(row["tool_id"], "http://127.0.0.1:8896")
            assert (await client.get("/tools/smallbrain.unknown")).status == 404

            uri = "/api/tools/smallbrain.grasp_bottle"
            invocation_id = "sbi_bottle_001"
            payload = {"invocation_id": invocation_id}
            assert (await client.post(uri, json=payload)).status == 401
            headers = {"Authorization": "Bearer test-token"}
            bad = await client.post(uri, headers=headers, json={"invocation_id": invocation_id, "argv": "evil"})
            assert bad.status == 400
            assert submitter.calls == []
            accepted = await client.post(uri, headers=headers, json=payload)
            assert accepted.status == 200
            assert await accepted.json() == {"invocation_id": invocation_id, "status": "running"}
            duplicate = await client.post(uri, headers=headers, json=payload)
            assert await duplicate.json() == {"invocation_id": invocation_id, "status": "running"}
            bag_id = "sbi_bag_002"
            busy = await client.post("/api/tools/smallbrain.grasp_bag", headers=headers, json={"invocation_id": bag_id})
            assert (await busy.json())["error"]["code"] == "BUSY"
            assert submitter.calls == [
                ("grasp_bottle", runner_request_id(invocation_id)),
                ("grasp_bottle", runner_request_id(invocation_id)),
                ("grasp_bag", runner_request_id(bag_id)),
            ]



if __name__ == "__main__":
    unittest.main()
