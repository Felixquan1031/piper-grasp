"""Read-only LAN discovery; all execution URLs still use authenticated HTTPS."""

import argparse

from aiohttp import web

from tools.smallbrain_grasp_api.server import TOOL_ACTIONS, contract


def create_app(api_base_url: str) -> web.Application:
    app = web.Application()

    async def list_tools(_request):
        return web.json_response({"tools": [contract(t, api_base_url) for t in TOOL_ACTIONS]})

    async def get_tool(request):
        tool_id = request.match_info["tool_id"]
        if tool_id not in TOOL_ACTIONS:
            raise web.HTTPNotFound()
        return web.json_response(contract(tool_id, api_base_url))

    app.router.add_get("/tools", list_tools)
    app.router.add_get("/tools/{tool_id}", get_tool)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8897)
    parser.add_argument("--api-base-url", required=True)
    args = parser.parse_args()
    web.run_app(create_app(args.api_base_url), host=args.host, port=args.port)
