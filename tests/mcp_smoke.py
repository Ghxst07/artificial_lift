"""Smoke test: start the MCP server over stdio, list tools, call two of them."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    params = StdioServerParameters(command=sys.executable, args=["-m", "alspine.mcp_server"], env={"PYTHONPATH": "."})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print(len(tools.tools), "tools:", ", ".join(t.name for t in tools.tools))
            for name, args in [("lift_need", {"well": "W13"}), ("diagnose", {"well": "W03"})]:
                res = await s.call_tool(name, args)
                txt = res.content[0].text if res.content else json.dumps(res.structuredContent)
                d = json.loads(txt)
                print(name, "->", d.get("receipt"), str({k: d[k] for k in list(d)[:3]})[:200])


asyncio.run(main())
