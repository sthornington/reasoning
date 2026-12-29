"""Use a local subprocess for model research. Never bind a LAN socket."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect(*, python=None, stations=False, sensors=False):
    if sensors and stations:
        raise ValueError("Select a single offline collection")
    host = "rule_station_data.py" if stations else "research_mcp.py"
    if sensors:
        host = "rule_cold_room_data.py"
    params = StdioServerParameters(
        command=python or sys.executable, args=[str(Path(host).resolve())]
    )
    async with stdio_client(params) as (rx, tx), ClientSession(rx, tx) as session:
        await session.initialize()

        async def call(name, **args):
            result = await session.call_tool(name, args)
            if result.isError:
                raise RuntimeError(result.content[0].text[:200])
            return json.loads(result.content[0].text)

        yield call


async def check():
    async with connect() as call:
        for name, query in [
            ("search_facts", "Europa"),
            ("search_web", "Europa moon"),
            ("search_papers", "abstraction reasoning corpus"),
        ]:
            result = await call(name, query=query)
            print(name, len(result), flush=True)
            assert result
        for i in range(1, 13):
            data = await call("peak_event", month=f"2024-{i:02d}")
            print(data["month"], data["magnitude"], flush=True)
            await asyncio.sleep(0.15)


if __name__ == "__main__":
    asyncio.run(check())
