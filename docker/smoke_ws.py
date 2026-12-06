"""Headless end-to-end check of the served TUI: open the textual-serve websocket like a browser tab,
wait for the index to load, type a query, wait for the search to finish.

    docker compose exec app python docker/smoke_ws.py ["query"] [--timeout 600]
Exit 0 when the TUI reports "✓ Ready" and then "✓ hybrid search finished".
"""
import argparse
import asyncio
import re
import sys
import time

import aiohttp

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]|\x1b[=>]")


async def main(url: str, query: str, timeout: float) -> int:
    t0, screen = time.time(), ""

    async def wait_for(ws, pattern: str) -> str | None:
        nonlocal screen
        while time.time() - t0 < timeout:
            try:
                msg = await ws.receive(timeout=5)
            except asyncio.TimeoutError:
                continue
            if msg.type == aiohttp.WSMsgType.BINARY:
                screen += ANSI.sub("", msg.data.decode("utf-8", "replace"))
            elif msg.type == aiohttp.WSMsgType.TEXT:
                screen += msg.data
            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                return None
            m = re.search(pattern, screen)
            if m:
                return m.group(0)
        return None

    async with aiohttp.ClientSession() as s, s.ws_connect(f"{url}?width=160&height=48") as ws:
        ready = await wait_for(ws, r"✓ Ready:[^│\n]{0,120}")
        print(f"[{time.time() - t0:6.1f}s] {ready or 'no Ready line'}", flush=True)
        if not ready:
            print(screen[-2000:])
            return 1
        await ws.send_json(["stdin", query + "\r"])
        done = await wait_for(ws, r"(✓ \w+ search finished[^│\n]{0,80}|✗ Search failed[^│\n]{0,200})")
        print(f"[{time.time() - t0:6.1f}s] {done or 'no finish line'}", flush=True)
        return 0 if done and done.startswith("✓") else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="debt collector keeps calling about a debt I already paid")
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a.url, a.query, a.timeout)))
