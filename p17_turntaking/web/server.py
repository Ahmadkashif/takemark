"""Serves the two pages and carries what the peers see and hear to them.

What it is: one small WebSocket server. A tab gets JSON events, and the
director's tab also gets the sound its peer heard, each piece with its RTP
time. A click comes back with the RTP time that the tab was playing.
Why it exists in a voice agent: the sound in a tab is a little later than in
the peer. The click names the sound, not the moment, so that doesn't matter.
"""
from __future__ import annotations

import asyncio
import http
import json
import struct
from pathlib import Path

import numpy as np

from p17_turntaking import LOOPBACK

PAGES = {"/narrator": "narrator.html", "/director": "director.html", "/common.js": "common.js", "/style.css": "style.css"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
HERE = Path(__file__).parent


class Tabs:
    def __init__(self) -> None:
        self.open: dict[str, set] = {"narrator": set(), "director": set()}
        self.past: list[str] = []                       # a tab that opens late still sees the story so far
        self.begin, self.on_click = asyncio.Event(), lambda rtp: None

    def tell(self, kind: str, **data) -> None:
        text = json.dumps({"kind": kind, **data})
        if kind != "at":
            self.past = [*([] if kind == "scene" else self.past), text]
        self._send(("narrator", "director"), text)

    def sound(self, rtp: int, rate: int, sound: np.ndarray, filled: bool) -> None:
        pcm = (np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes()
        self._send(("director",), struct.pack("<III", rtp & 0xFFFFFFFF, rate, int(filled)) + pcm)

    def _send(self, roles, message) -> None:
        from websockets.asyncio.server import broadcast

        for role in roles:
            broadcast(self.open[role], message)

    async def _tab(self, socket) -> None:
        from websockets.exceptions import ConnectionClosed

        role = socket.request.path.removeprefix("/ws/")
        if role not in self.open:
            return
        self.open[role].add(socket)
        try:
            for text in self.past:
                await socket.send(text)
            async for text in socket:
                said = json.loads(text)
                if said.get("kind") == "begin":
                    self.begin.set()
                elif said.get("kind") == "click" and isinstance(said.get("rtp"), (int, float)):
                    self.on_click(float(said["rtp"]))
        except (ConnectionClosed, json.JSONDecodeError):
            pass
        finally:
            self.open[role].discard(socket)

    @staticmethod
    def _page(connection, request):
        if request.path.startswith("/ws/"):
            return None
        name = PAGES.get(request.path)
        answer = connection.respond(http.HTTPStatus.OK if name else http.HTTPStatus.NOT_FOUND, (HERE / name).read_text() if name else "no such page\n")
        if name:
            del answer.headers["Content-Type"]
            answer.headers["Content-Type"] = TYPES[Path(name).suffix]
        return answer

    async def serve(self, port: int):
        """Only this machine, and only our own pages, may connect."""
        from websockets.asyncio.server import serve

        server = await serve(self._tab, LOOPBACK, port, process_request=self._page, compression=None, origins=[f"http://{LOOPBACK}:{port}"] if port else None)
        return server
