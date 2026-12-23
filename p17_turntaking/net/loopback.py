"""Keep WebRTC on this machine.

What it is: aiortc offers every address except 127.0.0.1, and can ask a public
STUN server who we are. This module turns both around: only 127.0.0.1 is
offered, and the server list is always empty.
Why it exists in a voice agent: a lab that leaks packets to the internet is
not a lab. A test lists our open sockets and fails on any other address.
"""
from __future__ import annotations

import os
from pathlib import Path

from p17_turntaking import LOOPBACK


def stay_local() -> None:
    from aioice import ice

    ice.get_host_addresses = lambda use_ipv4, use_ipv6: [LOOPBACK]


# [S13] No STUN, no TURN: the only candidate is this machine.
def peer_connection():
    from aiortc import RTCConfiguration, RTCPeerConnection

    stay_local()
    return RTCPeerConnection(RTCConfiguration(iceServers=[]))


def open_addresses() -> set[str]:
    """Every local address this process has a UDP or TCP socket on, from /proc."""
    mine = set()
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("socket:["):
            mine.add(target[8:-1])
    found = set()
    for table in ("udp", "tcp", "udp6", "tcp6"):
        for line in Path(f"/proc/self/net/{table}").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[9] in mine:
                raw = bytes.fromhex(fields[1].split(":")[0])
                words = [raw[i:i + 4][::-1] for i in range(0, len(raw), 4)]
                found.add(".".join(str(b) for b in words[0]) if len(words) == 1 else b"".join(words).hex())
    return found
