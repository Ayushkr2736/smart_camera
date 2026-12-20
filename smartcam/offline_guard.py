"""Runtime proof of constraint 3 ("offline at run time").

When SMARTCAM_OFFLINE=1 (the default in Docker and in eval), any attempt by
any library in this process to open a socket to a non-private address raises
OfflineViolation and is logged. Loopback and private ranges (Docker network,
local Ollama) stay allowed. This turns "we promise no outside calls" into a
property that tests can check (tests/test_offline_guard.py).

Covered: socket.connect, socket.connect_ex (TCP and connected UDP) and
socket.sendto (unconnected UDP). The guard itself never does a DNS lookup:
libraries resolve names before connecting, so connect() normally receives an IP
literal. A bare hostname reaching connect() is allowed only if it is
"localhost" or a single-label name (a Docker Compose service such as "see" or
"ollama"); any dotted public-looking name is blocked.

Not covered (documented limitation): raw sockets and subprocesses that open
their own connections. The Docker `internal: true` network is the second,
independent layer that blocks those.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import socket

log = logging.getLogger("smartcam.offline")
_ORIG_CONNECT = socket.socket.connect
_ORIG_CONNECT_EX = socket.socket.connect_ex
_ORIG_SENDTO = socket.socket.sendto
_installed = False


class OfflineViolation(ConnectionError):
    pass


def _allowed(host) -> bool:
    """True if `host` (an address tuple or host string) is local/private. No DNS."""
    if isinstance(host, (tuple, list)):
        host = host[0]
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode()
    host = str(host).strip("[]")
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:  # a hostname, not an IP literal
        return host == "localhost" or "." not in host
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _check(sock: socket.socket, address) -> None:
    if sock.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(address):
        log.error("blocked outbound connection to %s", address)
        raise OfflineViolation(f"offline mode: blocked connection to {address}")


def install() -> None:
    global _installed
    if _installed:
        return

    def connect(self, address):
        _check(self, address)
        return _ORIG_CONNECT(self, address)

    def connect_ex(self, address):
        _check(self, address)
        return _ORIG_CONNECT_EX(self, address)

    def sendto(self, data, *args):
        _check(self, args[-1])  # sendto(data, address) or sendto(data, flags, address)
        return _ORIG_SENDTO(self, data, *args)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = sendto  # type: ignore[method-assign]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("YOLO_OFFLINE", "1")
    _installed = True


def uninstall() -> None:
    global _installed
    socket.socket.connect = _ORIG_CONNECT  # type: ignore[method-assign]
    socket.socket.connect_ex = _ORIG_CONNECT_EX  # type: ignore[method-assign]
    socket.socket.sendto = _ORIG_SENDTO  # type: ignore[method-assign]
    _installed = False


if os.environ.get("SMARTCAM_OFFLINE", "0") == "1":
    install()
