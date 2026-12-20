"""Runtime proof of constraint 3 ("offline at run time").

When SMARTCAM_OFFLINE=1 (the default in Docker and in eval), any attempt by
any library in this process to open a socket to a non-private address raises
OfflineViolation and is logged. Loopback and private ranges (Docker network,
local Ollama) stay allowed. This turns "we promise no outside calls" into a
property that tests can check (tests/test_offline_guard.py).
"""
from __future__ import annotations

import ipaddress
import logging
import os
import socket

log = logging.getLogger("smartcam.offline")
_ORIG_CONNECT = socket.socket.connect
_ORIG_CREATE = socket.create_connection
_installed = False


class OfflineViolation(ConnectionError):
    pass


def _allowed(host) -> bool:
    if isinstance(host, (tuple, list)):
        host = host[0]
    if host is None:
        return True
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        return False  # unresolvable public name: block
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if not (ip.is_loopback or ip.is_private or ip.is_link_local):
            return False
    return True


def install() -> None:
    global _installed
    if _installed:
        return

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(address):
            log.error("blocked outbound connection to %s", address)
            raise OfflineViolation(f"offline mode: blocked connection to {address}")
        return _ORIG_CONNECT(self, address)

    socket.socket.connect = connect
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("YOLO_OFFLINE", "1")
    _installed = True


def uninstall() -> None:
    global _installed
    socket.socket.connect = _ORIG_CONNECT
    _installed = False


if os.environ.get("SMARTCAM_OFFLINE", "0") == "1":
    install()
