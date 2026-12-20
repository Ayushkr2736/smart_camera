"""The offline guard blocks public addresses and allows local ones."""
from __future__ import annotations

import socket

import pytest

from smartcam import offline_guard


@pytest.fixture
def guard():
    offline_guard.install()
    yield
    offline_guard.uninstall()


def test_blocks_public_ip(guard):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(offline_guard.OfflineViolation):
        s.connect(("8.8.8.8", 443))
    s.close()


def test_allows_loopback(guard):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.socket()
    c.connect(srv.getsockname())  # must not raise
    c.close()
    srv.close()


def test_allows_private_ranges():
    assert offline_guard._allowed(("10.1.2.3", 80))
    assert offline_guard._allowed(("172.18.0.5", 80))
    assert offline_guard._allowed(("192.168.1.10", 80))
    assert not offline_guard._allowed(("1.1.1.1", 80))
