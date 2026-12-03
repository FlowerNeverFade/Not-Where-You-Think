"""Connection of a worker back to the process that started it (standard library only; imported by every worker).

Messages are (command, argument) one way and ("ok", payload) or ("err", traceback text) the other way.
"""
from __future__ import annotations

from multiprocessing.connection import Client


def connect(address, authkey_hex):
    """`address` is a Unix socket path, or host:port."""
    host, sep, port = address.rpartition(":")
    if sep and port.isdigit() and "/" not in address:
        return Client((host, int(port)), authkey=bytes.fromhex(authkey_hex))
    return Client(address, family="AF_UNIX", authkey=bytes.fromhex(authkey_hex))
