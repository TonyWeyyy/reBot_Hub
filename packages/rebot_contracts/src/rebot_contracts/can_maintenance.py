"""An operation-scoped Linux abstract socket disappears even on client death.

Liveness is separate from SocketCAN occupancy: interrupted callers can abandon
an operation without ever opening a CAN handle. Never infer death from a timer.
"""
import errno
import socket
import uuid


def owner_socket(operation: str) -> socket.socket:
    if uuid.UUID(hex=operation).hex != operation:
        raise ValueError("无效的 CAN 维护编号")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.bind("\0rebot-can-" + operation)
    except BaseException:
        sock.close()
        raise
    return sock


def owner_alive(operation: str) -> bool:
    try:
        with owner_socket(operation):
            return False
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return True
        raise
