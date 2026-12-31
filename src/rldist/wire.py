"""Length-prefixed message framing over TCP: 1-byte kind + 8-byte length + payload."""
from __future__ import annotations

import pickle
import socket
import struct
import threading
import time
from typing import Any

HDR = struct.Struct("<BQ")
SEG, MSG, STATUS, HELLO, WELCOME, WEIGHTS, CTRL, BYE = 1, 2, 3, 4, 5, 6, 7, 8


def tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, val in ((socket.SO_SNDBUF, 8 << 20), (socket.SO_RCVBUF, 8 << 20)):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, val)
        except OSError:
            pass


def recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed")
        got += k
    return buf


class Channel:
    """Thread-safe framed sender + single-reader receiver on one socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.lock = threading.Lock()
        self.sent_bytes = 0
        self.recv_bytes = 0
        # working-load link stats per message kind: [bytes, busy seconds, messages]. "busy" = time inside sendall
        # (sender) or from a header's arrival to its payload's last byte (receiver), i.e. only while data flows.
        self.tx: dict[int, list[float]] = {}
        self.rx: dict[int, list[float]] = {}

    def send(self, kind: int, payload: bytes | bytearray | memoryview) -> None:
        with self.lock:
            t0 = time.perf_counter()
            self.sock.sendall(HDR.pack(kind, len(payload)))
            self.sock.sendall(payload)
            n = HDR.size + len(payload)
            self.sent_bytes += n
            a = self.tx.setdefault(kind, [0, 0.0, 0])
            a[0] += n
            a[1] += time.perf_counter() - t0
            a[2] += 1

    def send_obj(self, kind: int, obj: Any) -> None:
        self.send(kind, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

    def recv(self) -> tuple[int, bytearray]:
        kind, n = HDR.unpack(recv_exact(self.sock, HDR.size))
        t0 = time.perf_counter()
        payload = recv_exact(self.sock, n) if n else bytearray()
        self.recv_bytes += HDR.size + n
        a = self.rx.setdefault(kind, [0, 0.0, 0])
        a[0] += HDR.size + n
        a[1] += time.perf_counter() - t0
        a[2] += 1
        return kind, payload

    def stats(self) -> dict[str, Any]:
        """Cumulative per-kind counters + the kernel's smoothed RTT of this connection (TCP_INFO, Linux)."""
        out: dict[str, Any] = {"tx": {str(k): [int(v[0]), round(v[1], 4), int(v[2])] for k, v in list(self.tx.items())},
                               "rx": {str(k): [int(v[0]), round(v[1], 4), int(v[2])] for k, v in list(self.rx.items())}}
        try:
            info = self.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
            rtt, rttvar = struct.unpack_from("<II", info, 68)
            out["rtt_us"], out["rttvar_us"] = rtt, rttvar
            out["retrans"] = struct.unpack_from("<I", info, 100)[0]
        except (OSError, AttributeError, struct.error):
            pass
        return out

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
