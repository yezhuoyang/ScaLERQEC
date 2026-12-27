"""The way from the agent to the notebook: a small server inside the kernel.

The agent's command line starts `scalerqec.notebook.bridge`, and this process asks the kernel here.
The server listens on 127.0.0.1 only, and every request needs the token, which is random and new for
every question. Both ends learn it from an environment variable, because other people on the same
computer can see command lines.
"""

from __future__ import annotations

import http.client
import json
import secrets
import socket
import socketserver
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

VARIABLE = "SCALERQEC_NOTEBOOK"  # port and token
LARGEST = 4_000_000  # bytes of a request


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # else others can take the same port on Windows
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)  # without looking up the name of the computer
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


class Link:
    """The kernel's end.

    `answer` gets the name of a tool and its arguments, in a thread of its own, and returns the
    result.
    """

    def __init__(self, answer: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        self.token = ""
        self.renew()

        class Handler(BaseHTTPRequestHandler):
            timeout = 30

            def do_POST(handler) -> None:
                code, found = self._reply(handler, answer)
                body = json.dumps(found).encode()
                handler.send_response(code)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)

            def log_message(handler, *_: Any) -> None:
                """Nothing: the output of the kernel belongs to the user."""

        self.server = _Server(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, name="scalerqec-link", daemon=True).start()

    def renew(self) -> None:
        """Another token: who had the old one is not heard any more."""
        self.token = secrets.token_urlsafe(32)

    @property
    def address(self) -> str:
        """What the other end must know, for the environment variable."""
        return f"{self.server.server_port} {self.token}"

    def close(self) -> None:
        """Nobody is heard any more."""
        self.token = ""
        self.server.shutdown()
        self.server.server_close()

    def _reply(
        self, request: BaseHTTPRequestHandler, answer: Callable[..., dict[str, Any]]
    ) -> tuple[int, dict[str, Any]]:
        given = request.headers.get("Authorization", "").encode()
        if not self.token or not secrets.compare_digest(given, f"Bearer {self.token}".encode()):
            return 403, {"error": "wrong token"}
        try:
            size = int(request.headers.get("Content-Length", ""))
            if not 0 <= size <= LARGEST:
                raise ValueError("too long")
            asked = json.loads(request.rfile.read(size))
            tool, arguments = str(asked["tool"]), dict(asked["arguments"])
        except (ValueError, KeyError, TypeError):
            return 400, {"error": "this is no request"}
        try:
            return 200, answer(tool, arguments)
        except Exception as error:  # the agent shall read it
            return 200, {"error": f"{type(error).__name__}: {error}"}


def ask(address: str, tool: str, arguments: dict[str, Any], timeout: float = 120) -> dict[str, Any]:
    """The other end: the answer of the kernel.

    Raises:
        ConnectionError: If the kernel is gone, or does not listen to this agent any more.
    """
    port, _, token = address.partition(" ")
    connection = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        body = json.dumps({"tool": tool, "arguments": arguments})
        connection.request("POST", "/", body, {"Authorization": f"Bearer {token}"})
        reply = connection.getresponse()
        found = json.loads(reply.read())
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise ConnectionError(f"the notebook does not answer ({error})") from None
    finally:
        connection.close()
    if reply.status == 403:
        raise ConnectionError("this question has ended: the notebook does not listen any more")
    return dict(found)
