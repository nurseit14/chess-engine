"""Play against the engine in your browser:  python play.py

This starts a small web server that only your own computer can reach. The page
sends the list of moves so far, and the server answers with the position or with
the engine's move.
"""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from game import describe, think

PAGE = Path(__file__).with_name("board.html")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        else:
            self.reply(404, "text/plain", b"Not found")

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", 0))
            ask = json.loads(self.rfile.read(size))
            if self.path == "/position":
                answer = describe(ask["moves"])
            elif self.path == "/think":
                answer = think(ask["moves"], ask["level"], ask["brain"])
            else:
                return self.reply(404, "text/plain", b"Not found")
        except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
            return self.reply(400, "text/plain", str(error).encode())
        self.reply(200, "application/json", json.dumps(answer).encode())

    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass  # the page was closed or reloaded while we were thinking

    def log_message(self, *args):
        pass  # keep the terminal quiet


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    except OSError:  # port 8000 is taken, let the system pick a free one
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    address = "http://127.0.0.1:%d" % server.server_port
    print("Playing at %s   (press Ctrl+C to stop)" % address, flush=True)
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
