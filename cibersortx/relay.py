"""Internal Docker network relay for the vendor's legacy plain-HTTP licence URL.
Only the vendor's real TLS endpoint is reachable. Never log a request target.
"""
import http.client
import select
import socket
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOST = "cibersortx.stanford.edu"
ENDPOINT = "/inc/ajax.validate.php"

class Relay(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_CONNECT(self):
        if self.path.lower() != HOST + ":443":
            self.send_error(403)
            return
        try:
            with socket.create_connection((HOST, 443), 15) as upstream:
                self.send_response(200)
                self.end_headers()
                while True:
                    incoming, _, _ = select.select([self.connection, upstream], [], [], 90)
                    if not incoming:
                        return
                    for src in incoming:
                        data = src.recv(32768)
                        if not data:
                            return
                        (upstream if src is self.connection else self.connection).sendall(data)
        except OSError:
            return

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        target = urlsplit(self.path)
        if (target.scheme != "http" or target.netloc.lower() not in {HOST, HOST + ":80"}
                or target.path != ENDPOINT or target.fragment):
            self.send_error(403)
            return
        conn = http.client.HTTPSConnection(HOST, timeout=30, context=ssl.create_default_context())
        try:
            size = int(self.headers.get("Content-Length","0"))
            if not 0 <= size <= 65536:
                self.send_error(413)
                return
            payload = self.rfile.read(size) if size else None
            resource = ENDPOINT + ("?" + target.query if target.query else "")
            conn.request(self.command, resource, body=payload, headers={
                "Content-Type": self.headers.get("Content-Type","application/octet-stream")})
            answer = conn.getresponse()
            data = answer.read(1048577)
            if len(data)>1048576:
                self.send_error(502)
                return
            self.send_response(answer.status)
            self.send_header("Content-Type",answer.getheader("Content-Type","text/plain"))
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError,OSError,http.client.HTTPException):
            self.send_error(502)
        finally:
            conn.close()

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0",8787), Relay).serve_forever()
