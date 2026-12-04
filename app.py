"""Small local web app. Run: python app.py  then open http://127.0.0.1:8000"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import controller
import middleware

PORT = 8000
PAGE = Path(__file__).resolve().parent / "index.html"


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html")
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/query":
            return self.send(404, {"error": "not found"})
        try:
            middleware.check_local(self.headers, PORT)
            query = middleware.parse_query(self.headers, self.rfile)
        except middleware.BadRequest as e:
            return self.send(400, {"error": str(e)})
        self.send(*controller.handle_query(query))


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
