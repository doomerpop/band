"""Loopback preview with the same URL layout as a project on GitHub Pages."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import argparse

PUBLIC = Path(__file__).resolve().parent / 'docs'


class Preview(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kw):
        super().__init__(*args, directory=str(PUBLIC), **kw)

    def send_head(self):
        if urlsplit(self.path).path in ('/', '/band'):
            self.send_response(302)
            self.send_header('Location', '/band/')
            self.end_headers()
            return None
        if not self.path.startswith('/band/'):
            self.send_error(404)
            return None
        self.path = self.path[len('/band'):]
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8916)
    with ThreadingHTTPServer(('127.0.0.1', parser.parse_args().port), Preview) as server:
        print(f'http://127.0.0.1:{server.server_port}/band/', flush=True)
        server.serve_forever()
