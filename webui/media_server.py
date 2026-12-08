"""Servidor local de videos para la WebUI.

st.video(ruta) lee el archivo entero en memoria y lo manda en bloque al navegador: con videos
de cientos de MB el reproductor se queda cargando sin fin. Aquí se sirven por trozos (Range),
como un servidor de video normal, y solo los archivos que la WebUI registra con url_for().
"""

import hashlib
import mimetypes
import os
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_CHUNK = 1024 * 1024
_lock = threading.Lock()
_server: ThreadingHTTPServer | None = None
_files: dict[str, str] = {}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._serve(send_body=True)

    def do_HEAD(self):
        self._serve(send_body=False)

    def log_message(self, *args):
        pass

    def _serve(self, send_body: bool):
        token = urllib.parse.urlparse(self.path).path.strip("/").split("/", 1)[0]
        path = _files.get(token)
        if not path or not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        start, end = 0, size - 1
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
            else:  # «bytes=-N»: los últimos N bytes
                start = max(0, size - int(match.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not send_body:
            return
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    data = f.read(min(_CHUNK, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (ConnectionError, OSError):
            pass  # el navegador corta la conexión al saltar a otro punto del video


def _ensure_server() -> int:
    global _server
    with _lock:
        if _server is None:
            # Escucha en la misma interfaz que la WebUI (0.0.0.0 para verla desde otros equipos).
            host = (os.environ.get("MPT_WEBUI_HOST") or "127.0.0.1").strip() or "127.0.0.1"
            _server = ThreadingHTTPServer((host, 0), _Handler)
            _server.daemon_threads = True
            threading.Thread(target=_server.serve_forever, name="splicer-media", daemon=True).start()
        return _server.server_address[1]


def url_for(path: str, browser_host: str = "127.0.0.1") -> str:
    """URL por la que el navegador puede reproducir `path` por trozos."""
    path = os.path.abspath(path)
    stat = os.stat(path)
    # La fecha y el tamaño entran en el token: si el archivo se rehace, el navegador no usa la copia vieja.
    token = hashlib.sha1(f"{path}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")).hexdigest()[:20]
    _files[token] = path
    port = _ensure_server()
    name = urllib.parse.quote(os.path.basename(path))
    return f"http://{browser_host}:{port}/{token}/{name}"
