"""Preview the static frontend and explicitly activated immutable releases."""

import argparse
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from publication.validation import FILES, is_release_id

WEB_ROOT = Path(__file__).resolve().parent


class PreviewHandler(SimpleHTTPRequestHandler):
    """Serve only the pointer and allowed versioned JSON under /data/."""

    data_root = WEB_ROOT / "data"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def translate_path(self, path: str) -> str:
        route = unquote(urlsplit(path).path)
        if route == "/data/current.json":
            return str(self.data_root / "current.json")
        if route.startswith("/data/"):
            parts = route.split("/")
            if (
                len(parts) == 5
                and parts[2] == "releases"
                and is_release_id(parts[3])
                and parts[4] in FILES
            ):
                return str(self.data_root / "releases" / parts[3] / parts[4])
            return str(WEB_ROOT / ".not-found")
        return super().translate_path(path)

    def end_headers(self) -> None:
        versioned = urlsplit(self.path).path.startswith("/data/releases/")
        cache = (
            "public, max-age=31536000, immutable"
            if versioned and Path(self.translate_path(self.path)).is_file()
            else "no-store"
        )
        self.send_header("Cache-Control", cache)
        super().end_headers()

    def list_directory(self, path: str) -> None:
        self.send_error(404)


def main() -> None:
    """Activation takes effect on reload, without restarting the preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=WEB_ROOT / "data")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    PreviewHandler.data_root = args.data_dir.resolve()
    with ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        print(f"Local: http://127.0.0.1:{server.server_address[1]}", flush=True)
        print(f"Data: {PreviewHandler.data_root}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
