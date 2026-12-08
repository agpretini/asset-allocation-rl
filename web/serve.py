"""Serve the static frontend and one local publication, without the model API."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB_ROOT = Path(__file__).resolve().parent
FILES = {"manifest.json", "prediction.json", "holdout.json", "equity-curves.json"}


def find_publication(root: Path, requested: Path | None = None) -> Path | None:
    """Select the requested package or the newest complete local export."""
    candidates = (
        [requested.resolve()]
        if requested
        else sorted(
            root.glob("*/manifest.json"),
            reverse=True,
        )
    )
    for candidate in candidates:
        package = candidate if requested else candidate.parent
        if all((package / name).is_file() for name in FILES):
            return package
    if requested:
        raise ValueError("the publication must contain all four exported JSON files")
    return None


class PreviewHandler(SimpleHTTPRequestHandler):
    """Expose only web assets and the four files of the selected publication."""

    publication: Path | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def translate_path(self, path: str) -> str:
        route = unquote(urlsplit(path).path)
        if route.startswith("/data/") and self.publication:
            filename = route.removeprefix("/data/")
            return (
                str(self.publication / filename)
                if filename in FILES
                else str(
                    WEB_ROOT / ".not-found",
                )
            )
        return super().translate_path(path)

    def list_directory(self, path: str) -> None:
        self.send_error(404)


def main() -> None:
    """Start a loopback-only preview; select a new package by restarting it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        PreviewHandler.publication = find_publication(
            WEB_ROOT.parent / "artifacts/publication",
            args.publication,
        )
    except ValueError as error:
        parser.error(str(error))
    with ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        print(f"Local: http://127.0.0.1:{server.server_address[1]}", flush=True)
        print(
            f"Publication: {PreviewHandler.publication or 'not available yet'}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
