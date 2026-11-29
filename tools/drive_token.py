"""Obtiene un access token de Google Drive y lo muestra listo para pegar en `HF_TUTOR_DRIVE_TOKEN`.

Flow OAuth 2.0 "installed app": arranca un server local en `http://127.0.0.1:<port>`, abre la URL
de consentimiento en el browser y captura la redirección. Requiere credenciales del OAuth client
de tu Google Cloud project (marcado "Use this client for an AI-powered agent").

Uso (una sola vez por hora; el access token vence en ~60 minutos):

    uv run python tools/drive_token.py                 # pide CLIENT_ID/SECRET por stdin
    uv run python tools/drive_token.py file creds.json # lee un client_secret JSON descargado
    uv run python tools/drive_token.py env creds.json  # además, imprime la línea lista para .env

Es el usuario quien corre este script y consiente en su browser; nunca otro proceso.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
# drive.file: acceso SOLO a archivos creados por la app - el minimo para publicar el reporte.
SCOPES = ["https://www.googleapis.com/auth/drive.file", "https://www.googleapis.com/auth/drive.readonly"]


class _CallbackHandler(BaseHTTPRequestHandler):
    code: str | None = None
    error: str | None = None

    def do_GET(self) -> None:  # noqa: N802 - the base class names it
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        _CallbackHandler.code = (query.get("code") or [None])[0]
        _CallbackHandler.error = (query.get("error") or [None])[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write("<h1>Listo. Volvé a la terminal.</h1>".encode())

    def log_message(self, *args) -> None:  # silencio: no ensucia la salida del token
        pass


def _client_credentials(path: str | None) -> tuple[str, str]:
    if not path:
        client_id = input("Client ID: ").strip()
        client_secret = input("Client Secret: ").strip()
        return client_id, client_secret
    data = json.loads(open(path, encoding="utf-8").read())
    # los dos formatos oficiales: {"web": {...}} / {"installed": {...}}, o planos
    entry = data.get("web") or data.get("installed") or data
    return entry["client_id"], entry["client_secret"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", nargs="?", help="ruta del client_secret JSON (opcional)")
    parser.add_argument("--port", type=int, default=8765, help="puerto local para el callback")
    parser.add_argument("--env", action="store_true", help="imprimir la línea lista para .env")
    args = parser.parse_args()

    client_id, client_secret = _client_credentials(args.client)
    redirect = f"http://127.0.0.1:{args.port}"

    server = HTTPServer(( "127.0.0.1", args.port), _CallbackHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect,
            "response_type": "code",
            "scope": " ".join(SCOPES),
            "access_type": "online",  # access token de una hora; el reporte se re-publica por turno
            "prompt": "consent",
        }
    )
    print("Abriendo el browser para el consentimiento...", file=sys.stderr)
    webbrowser.open(f"{AUTH_URL}?{params}")
    print(f"Si no abre, andá a: {AUTH_URL}?{params}", file=sys.stderr)

    try:
        while _CallbackHandler.code is None and _CallbackHandler.error is None:
            pass  # el thread del server completa los atributos de clase
    except KeyboardInterrupt:
        print("Cancelado.", file=sys.stderr)
        return
    server.shutdown()
    if _CallbackHandler.error:
        print(f"Google devolvió un error: {_CallbackHandler.error}", file=sys.stderr)
        sys.exit(1)

    body = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": _CallbackHandler.code,
            "grant_type": "authorization_code",
            "redirect_uri": redirect,
        }
    ).encode()
    request = urllib.request.Request(TOKEN_URL, data=body, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read())

    token = payload["access_token"]
    print("\nAccess token obtenido. Pegalo en tu .env:")
    if args.env:
        print(f"HF_TUTOR_DRIVE_TOKEN={token}")
    else:
        print(token)


if __name__ == "__main__":
    main()
