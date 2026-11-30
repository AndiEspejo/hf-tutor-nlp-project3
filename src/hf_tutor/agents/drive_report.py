"""Publica el reporte del docente en Google Drive vía el servidor MCP remoto de Drive.

El usuario debe configurar el proyecto GCP (Drive API + Drive MCP API), un OAuth client marcado
"Use this client for an AI-powered agent" y obtener un access token con scopes de Drive
(documentación: developers.google.com/workspace/drive/api/guides/configure-mcp-server).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPORT_TITLE = "hf-tutor — Reporte del docente"
_MIME = "text/markdown"


class McpDrivePublisher:
    """Publica/actualiza el reporte: search -> `upload_file_revision` o `create_file`.

    Guarda el `file_id` del reporte en disco (id_path) para reutilizar el mismo
    documento entre turnos y reinicios; la busqueda queda como respaldo.
    """

    def __init__(self, url: str, token: str, project: str = "", id_path: str | Path | None = None) -> None:
        self._url = url
        self._token = token
        self._project = project
        self._id_path = Path(id_path) if id_path is not None else None

    def publish(self, markdown: str) -> str:
        tools = self._tools()

        def call(name: str, args: dict) -> dict[str, Any]:
            result = asyncio.run(tools[name].ainvoke(args))
            return self._as_json(result)

        file_id = self._stored_id()
        if file_id:
            result = call(
                "upload_file_revision",
                {"fileId": file_id, "textContent": markdown, "contentMimeType": _MIME},
            )
            return result.get("viewUrl") or file_id

        existing = self._search(call)
        if existing:
            file_id = existing["id"]
            self._store_id(file_id)
            result = call(
                "upload_file_revision",
                {"fileId": file_id, "textContent": markdown, "contentMimeType": _MIME},
            )
            return result.get("viewUrl") or file_id

        result = call(
            "create_file",
            {
                "title": REPORT_TITLE,
                "textContent": markdown,
                "contentMimeType": _MIME,
                "disableConversionToGoogleType": True,
            },
        )
        new_id = result.get("id")
        if isinstance(new_id, str) and new_id:
            self._store_id(new_id)
            file_id = new_id
        return result.get("viewUrl") or file_id or ""

    def _tools(self) -> dict[str, Any]:
        async def _collect() -> dict[str, Any]:
            from langchain_mcp_adapters.client import MultiServerMCPClient

            config = {
                "drive": {
                    "transport": "streamable_http",
                    "url": self._url,
                    "headers": self._auth_headers(),
                }
            }
            client = MultiServerMCPClient(config)
            return {tool.name: tool for tool in await client.get_tools()}

        return asyncio.run(_collect())

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        if self._project:
            # Los tokens ADC locales deben nombrar su quota project para el MCP de Drive.
            headers["x-goog-user-project"] = self._project
        return headers

    def _search(self, call) -> dict[str, Any] | None:
        payload = call("search_files", {"query": f"title contains '{REPORT_TITLE}'", "pageSize": 5})
        for file in payload.get("files", []):
            if file.get("title") == REPORT_TITLE and file.get("id"):
                return file
        return None

    # -- id cache local ---------------------------------------------------

    def _stored_id(self) -> str:
        if self._id_path is None:
            return ""
        try:
            return self._id_path.read_text().strip() if self._id_path.is_file() else ""
        except OSError:
            return ""

    def _store_id(self, file_id: str) -> None:
        if self._id_path is None or not file_id:
            return
        try:
            self._id_path.parent.mkdir(parents=True, exist_ok=True)
            self._id_path.write_text(file_id)
        except OSError as exc:
            logger.warning("drive report id store failed: %s", exc)

    def _as_json(self, result: Any) -> dict[str, Any]:
        if isinstance(result, str):
            return json.loads(result)
        if isinstance(result, list):
            text = "".join(part.get("text", "") for part in result if isinstance(part, dict))
            return json.loads(text) if text else {}
        if isinstance(result, dict):
            for key in ("text", "file", "fileContent"):
                if key in result:
                    payload = result[key]
                    return json.loads(payload) if isinstance(payload, str) else dict(payload)
        return dict(result)
