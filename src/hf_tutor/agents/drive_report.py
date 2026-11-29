"""Publica el reporte del docente en Google Drive vía el servidor MCP remoto de Drive.

El usuario debe configurar el proyecto GCP (Drive API + Drive MCP API), un OAuth client marcado
"Use this client for an AI-powered agent" y obtener un access token con scopes de Drive
(documentación: developers.google.com/workspace/drive/api/guides/configure-mcp-server).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

REPORT_TITLE = "hf-tutor — Reporte del docente"
_MIME = "text/markdown"


class McpDrivePublisher:
    """Publica/actualiza el reporte: `search_files` -> `upload_file_revision` o `create_file`."""

    def __init__(self, url: str, token: str) -> None:
        self._url = url
        self._token = token

    def publish(self, markdown: str) -> str:
        tools = self._tools()

        def call(name: str, args: dict) -> dict[str, Any]:
            result = asyncio.run(tools[name].ainvoke(args))
            return self._as_json(result)

        existing = self._search(call)
        if existing:
            file_id = existing["id"]
            result = call(
                "upload_file_revision",
                {"fileId": file_id, "textContent": markdown, "contentMimeType": _MIME},
            )
        else:
            file_id = None
            result = call(
                "create_file",
                {
                    "title": REPORT_TITLE,
                    "textContent": markdown,
                    "contentMimeType": _MIME,
                    "disableConversionToGoogleType": True,
                },
            )
        return result.get("viewUrl") or result.get("id") or file_id or ""

    def _tools(self) -> dict[str, Any]:
        async def _collect() -> dict[str, Any]:
            from langchain_mcp_adapters.client import MultiServerMCPClient

            config = {
                "drive": {
                    "transport": "streamable_http",
                    "url": self._url,
                    "headers": {"Authorization": f"Bearer {self._token}"},
                }
            }
            client = MultiServerMCPClient(config)
            return {tool.name: tool for tool in await client.get_tools()}

        return asyncio.run(_collect())

    def _search(self, call) -> dict[str, Any] | None:
        payload = call("search_files", {"query": f"title contains '{REPORT_TITLE}'", "pageSize": 5})
        for file in payload.get("files", []):
            if file.get("title") == REPORT_TITLE and file.get("id"):
                return file
        return None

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
