"""Tests del publisher de Drive vía el servidor MCP remoto (cliente simulado)."""

import json
from pathlib import Path

from hf_tutor.agents.drive_report import REPORT_TITLE, McpDrivePublisher


class StubTool:
    def __init__(self, name: str, payload: dict) -> None:
        self.name = name
        self.payload = payload
        self.calls: list[dict] = []

    def invoke(self, args: dict):
        self.calls.append(args)
        return json.dumps(self.payload)

    async def ainvoke(self, args: dict):
        return self.invoke(args)


class StubClient:
    def __init__(self, tools: list[StubTool]) -> None:
        self._tools = tools

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def get_tools(self):
        return list(self._tools)


def make_publisher(monkeypatch, search: StubTool, *rest: StubTool) -> tuple[McpDrivePublisher, dict]:
    publisher = McpDrivePublisher("https://drivemcp/x", "tok")
    tools = {tool.name: tool for tool in (search, *rest)}
    monkeypatch.setattr(publisher, "_tools", lambda: tools)
    return publisher, tools


def _wired(monkeypatch, tmp_path, search, *rest) -> tuple[McpDrivePublisher, dict, Path]:
    publisher, tools = make_publisher(monkeypatch, search, *rest)
    id_file = tmp_path / "drive_report_id.txt"
    publisher._id_path = id_file
    return publisher, tools, id_file


def test_publish_creates_the_report_when_it_does_not_exist(monkeypatch, tmp_path) -> None:
    created = StubTool("create_file", {"id": "f1", "viewUrl": "https://drive/u/f1"})
    publisher, tools, id_file = _wired(
        monkeypatch,
        tmp_path,
        StubTool("search_files", {"files": []}),
        created,
    )

    out = publisher.publish("# Reporte del docente\n\n- algo")

    assert out == "https://drive/u/f1"  # viewUrl del archivo creado
    (call,) = created.calls
    assert call["title"] == REPORT_TITLE
    assert call["textContent"] == "# Reporte del docente\n\n- algo"
    assert call["contentMimeType"] == "text/markdown"
    assert call["disableConversionToGoogleType"] is True
    assert "title contains" in tools["search_files"].calls[0]["query"]
    assert id_file.read_text() == "f1"  # recuerda el archivo creado


def test_publish_updates_the_existing_report_via_a_new_revision(monkeypatch, tmp_path) -> None:
    revision = StubTool("upload_file_revision", {"id": "f9", "viewUrl": "https://drive/u/f9"})
    publisher, _, id_file = _wired(
        monkeypatch,
        tmp_path,
        StubTool("search_files", {"files": [{"id": "f9", "title": REPORT_TITLE}]}),
        revision,
    )

    out = publisher.publish("# Reporte")

    assert out == "https://drive/u/f9"  # viewUrl del archivo actualizado
    (call,) = revision.calls
    assert call == {"fileId": "f9", "textContent": "# Reporte", "contentMimeType": "text/markdown"}
    assert id_file.read_text() == "f9"


def test_publish_reuses_the_stored_file_id_without_searching(monkeypatch, tmp_path) -> None:
    revision = StubTool("upload_file_revision", {"id": "f7", "viewUrl": "https://drive/u/f7"})
    search = StubTool("search_files", {"files": [{"id": "otro", "title": REPORT_TITLE}]})
    publisher, tools, id_file = _wired(monkeypatch, tmp_path, search, revision)
    id_file.write_text("f7")

    out = publisher.publish("# v2")

    assert out == "https://drive/u/f7"
    assert revision.calls == [
        {"fileId": "f7", "textContent": "# v2", "contentMimeType": "text/markdown"}
    ]
    assert tools["search_files"].calls == []  # no re-busca cuando ya conoce el id
