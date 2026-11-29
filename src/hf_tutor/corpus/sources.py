"""Los cursos públicos usados como corpus y cómo descargarlos."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CourseSource:
    id: str
    title: str
    repo: str
    content_dir: str
    url_base: str
    # Posición en el currículo: posiciones menores son prerrequisito de las mayores.
    rank: int


COURSES: dict[str, CourseSource] = {
    "llm-course": CourseSource(
        id="llm-course",
        title="Hugging Face LLM Course",
        repo="https://github.com/huggingface/course",
        content_dir="chapters/en",
        url_base="https://huggingface.co/learn/llm-course",
        rank=0,
    ),
    "agents-course": CourseSource(
        id="agents-course",
        title="Hugging Face Agents Course",
        repo="https://github.com/huggingface/agents-course",
        content_dir="units/en",
        url_base="https://huggingface.co/learn/agents-course",
        rank=1,
    ),
}


def fetch_course(source: CourseSource, raw_dir: Path) -> Path:
    """Clon shallow y sparse del contenido del curso; devuelve el directorio de contenido en inglés."""
    repo_dir = raw_dir / source.id
    if not repo_dir.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        _git("clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse", source.repo, str(repo_dir))
        _git("-C", str(repo_dir), "sparse-checkout", "set", source.content_dir)
    content = repo_dir / source.content_dir
    if not (content / "_toctree.yml").is_file():
        raise FileNotFoundError(f"{content}/_toctree.yml not found; delete {repo_dir} and fetch again")
    return content


def _git(*args: str) -> None:
    subprocess.run(["git", *args], check=True, capture_output=True, text=True)
