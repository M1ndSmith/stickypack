"""Qasper (Dasigi et al., NAACL 2021) → stickypack turns. Download is opt-in."""

from __future__ import annotations

import json
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from stickypack.bench.traces import Turn
from stickypack.types import Candidate, LayerName

QASPER_SYSTEM = (
    "You are answering questions about this NLP paper. Quote only the provided paragraphs."
)
_TRAIN_DEV_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
_TEST_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
_SPLIT_FILES = {
    "train": (_TRAIN_DEV_URL, "qasper-train-v0.3.json"),
    "dev": (_TRAIN_DEV_URL, "qasper-dev-v0.3.json"),
    "test": (_TEST_URL, "qasper-test-v0.3.json"),
}


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "stickypack" / "qasper"


def _lexical_score(query: str, text: str, turn_idx: int, chunk_idx: int) -> float:
    q = set(query.lower().split())
    t = set(text.lower().split())
    overlap = len(q & t) / max(len(q), 1)
    jitter = ((turn_idx * 3 + chunk_idx * 7) % 11) * 0.004
    return overlap + jitter + 0.05


def _is_float_selected(text: str) -> bool:
    return text.strip().upper().startswith("FLOAT SELECTED")


def _iter_papers(raw: object) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(raw, dict):
        if "qas" in raw or "full_text" in raw:
            pid = str(raw.get("id", "paper"))
            return [(pid, raw)]
        out: list[tuple[str, dict[str, Any]]] = []
        for key, value in raw.items():
            if isinstance(value, dict) and ("qas" in value or "full_text" in value):
                out.append((str(key), value))
        return out
    if isinstance(raw, list):
        papers: list[tuple[str, dict[str, Any]]] = []
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                papers.append((str(item.get("id", i)), item))
        return papers
    return []


def _iter_body_paragraphs(full_text: object) -> list[str]:
    if isinstance(full_text, list):
        paras: list[str] = []
        for section in full_text:
            if isinstance(section, dict):
                paras.extend(str(p) for p in (section.get("paragraphs") or []))
            elif isinstance(section, str):
                paras.append(section)
        return paras
    if isinstance(full_text, dict):
        paragraphs = full_text.get("paragraphs")
        if isinstance(paragraphs, list) and paragraphs and isinstance(paragraphs[0], list):
            return [str(p) for sec in paragraphs for p in sec]
        if isinstance(paragraphs, list):
            return [str(p) for p in paragraphs]
    return []


def _paragraphs(paper: dict[str, Any], max_paragraphs: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    abstract = str(paper.get("abstract") or "").strip()
    if abstract:
        out.append(("p_abstract", abstract))
    for i, para in enumerate(_iter_body_paragraphs(paper.get("full_text"))):
        text = para.strip()
        if not text or _is_float_selected(text):
            continue
        out.append((f"p_{i}", text))
        if len(out) >= max_paragraphs:
            break
    return out[:max_paragraphs]


def _iter_qas(paper: dict[str, Any]) -> list[dict[str, Any]]:
    qas = paper.get("qas")
    if isinstance(qas, list):
        return [q for q in qas if isinstance(q, dict)]
    if isinstance(qas, dict) and "question" in qas:
        questions = list(qas.get("question") or [])
        answers = list(qas.get("answers") or [])
        qids = list(qas.get("question_id") or [None] * len(questions))
        rows: list[dict[str, Any]] = []
        for i, question in enumerate(questions):
            row: dict[str, Any] = {
                "question": question,
                "question_id": qids[i] if i < len(qids) else None,
            }
            if i < len(answers):
                row["answers"] = answers[i]
            rows.append(row)
        return rows
    return []


def _iter_answer_dicts(qa: dict[str, Any]) -> list[dict[str, Any]]:
    answers = qa.get("answers") or []
    if isinstance(answers, dict) and "answer" in answers:
        answers = [{"answer": a, "annotation_id": i} for i, a in enumerate(answers["answer"])]
    out: list[dict[str, Any]] = []
    if not isinstance(answers, list):
        return out
    for item in answers:
        if not isinstance(item, dict):
            continue
        if "unanswerable" in item:
            out.append(item)
            continue
        ans = item.get("answer")
        if isinstance(ans, dict):
            out.append(ans)
        elif isinstance(ans, list):
            out.extend(a for a in ans if isinstance(a, dict))
    return out


def _is_unanswerable(ans: dict[str, Any]) -> bool:
    flag = ans.get("unanswerable")
    return flag is True or flag == "true"


def _needles_from_answers(answers: list[dict[str, Any]]) -> tuple[str, ...]:
    usable = [a for a in answers if not _is_unanswerable(a)]
    found: list[str] = []
    seen: set[str] = set()
    for ans in usable:
        evidence = [str(x) for x in (ans.get("evidence") or []) if str(x).strip()]
        spans = [str(x) for x in (ans.get("extractive_spans") or []) if str(x).strip()]
        for item in evidence or spans:
            if _is_float_selected(item):
                continue
            if item not in seen:
                seen.add(item)
                found.append(item)
    return tuple(found)


def _l0_candidates(paper_id: str, paper: dict[str, Any]) -> list[Candidate]:
    title = str(paper.get("title") or paper_id).strip()
    abstract = str(paper.get("abstract") or "").strip()
    text = f"{QASPER_SYSTEM}\n\nTitle: {title}\n\nAbstract: {abstract}"
    return [
        Candidate(id="system", text=text, score=1e9, pin=True, layer_hint="l0"),
    ]


def papers_to_turns(
    papers: list[tuple[str, dict[str, Any]]],
    *,
    min_questions: int = 5,
    max_papers: int = 1,
    max_paragraphs: int = 40,
) -> list[Turn]:
    turns: list[Turn] = []
    kept = 0
    for paper_id, paper in papers:
        paras = _paragraphs(paper, max_paragraphs)
        if not paras:
            continue
        l0 = _l0_candidates(paper_id, paper)
        paper_turns: list[Turn] = []
        for qi, qa in enumerate(_iter_qas(paper)):
            query = str(qa.get("question") or "").strip()
            if not query:
                continue
            answers = _iter_answer_dicts(qa)
            if answers and all(_is_unanswerable(a) for a in answers):
                continue
            needles = _needles_from_answers(answers)
            if not needles:
                continue
            docs = tuple(
                Candidate(
                    id=cid,
                    text=text,
                    score=_lexical_score(query, text, qi, j),
                )
                for j, (cid, text) in enumerate(paras)
            )
            paper_turns.append(
                Turn(
                    query=query,
                    candidates=tuple(l0) + docs,
                    needles=needles,
                    session=paper_id,
                )
            )
        if len(paper_turns) < min_questions:
            continue
        turns.extend(paper_turns)
        kept += 1
        if kept >= max_papers:
            break
    return turns


def load_qasper_json(
    source: Path | dict[str, Any] | list[Any],
    *,
    min_questions: int = 5,
    max_papers: int = 1,
    max_paragraphs: int = 40,
) -> list[Turn]:
    if isinstance(source, Path):
        raw: object = json.loads(source.read_text(encoding="utf-8"))
    else:
        raw = source
    return papers_to_turns(
        _iter_papers(raw),
        min_questions=min_questions,
        max_papers=max_papers,
        max_paragraphs=max_paragraphs,
    )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as handle:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
        tmp.replace(dest)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"failed to download Qasper from {url}: {exc}") from exc


def _extract_json(tgz: Path, filename: str, dest: Path) -> None:
    with tarfile.open(tgz, "r:gz") as tar:
        member = next(
            (m for m in tar.getmembers() if m.isfile() and Path(m.name).name == filename),
            None,
        )
        if member is None:
            raise RuntimeError(f"Qasper archive {tgz} does not contain {filename}")
        extracted = tar.extractfile(member)
        if extracted is None:
            raise RuntimeError(f"could not read {filename} from {tgz}")
        dest.write_bytes(extracted.read())


def fetch_qasper_split(split: str = "dev", cache_dir: Path | None = None) -> Path:
    if split not in _SPLIT_FILES:
        raise RuntimeError(f"unknown Qasper split {split!r}; expected train, dev, or test")
    url, filename = _SPLIT_FILES[split]
    cache = cache_dir or default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    json_path = cache / filename
    if json_path.is_file():
        return json_path
    tgz = cache / Path(url).name
    if not tgz.is_file():
        _download(url, tgz)
    try:
        _extract_json(tgz, filename, json_path)
    except (tarfile.TarError, OSError) as exc:
        raise RuntimeError(f"failed to extract Qasper {filename}: {exc}") from exc
    return json_path


def load_qasper(
    *,
    split: str = "dev",
    max_papers: int = 1,
    min_questions: int = 5,
    max_paragraphs: int = 40,
    cache_dir: Path | None = None,
    source: Path | None = None,
) -> list[Turn]:
    path = source if source is not None else fetch_qasper_split(split, cache_dir=cache_dir)
    turns = load_qasper_json(
        path,
        min_questions=min_questions,
        max_papers=max_papers,
        max_paragraphs=max_paragraphs,
    )
    if not turns:
        raise RuntimeError(
            "no Qasper papers matched the filters "
            f"(split={split}, min_questions={min_questions}, max_papers={max_papers})"
        )
    return turns


def is_l0_candidate(candidate: Candidate, pin: set[str] | None = None) -> bool:
    pins = pin or {"system", "tools"}
    hint: LayerName | None = candidate.layer_hint
    return candidate.pin or hint == "l0" or candidate.id in pins
