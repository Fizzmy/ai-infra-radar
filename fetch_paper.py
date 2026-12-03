#!/usr/bin/env python3
"""Fetch full text of arXiv papers (HTML -> LaTeX source -> PDF) or GitHub repos for deep reading."""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

from common import RadarError, apply_env_overrides, canonical_arxiv_id, clean, http_request, now_bj, write_private


ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


# ---------------------------------------------------------------------------
# arXiv HTML5 (LaTeXML) -> Clean Markdown + intact LaTeX math + Markdown tables
# ---------------------------------------------------------------------------

class ArxivHTMLToMarkdown(HTMLParser):
    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "svg", "noscript", "button"}
    HEADING_LEVELS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "#####"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip_tag_stack: list[str] = []
        self.math_depth = 0
        self.in_pre = False
        self.in_table = False
        self.table_rows: list[list[str]] = []
        self.current_row: list[str] = []
        self.current_cell: list[str] = []
        self.in_cell = False
        self.sections: list[str] = []
        self.in_heading = False
        self.heading_buf: list[str] = []
        self.bib_reached = False
        self._heading_prefix = "##"

    def _emit(self, text: str):
        if self.in_cell:
            self.current_cell.append(text)
        elif self.in_heading:
            self.heading_buf.append(text)
        else:
            self.out.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]):
        tag = tag.lower()
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        elem_id = (attr_map.get("id") or "").lower()

        if self.bib_reached:
            return
        if "ltx_bibliography" in cls or elem_id in {"bib", "references"}:
            self.bib_reached = True
            return

        if self.skip_tag_stack:
            if tag == self.skip_tag_stack[-1]:
                self.skip_tag_stack.append(tag)
            return

        if tag in self.SKIP_TAGS or "ltx_page_navbar" in cls or "ltx_page_footer" in cls:
            self.skip_tag_stack.append(tag)
            return

        if tag == "math":
            if self.math_depth == 0:
                alt = clean(attr_map.get("alttext"))
                if alt:
                    display = (attr_map.get("display") or "").lower() == "block"
                    self._emit(f"\n$${alt}$$\n" if display else f"${alt}$")
            self.math_depth += 1
            return
        if self.math_depth > 0:
            return

        if tag in self.HEADING_LEVELS:
            self.in_heading = True
            self.heading_buf = []
            self._heading_prefix = self.HEADING_LEVELS[tag]
        elif tag == "p":
            self._emit("\n\n")
        elif tag == "br":
            self._emit("\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag == "pre":
            self.in_pre = True
            self._emit("\n```\n")
        elif tag == "table":
            self.in_table = True
            self.table_rows = []
        elif tag == "tr" and self.in_table:
            self.current_row = []
        elif tag in {"td", "th"} and self.in_table:
            self.in_cell = True
            self.current_cell = []

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if self.bib_reached:
            return
        if self.skip_tag_stack:
            if tag == self.skip_tag_stack[-1]:
                self.skip_tag_stack.pop()
            return
        if tag == "math":
            self.math_depth = max(0, self.math_depth - 1)
            return
        if self.math_depth > 0:
            return

        if tag in self.HEADING_LEVELS and self.in_heading:
            heading_text = re.sub(r"\s+", " ", "".join(self.heading_buf)).strip()
            self.in_heading = False
            self.heading_buf = []
            if heading_text:
                if heading_text.lower() in {"references", "bibliography"}:
                    self.bib_reached = True
                    return
                self.sections.append(heading_text)
                self.out.append(f"\n\n{self._heading_prefix} {heading_text}\n\n")
        elif tag == "pre" and self.in_pre:
            self.in_pre = False
            self._emit("\n```\n")
        elif tag in {"td", "th"} and self.in_cell:
            cell_text = re.sub(r"\s+", " ", "".join(self.current_cell)).strip().replace("|", "\\|")
            self.current_row.append(cell_text)
            self.in_cell = False
            self.current_cell = []
        elif tag == "tr" and self.in_table:
            if any(self.current_row):
                self.table_rows.append(self.current_row)
            self.current_row = []
        elif tag == "table" and self.in_table:
            self.in_table = False
            if self.table_rows:
                ncols = max(len(r) for r in self.table_rows)
                lines = ["\n"]
                for r_idx, row in enumerate(self.table_rows):
                    padded = row + [""] * (ncols - len(row))
                    lines.append("| " + " | ".join(padded) + " |")
                    if r_idx == 0:
                        lines.append("| " + " | ".join("---" for _ in range(ncols)) + " |")
                lines.append("\n")
                self.out.append("\n".join(lines))
            self.table_rows = []

    def handle_data(self, data: str):
        if self.bib_reached or self.skip_tag_stack or self.math_depth > 0:
            return
        if self.in_pre:
            self._emit(data)
        else:
            collapsed = re.sub(r"\s+", " ", data)
            if collapsed:
                self._emit(collapsed)

    def markdown(self) -> str:
        text = "".join(self.out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def parse_arxiv_html(html_text: str) -> tuple[str, list[str]]:
    parser = ArxivHTMLToMarkdown()
    parser.feed(html_text)
    return parser.markdown(), parser.sections


# ---------------------------------------------------------------------------
# arXiv LaTeX e-print source extractor
# ---------------------------------------------------------------------------

def _clean_latex(tex: str) -> tuple[str, list[str]]:
    # Strip comments (unescaped %)
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    m_begin = re.search(r"\\begin\{document\}", tex)
    if m_begin:
        tex = tex[m_begin.end():]
    m_end = re.search(r"\\(?:bibliography|begin\{thebibliography\}|end\{document\})", tex)
    if m_end:
        tex = tex[:m_end.start()]

    sections = []
    def _sec_repl(match):
        level = match.group(1)
        title = re.sub(r"\s+", " ", match.group(2)).strip()
        sections.append(title)
        hashes = {"section": "##", "subsection": "###", "subsubsection": "####"}.get(level, "##")
        return f"\n\n{hashes} {title}\n\n"

    tex = re.sub(r"\\(section|subsection|subsubsection)\*?\{([^{}]+)\}", _sec_repl, tex)
    tex = re.sub(r"\\(?:label|ref|eqref|cite|citep|citet|vspace|hspace|centering|noindent)\*?\{[^{}]*\}", "", tex)
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    return tex.strip(), sections


def extract_arxiv_latex_source(raw: bytes) -> tuple[str, list[str]]:
    files: dict[str, str] = {}
    # Try tar.gz / tar first
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith(".tex") and member.size < 2_000_000:
                    f = tf.extractfile(member)
                    if f:
                        files[member.name.lstrip("./")] = f.read().decode("utf-8", errors="ignore")
    except tarfile.TarError:
        # Try single gzipped .tex or raw .tex
        try:
            text = gzip.decompress(raw).decode("utf-8", errors="ignore")
        except OSError:
            text = raw.decode("utf-8", errors="ignore")
        if "\\begin{document}" in text or "\\section" in text:
            files["main.tex"] = text

    if not files:
        return "", []

    # Pick main tex file
    main_name = next((n for n, c in files.items() if "\\begin{document}" in c), None)
    if not main_name:
        main_name = max(files, key=lambda n: len(files[n]))
    main_tex = files[main_name]

    # Expand simple \input{...} and \include{...}
    def _expand(content: str, depth: int = 0) -> str:
        if depth > 3:
            return content
        def _repl(match):
            target = match.group(1).strip().lstrip("./")
            for cand in (target, f"{target}.tex"):
                if cand in files:
                    return "\n" + _expand(files[cand], depth + 1) + "\n"
            return ""
        return re.sub(r"\\(?:input|include)\{([^{}]+)\}", _repl, content)

    combined = _expand(main_tex)
    return _clean_latex(combined)


# ---------------------------------------------------------------------------
# Metadata & target resolution
# ---------------------------------------------------------------------------

def fetch_arxiv_metadata(arxiv_id: str) -> dict:
    url = f"{ARXIV_API}?{urlencode({'id_list': arxiv_id})}"
    try:
        status, _, raw = http_request(url, timeout=25)
        if status != 200:
            return {}
        root = ET.fromstring(raw)
        entry = root.find("atom:entry", ATOM_NS)
        if entry is None:
            return {}
        title = re.sub(r"\s+", " ", clean(entry.findtext("atom:title", "", ATOM_NS)))
        summary = re.sub(r"\s+", " ", clean(entry.findtext("atom:summary", "", ATOM_NS)))
        authors = [clean(a.findtext("atom:name", "", ATOM_NS)) for a in entry.findall("atom:author", ATOM_NS)]
        published = clean(entry.findtext("atom:published", "", ATOM_NS))[:10]
        comment = clean(entry.findtext("arxiv:comment", "", ATOM_NS))
        return {
            "id": arxiv_id,
            "title": title,
            "abstract": summary,
            "authors": [a for a in authors if a][:10],
            "published": published,
            "comment": comment,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
        }
    except Exception:
        return {}


def resolve_target(target: str, radar_path: Path) -> dict:
    raw = clean(target)
    # 1. Index lookup like "#2" or "2"
    m_idx = re.fullmatch(r"#?(\d+)", raw)
    if m_idx:
        idx = int(m_idx.group(1))
        if not radar_path.exists():
            raise RadarError(f"找不到今日雷达索引文件 {radar_path}，请先运行 radar.py。")
        radar = json.loads(radar_path.read_text(encoding="utf-8"))
        for item in radar.get("items") or []:
            if item.get("index") == idx:
                return item
        raise RadarError(f"今日雷达中找不到编号 #{idx}（共有 {len(radar.get('items') or [])} 项）。")

    # 2. GitHub URL or owner/repo
    m_gh = re.match(r"^https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", raw, re.I)
    if m_gh:
        repo = m_gh.group(1).rstrip("/").removesuffix(".git")
        return {"kind": "repo", "id": repo, "title": repo, "url": f"https://github.com/{repo}"}
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", raw) and not re.match(r"^\d{4}\.", raw):
        return {"kind": "repo", "id": raw, "title": raw, "url": f"https://github.com/{raw}"}

    # 3. arXiv URL or ID
    aid = canonical_arxiv_id(raw)
    if re.fullmatch(r"\d{4}\.\d{4,5}", aid) or re.fullmatch(r"[a-z-]+/\d{7}", aid):
        meta = fetch_arxiv_metadata(aid)
        return {
            "kind": "paper",
            "id": aid,
            "title": meta.get("title") or aid,
            "abstract": meta.get("abstract", ""),
            "authors": meta.get("authors", []),
            "published": meta.get("published", ""),
            "url": f"https://arxiv.org/abs/{aid}",
        }

    raise RadarError(f"无法识别目标：{target}（支持 #编号、arXiv ID/链接、或 GitHub owner/repo 链接）")


# ---------------------------------------------------------------------------
# Fetchers
# ---------------------------------------------------------------------------

def fetch_full_paper(item: dict, fetched_dir: Path, notes_dir: Path, max_chars: int) -> dict:
    aid = canonical_arxiv_id(item["id"])
    if not item.get("abstract"):
        meta = fetch_arxiv_metadata(aid)
        item = {**meta, **item, "title": item.get("title") or meta.get("title", aid)}

    body = ""
    sections: list[str] = []
    source_mode = ""

    # Priority 1: Official arXiv HTML (best fidelity for math & tables)
    try:
        status, _, raw = http_request(f"https://arxiv.org/html/{aid}", timeout=45)
        if status == 200 and len(raw) > 2000:
            html_str = raw.decode("utf-8", errors="ignore")
            if "No HTML" not in html_str[:1500]:
                md, secs = parse_arxiv_html(html_str)
                if len(md) > 1500:
                    body, sections, source_mode = md, secs, "arxiv_html"
    except Exception:
        pass

    # Priority 2: LaTeX e-print source
    if not body:
        try:
            status, hdrs, raw = http_request(f"https://arxiv.org/e-print/{aid}", timeout=45)
            ct = (hdrs.get("Content-Type") or hdrs.get("content-type") or "").lower()
            if status == 200 and "pdf" not in ct and len(raw) > 500:
                md, secs = extract_arxiv_latex_source(raw)
                if len(md) > 1200:
                    body, sections, source_mode = md, secs, "arxiv_latex"
        except Exception:
            pass

    # Priority 3: PDF download (+ optional pymupdf / pypdf text extraction)
    pdf_path = None
    if not body:
        try:
            status, _, raw = http_request(f"https://arxiv.org/pdf/{aid}.pdf", timeout=60)
            if status == 200 and raw.startswith(b"%PDF"):
                fetched_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = fetched_dir / f"arxiv_{aid.replace('/', '_')}.pdf"
                pdf_path.write_bytes(raw)
                source_mode = "arxiv_pdf"
                try:
                    import fitz  # pymupdf
                    doc = fitz.open(stream=raw, filetype="pdf")
                    body = "\n\n".join(page.get_text("text") for page in doc)
                    source_mode = "arxiv_pdf_pymupdf"
                except ImportError:
                    try:
                        from pypdf import PdfReader
                        reader = PdfReader(io.BytesIO(raw))
                        body = "\n\n".join((p.extract_text() or "") for p in reader.pages)
                        source_mode = "arxiv_pdf_pypdf"
                    except ImportError:
                        body = item.get("abstract", "")
        except Exception:
            pass

    if not body:
        body = item.get("abstract", "")
        source_mode = "abstract_only"

    truncated = False
    if len(body) > max_chars:
        body = body[:max_chars] + "\n\n...[正文过长，已截断保留核心主体部分]..."
        truncated = True

    header = [
        f"# {item.get('title', aid)}",
        f"- **arXiv ID**: `{aid}`",
        f"- **URL**: {item.get('url', f'https://arxiv.org/abs/{aid}')}",
    ]
    if item.get("code_url"):
        header.append(f"- **Code**: {item['code_url']}")
    if item.get("authors"):
        header.append(f"- **Authors**: {', '.join(item['authors'])}")
    if item.get("published"):
        header.append(f"- **Published**: {item['published']}")
    header.append(f"- **Extracted Via**: `{source_mode}`")
    if item.get("abstract"):
        header.extend(["", "## Abstract", item["abstract"]])
    header.extend(["", "## Full Text", body])

    slug = f"arxiv_{aid.replace('/', '_')}"
    out_path = fetched_dir / f"{slug}.md"
    write_private(out_path, "\n".join(header) + "\n")

    today = now_bj().date()
    note_path = notes_dir / today.strftime("%Y-%m") / f"{today.isoformat()}-{slug}.md"
    return {
        "kind": "paper",
        "id": aid,
        "title": item.get("title", aid),
        "url": item.get("url", f"https://arxiv.org/abs/{aid}"),
        "code_url": item.get("code_url", ""),
        "source_mode": source_mode,
        "truncated": truncated,
        "char_count": len(body),
        "sections": sections[:25],
        "content_path": str(out_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
        "suggested_note_path": str(note_path),
    }


def fetch_github_repo(
    item: dict,
    config: dict,
    fetched_dir: Path,
    repos_dir: Path,
    notes_dir: Path,
    do_clone: bool,
    max_chars: int,
) -> dict:
    repo = item.get("repo_name") or item["id"].split("@")[0]
    token = clean((config.get("github") or {}).get("token") or os.environ.get("GITHUB_TOKEN", ""))
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    meta = {}
    status, _, raw = http_request(f"https://api.github.com/repos/{repo}", headers=headers, timeout=25)
    if status == 200:
        meta = json.loads(raw.decode("utf-8"))
    default_branch = clean(meta.get("default_branch")) or "main"

    readme_text = ""
    status, _, raw = http_request(f"https://api.github.com/repos/{repo}/readme", headers=headers, timeout=25)
    if status == 200:
        rm = json.loads(raw.decode("utf-8"))
        if rm.get("encoding") == "base64" and rm.get("content"):
            readme_text = base64.b64decode(rm["content"]).decode("utf-8", errors="ignore")

    tree_files = []
    status, _, raw = http_request(
        f"https://api.github.com/repos/{repo}/git/trees/{default_branch}?recursive=1",
        headers=headers,
        timeout=25,
    )
    if status == 200:
        tree_payload = json.loads(raw.decode("utf-8"))
        for entry in tree_payload.get("tree") or []:
            if entry.get("type") == "blob":
                p = entry.get("path", "")
                if not any(seg in p.lower() for seg in ("node_modules/", ".git/", "assets/", "images/")):
                    tree_files.append(p)
            if len(tree_files) >= 180:
                break

    cloned_path = None
    git_bin = shutil.which("git")
    if do_clone and git_bin:
        repos_dir.mkdir(parents=True, exist_ok=True)
        dest = repos_dir / repo.replace("/", "__")
        run_kwargs: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt" and create_no_window:
            run_kwargs["creationflags"] = create_no_window
        try:
            if dest.exists():
                subprocess.run([git_bin, "-C", str(dest), "pull", "--ff-only"], check=False, timeout=45, **run_kwargs)
            else:
                subprocess.run(
                    [git_bin, "clone", "--depth", "1", f"https://github.com/{repo}.git", str(dest)],
                    check=True,
                    timeout=90,
                    **run_kwargs,
                )
            if dest.exists():
                cloned_path = dest
        except Exception:
            cloned_path = None

    if len(readme_text) > max_chars:
        readme_text = readme_text[:max_chars] + "\n\n...[README 过长已截断]..."

    doc = [
        f"# GitHub Repo: {repo}",
        f"- **URL**: https://github.com/{repo}",
        f"- **Stars**: {meta.get('stargazers_count', item.get('stars', '?'))}",
        f"- **Language**: {meta.get('language') or item.get('language', '-')}",
        f"- **Description**: {clean(meta.get('description') or item.get('description'))}",
        f"- **Topics**: {', '.join(meta.get('topics') or item.get('topics') or [])}",
        f"- **Local Shallow Clone**: `{cloned_path}`" if cloned_path else "- **Local Shallow Clone**: 未克隆",
        "",
        "## Repository File Tree (partial)",
        "```text",
        "\n".join(tree_files[:150]) or "(empty)",
        "```",
        "",
        "## README",
        readme_text or "(no README)",
    ]

    slug = f"repo_{repo.replace('/', '__')}"
    out_path = fetched_dir / f"{slug}.md"
    write_private(out_path, "\n".join(doc) + "\n")

    today = now_bj().date()
    note_path = notes_dir / today.strftime("%Y-%m") / f"{today.isoformat()}-{slug}.md"
    return {
        "kind": "repo",
        "id": repo,
        "title": repo,
        "url": f"https://github.com/{repo}",
        "stars": meta.get("stargazers_count", item.get("stars")),
        "file_count_listed": len(tree_files),
        "cloned_path": str(cloned_path) if cloned_path else None,
        "content_path": str(out_path),
        "suggested_note_path": str(note_path),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="拉取论文全文（HTML/LaTeX/PDF）或 GitHub 仓库供深度精读。")
    parser.add_argument("target", nargs="?", help="目标：今日编号（如 #2 或 2）、arXiv ID/链接、或 GitHub 仓库链接")
    parser.add_argument("--config", type=Path, default=base_dir / "config.json")
    parser.add_argument("--radar-file", type=Path, default=base_dir / "data" / "latest.json")
    parser.add_argument("--list", action="store_true", help="列出今日雷达中的所有编号与标题")
    parser.add_argument("--no-clone", action="store_true", help="抓取 GitHub 仓库时跳过 git clone，仅拉取 README 与目录树")
    parser.add_argument("--max-chars", type=int, default=60000, help="正文最大保留字符数（默认 60000）")
    args = parser.parse_args()

    radar_path = args.radar_file.expanduser().resolve()
    if args.list:
        if not radar_path.exists():
            print("尚未生成雷达索引，请先运行 radar.py。", file=sys.stderr)
            return 1
        radar = json.loads(radar_path.read_text(encoding="utf-8"))
        print(f"雷达日期: {radar.get('date')} | 共 {len(radar.get('items') or [])} 项")
        for it in radar.get("items") or []:
            print(f"#{it['index']} [{it['kind']}] {it['title']} -> {it['url']}")
        return 0

    if not args.target:
        parser.error("请提供目标（例如 #1、2511.12345 或 GitHub 链接），或使用 --list 查看今日列表")

    config = {}
    cfg_path = args.config.expanduser().resolve()
    if cfg_path.exists():
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            config = {}
    config = apply_env_overrides(config)

    fetched_dir = base_dir / "data" / "fetched"
    repos_dir = base_dir / "data" / "repos"
    notes_dir = base_dir / "notes"

    try:
        item = resolve_target(args.target, radar_path)
        if item["kind"] == "paper":
            manifest = fetch_full_paper(item, fetched_dir, notes_dir, max_chars=args.max_chars)
        else:
            manifest = fetch_github_repo(
                item, config, fetched_dir, repos_dir, notes_dir,
                do_clone=not args.no_clone, max_chars=args.max_chars,
            )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    except (RadarError, OSError) as exc:
        print(f"抓取失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
