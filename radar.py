#!/usr/bin/env python3
"""Daily AI Infra Radar (arXiv + HuggingFace Daily Papers + GitHub) -> WeCom / Feishu Bot & Deep-Read Index."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

from common import (
    FEISHU_TEXT_MAX_BYTES,
    RadarError,
    TZ,
    WECOM_MD_MAX_BYTES,
    WECOM_TEXT_MAX_BYTES,
    apply_env_overrides,
    call_llm,
    canonical_arxiv_id,
    chunk_blocks,
    clean,
    exclusive_lock,
    extract_json_object,
    http_request,
    now_bj,
    send_feishu,
    send_wecom,
    write_json,
    write_private,
)


ARXIV_API = "https://export.arxiv.org/api/query"
HF_DAILY_API = "https://huggingface.co/api/daily_papers"
GITHUB_SEARCH_API = "https://api.github.com/search/repositories"

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", re.I)


def extract_github_url(text: str) -> str:
    m = GITHUB_URL_RE.search(text or "")
    if not m:
        return ""
    return m.group(0).rstrip(".,);:]")


def parse_iso_dt(value: str) -> Optional[datetime]:
    value = clean(value)
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(TZ) if dt.tzinfo else dt.replace(tzinfo=TZ)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Data source collectors
# ---------------------------------------------------------------------------

def fetch_arxiv_papers(
    arxiv_cfg: dict,
    cutoff: datetime,
    errors: Optional[list[str]] = None,
) -> list[dict]:
    if not arxiv_cfg.get("enabled", True):
        return []
    queries = arxiv_cfg.get("queries") or []
    max_results = int(arxiv_cfg.get("max_results_per_query", 150))
    max_pages = max(1, int(arxiv_cfg.get("max_pages_per_query", 2)))
    papers_by_id: dict[str, dict] = {}
    request_count = 0

    for idx, query in enumerate(queries):
        for page in range(max_pages):
            if request_count > 0:
                time.sleep(3.0)  # Respect arXiv API rate limit
            request_count += 1
            params = urlencode({
                "search_query": query,
                "start": page * max_results,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            })
            url = f"{ARXIV_API}?{params}"
            try:
                status, _, raw = http_request(url, timeout=45)
            except RadarError as exc:
                msg = f"arXiv 查询 #{idx + 1} (第 {page + 1} 页) 失败：{exc}"
                print(f"提示：{msg}", file=sys.stderr)
                if errors is not None:
                    errors.append(msg)
                break
            if status != 200:
                msg = f"arXiv 查询 #{idx + 1} (第 {page + 1} 页) 返回 HTTP {status}"
                print(f"提示：{msg}", file=sys.stderr)
                if errors is not None:
                    errors.append(msg)
                break

            try:
                root = ET.fromstring(raw)
            except ET.ParseError as exc:
                print(f"提示：arXiv XML 解析失败：{exc}", file=sys.stderr)
                break

            entries = root.findall("atom:entry", ATOM_NS)
            if not entries:
                break

            reached_cutoff = False
            for entry in entries:
                raw_id = entry.findtext("atom:id", "", ATOM_NS)
                aid = canonical_arxiv_id(raw_id)
                if not aid:
                    continue
                published_str = entry.findtext("atom:published", "", ATOM_NS)
                published_dt = parse_iso_dt(published_str)
                if published_dt and published_dt < cutoff:
                    reached_cutoff = True
                    continue

                title = re.sub(r"\s+", " ", clean(entry.findtext("atom:title", "", ATOM_NS)))
                summary = re.sub(r"\s+", " ", clean(entry.findtext("atom:summary", "", ATOM_NS)))
                comment = re.sub(r"\s+", " ", clean(entry.findtext("arxiv:comment", "", ATOM_NS)))
                authors = [
                    clean(a.findtext("atom:name", "", ATOM_NS))
                    for a in entry.findall("atom:author", ATOM_NS)
                    if clean(a.findtext("atom:name", "", ATOM_NS))
                ]
                categories = [
                    clean(c.attrib.get("term"))
                    for c in entry.findall("atom:category", ATOM_NS)
                    if clean(c.attrib.get("term"))
                ]
                code_url = extract_github_url(f"{comment} {summary}")
                if aid not in papers_by_id:
                    papers_by_id[aid] = {
                        "kind": "paper",
                        "id": aid,
                        "title": title,
                        "abstract": summary,
                        "comment": comment,
                        "authors": authors[:8],
                        "categories": categories[:5],
                        "published": published_dt.strftime("%Y-%m-%d") if published_dt else "",
                        "url": f"https://arxiv.org/abs/{aid}",
                        "code_url": code_url,
                        "hf_upvotes": 0,
                        "org": "",
                        "sources": ["arxiv"],
                    }
                elif code_url and not papers_by_id[aid]["code_url"]:
                    papers_by_id[aid]["code_url"] = code_url

            if reached_cutoff or len(entries) < max_results:
                break

    return list(papers_by_id.values())


def fetch_hf_daily_papers(
    hf_cfg: dict,
    target_day: date,
    errors: Optional[list[str]] = None,
) -> list[dict]:
    if not hf_cfg.get("enabled", True):
        return []
    lookback = max(1, int(hf_cfg.get("lookback_days", 21)))
    papers_by_id: dict[str, dict] = {}
    fetched_days = 0

    for offset in range(lookback):
        d = target_day - timedelta(days=offset)
        # HF Daily Papers only publishes on weekdays; skip historical weekend dates to save requests.
        if offset > 0 and d.weekday() >= 5:
            continue
        if fetched_days > 0:
            time.sleep(0.15)
        fetched_days += 1
        url = f"{HF_DAILY_API}?date={d.isoformat()}"
        try:
            status, _, raw = http_request(url, timeout=20)
        except RadarError as exc:
            msg = f"HuggingFace Daily Papers ({d}) 不可达：{exc}"
            print(f"提示：{msg}", file=sys.stderr)
            if errors is not None:
                errors.append(msg)
            break
        if status != 200:
            continue
        try:
            items = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(items, list):
            continue

        for item in items:
            if not isinstance(item, dict):
                continue
            p = item.get("paper") if isinstance(item.get("paper"), dict) else item
            aid = canonical_arxiv_id(p.get("id") or "")
            if not aid or not re.match(r"^\d{4}\.\d{4,5}$", aid):
                continue
            title = re.sub(r"\s+", " ", clean(p.get("title") or item.get("title")))
            summary = re.sub(r"\s+", " ", clean(p.get("summary") or item.get("summary")))
            upvotes = int(p.get("upvotes") or item.get("upvotes") or 0)
            org_obj = item.get("organization") or p.get("organization") or {}
            org = clean(org_obj.get("fullname") or org_obj.get("name")) if isinstance(org_obj, dict) else ""
            code_url = clean(p.get("githubRepo") or item.get("githubRepo") or "")
            if not code_url:
                code_url = extract_github_url(summary)
            authors = []
            for a in (p.get("authors") or [])[:8]:
                if isinstance(a, dict) and clean(a.get("name")):
                    authors.append(clean(a["name"]))
                elif isinstance(a, str) and clean(a):
                    authors.append(clean(a))
            if aid not in papers_by_id or upvotes > papers_by_id[aid]["hf_upvotes"]:
                papers_by_id[aid] = {
                    "kind": "paper",
                    "id": aid,
                    "title": title,
                    "abstract": summary,
                    "comment": "",
                    "authors": authors,
                    "categories": [],
                    "published": d.isoformat(),
                    "url": f"https://arxiv.org/abs/{aid}",
                    "code_url": code_url,
                    "hf_upvotes": upvotes,
                    "org": org,
                    "sources": ["hf_daily"],
                }

    return list(papers_by_id.values())


def merge_papers(arxiv_papers: list[dict], hf_papers: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {p["id"]: p for p in arxiv_papers}
    for hp in hf_papers:
        aid = hp["id"]
        if aid in merged:
            cur = merged[aid]
            cur["hf_upvotes"] = max(cur.get("hf_upvotes", 0), hp.get("hf_upvotes", 0))
            if hp.get("code_url") and not cur.get("code_url"):
                cur["code_url"] = hp["code_url"]
            if hp.get("org") and not cur.get("org"):
                cur["org"] = hp["org"]
            if "hf_daily" not in cur["sources"]:
                cur["sources"].append("hf_daily")
        else:
            merged[aid] = hp
    return list(merged.values())


def fetch_github_repos(
    gh_cfg: dict,
    config: dict,
    target_day: date,
    errors: Optional[list[str]] = None,
) -> list[dict]:
    if not gh_cfg.get("enabled", True):
        return []
    lookback = max(1, int(gh_cfg.get("lookback_days", 180)))
    pushed_days = max(1, int(gh_cfg.get("pushed_days", 14)))
    release_lookback = max(1, int(gh_cfg.get("release_lookback_days", 14)))
    since_str = (target_day - timedelta(days=lookback)).isoformat()
    pushed_str = (target_day - timedelta(days=pushed_days)).isoformat()
    release_cutoff = target_day - timedelta(days=release_lookback)
    min_stars = int(gh_cfg.get("min_stars", 30))
    per_page = min(50, int(gh_cfg.get("max_results_per_query", 20)))
    exclude_pats = [clean(p).casefold() for p in gh_cfg.get("exclude_name_patterns", []) if clean(p)]
    queries = gh_cfg.get("queries") or []
    watched_repos = gh_cfg.get("watched_repos") or []

    token = clean((config.get("github") or {}).get("token") or os.environ.get("GITHUB_TOKEN", ""))
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    repos_by_id: dict[str, dict] = {}
    rate_limited = False

    # 1. Track recent official releases from watched core AI Infra repositories
    for repo in watched_repos:
        url = f"https://api.github.com/repos/{repo}/releases?per_page=2"
        try:
            status, _, raw = http_request(url, headers=headers, timeout=15)
        except RadarError as exc:
            if errors is not None and not rate_limited:
                errors.append(f"GitHub Releases ({repo}) 失败：{exc}")
            continue
        if status == 403:
            msg = "GitHub API 触发匿名限流（HTTP 403），请在 config.json 的 github.token 填入免费只读 PAT"
            print(f"提示：{msg}", file=sys.stderr)
            if errors is not None:
                errors.append(msg)
            rate_limited = True
            break
        if status != 200:
            continue
        try:
            releases = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(releases, list):
            continue
        for rel in releases:
            if not isinstance(rel, dict) or rel.get("draft"):
                continue
            pub_dt = parse_iso_dt(rel.get("published_at") or rel.get("created_at") or "")
            if not pub_dt or pub_dt.date() < release_cutoff:
                continue
            tag = clean(rel.get("tag_name"))
            if not tag:
                continue
            rel_id = f"{repo}@{tag}"
            rel_name = clean(rel.get("name")) or tag
            body = re.sub(r"\s+", " ", clean(rel.get("body")))[:450]
            repos_by_id[rel_id] = {
                "kind": "repo",
                "is_release": True,
                "repo_name": repo,
                "release_tag": tag,
                "id": rel_id,
                "title": f"{repo} {tag}",
                "description": f"[Release {rel_name}] {body}",
                "language": "Release",
                "stars": 9999,
                "topics": ["release", "ai-infra"],
                "created": pub_dt.strftime("%Y-%m-%d"),
                "pushed": pub_dt.strftime("%Y-%m-%d"),
                "url": clean(rel.get("html_url")) or f"https://github.com/{repo}/releases/tag/{tag}",
                "sources": ["github_release"],
            }
            break  # Only latest release per watched repo

    # 2. Discover new high-velocity AI Infra repositories
    for idx, base_q in enumerate(queries):
        if idx > 0:
            time.sleep(1.2)
        full_q = f"{base_q} created:>={since_str} pushed:>={pushed_str}"
        params = urlencode({
            "q": full_q,
            "sort": "stars",
            "order": "desc",
            "per_page": per_page,
        })
        url = f"{GITHUB_SEARCH_API}?{params}"
        try:
            status, _, raw = http_request(url, headers=headers, timeout=30)
        except RadarError as exc:
            msg = f"GitHub 查询 #{idx + 1} 失败：{exc}"
            print(f"提示：{msg}", file=sys.stderr)
            if errors is not None:
                errors.append(msg)
            continue
        if status != 200:
            err_preview = raw.decode("utf-8", errors="ignore")[:160].replace("\n", " ")
            msg = f"GitHub 查询 #{idx + 1} 返回 HTTP {status}: {err_preview}"
            print(f"提示：{msg}", file=sys.stderr)
            if errors is not None and not (status == 403 and rate_limited):
                errors.append(msg)
            if status == 403:
                rate_limited = True
                break
            continue
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue

        for item in payload.get("items") or []:
            if not isinstance(item, dict) or item.get("fork") or item.get("archived"):
                continue
            full_name = clean(item.get("full_name"))
            repo_name = clean(item.get("name")).casefold()
            desc = re.sub(r"\s+", " ", clean(item.get("description")))
            desc_lower = desc.casefold()
            stars = int(item.get("stargazers_count") or 0)
            if not full_name or stars < min_stars or not desc:
                continue
            if any(pat in repo_name or pat in desc_lower for pat in exclude_pats):
                continue
            # Filter SEO keyword-stuffed spam descriptions (e.g. "App, App Windows x64, App Local AI...")
            if desc.count(",") >= 4 and ("windows" in desc_lower or "local ai" in desc_lower):
                continue
            repos_by_id[full_name] = {
                "kind": "repo",
                "is_release": False,
                "id": full_name,
                "title": full_name,
                "description": desc,
                "language": clean(item.get("language")) or "-",
                "stars": stars,
                "topics": [clean(t) for t in (item.get("topics") or [])[:8]],
                "created": clean(item.get("created_at"))[:10],
                "pushed": clean(item.get("pushed_at"))[:10],
                "url": clean(item.get("html_url")) or f"https://github.com/{full_name}",
                "sources": ["github"],
            }

    return list(repos_by_id.values())


# ---------------------------------------------------------------------------
# Stage 1: Deterministic scoring & deduplication
# ---------------------------------------------------------------------------

def _keyword_matches(text_lower: str, keywords: list[str]) -> list[str]:
    hits = []
    for kw in keywords:
        k = kw.strip().casefold()
        if not k:
            continue
        # Short ASCII tokens (<=4 chars like moe, fp8, ppo, sft) use word boundary to avoid false hits.
        if re.fullmatch(r"[a-z0-9_.-]{1,4}", k):
            if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", text_lower):
                hits.append(kw)
        else:
            if k in text_lower:
                hits.append(kw)
    return hits


def score_paper_rule(
    paper: dict,
    scoring_cfg: dict,
    target_day: Optional[date] = None,
) -> tuple[float, list[str]]:
    blob = " ".join([
        paper.get("title", ""),
        paper.get("abstract", ""),
        paper.get("comment", ""),
        paper.get("org", ""),
        " ".join(paper.get("authors", [])),
    ]).casefold()
    title_lower = paper.get("title", "").casefold()

    high_hits = _keyword_matches(blob, scoring_cfg.get("high_priority_keywords", []))
    title_high_hits = _keyword_matches(title_lower, scoring_cfg.get("high_priority_keywords", []))
    med_hits = _keyword_matches(blob, scoring_cfg.get("medium_priority_keywords", []))
    org_hits = _keyword_matches(blob, scoring_cfg.get("watched_orgs_or_authors", []))
    neg_hits = _keyword_matches(blob, scoring_cfg.get("exclude_keywords", []))

    score = 0.0
    score += len(high_hits) * 4.0
    score += len(title_high_hits) * 3.0  # Strong bonus when high-priority keyword appears in title
    score += min(len(med_hits), 6) * 1.5
    score += min(len(org_hits), 2) * 2.5
    score -= len(neg_hits) * 9.0

    if paper.get("code_url"):
        score += 2.5
    if paper.get("hf_upvotes", 0) > 0:
        score += min(6.0, 1.5 + paper["hf_upvotes"] * 0.12)
    cats = set(paper.get("categories", []))
    if cats & {"cs.DC", "cs.AR", "cs.PF"}:
        score += 2.5

    # Gentle recency bonus when scanning multi-week windows so breaking papers surface first,
    # while strong unseen papers from the past 1-3 weeks still outrank weaker new papers.
    if target_day is not None and score > 0 and paper.get("published"):
        try:
            pub_date = date.fromisoformat(str(paper["published"])[:10])
            age_days = (target_day - pub_date).days
            if 0 <= age_days <= 3:
                score += 2.0
            elif 4 <= age_days <= 7:
                score += 1.0
        except ValueError:
            pass

    matched = list(dict.fromkeys(title_high_hits + high_hits + org_hits))[:6]
    return round(score, 2), matched


def score_repo_rule(repo: dict, scoring_cfg: dict) -> tuple[float, list[str]]:
    if repo.get("is_release"):
        return 18.0, ["watched-release"]
    blob = " ".join([
        repo.get("title", ""),
        repo.get("description", ""),
        " ".join(repo.get("topics", [])),
        repo.get("language", ""),
    ]).casefold()

    high_hits = _keyword_matches(blob, scoring_cfg.get("high_priority_keywords", []))
    med_hits = _keyword_matches(blob, scoring_cfg.get("medium_priority_keywords", []))
    org_hits = _keyword_matches(blob, scoring_cfg.get("watched_orgs_or_authors", []))
    neg_hits = _keyword_matches(blob, scoring_cfg.get("exclude_keywords", []))

    score = 0.0
    score += len(high_hits) * 4.0
    score += min(len(med_hits), 5) * 1.5
    score += min(len(org_hits), 2) * 3.0
    score -= len(neg_hits) * 10.0

    stars = repo.get("stars", 0)
    if stars >= 1000:
        score += 6.0
    elif stars >= 300:
        score += 4.0
    elif stars >= 100:
        score += 2.5
    elif stars >= 40:
        score += 1.0

    if repo.get("language", "").casefold() in {"c++", "cuda", "python", "rust"}:
        score += 1.0

    matched = list(dict.fromkeys(high_hits + org_hits))[:6]
    return round(score, 2), matched


def load_seen(state_dir: Path) -> dict:
    path = state_dir / "seen.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_seen(state_dir: Path, seen: dict, keep_days: int = 90):
    cutoff = (now_bj().date() - timedelta(days=keep_days)).isoformat()
    trimmed = {k: v for k, v in seen.items() if isinstance(v, str) and v >= cutoff}
    write_json(state_dir / "seen.json", trimmed)


# ---------------------------------------------------------------------------
# Stage 2: LLM batch reranking & concise technical Chinese summaries
# ---------------------------------------------------------------------------

def rerank_with_llm(
    paper_candidates: list[dict],
    repo_candidates: list[dict],
    profile: dict,
    llm_config: dict,
) -> tuple[list[dict], list[dict], str]:
    out_cfg = profile.get("output", {})
    top_papers = int(out_cfg.get("top_papers", 5))
    top_repos = int(out_cfg.get("top_repos", 3))

    if not llm_config.get("enabled") or (not paper_candidates and not repo_candidates):
        return fallback_select(paper_candidates, repo_candidates, top_papers, top_repos)

    research_focus = clean(profile.get("research_focus"))
    system_prompt = (
        "你是资深 AI Infra 首席工程师，负责帮研究员从今日候选论文与开源项目中挑出最值得看的内容。\n"
        f"研究员核心方向：{research_focus}\n\n"
        "请严格输出一个合法 JSON 对象（不要输出任何额外说明文字），结构如下：\n"
        "{\n"
        '  "overview": "用 1 句轻松干练的中文概括今天 AI Infra 圈最值得看的亮点（35字以内，无 Markdown 符号）",\n'
        '  "papers": [\n'
        '    {"id": "候选里的原始arXiv ID", "score": 9.2, "tag": "预训练/后训练RL/Kernel/MoE/分布式/低精度等2~5字标签", '
        '"takeaway": "1句高信息密度中文点评：点清核心优化手段与关键收益（40~65字，禁止编造摘要里没有的数字，无 Markdown 符号）"}\n'
        "  ],\n"
        '  "repos": [\n'
        '    {"id": "候选里的原始owner/repo", "score": 8.8, "tag": "Kernel/RL框架/分布式/推理等2~5字标签", '
        '"takeaway": "1句中文说清这个项目解决什么痛点、技术亮点是什么（35~55字，无 Markdown 符号）"}\n'
        "  ]\n"
        "}\n"
        f"硬性要求：\n"
        f"1. papers 最多精选 {top_papers} 篇最贴合 AI Infra（预训练/后训练优化）的，按 score 降序；不相关的宁缺毋滥。\n"
        f"2. repos 最多精选 {top_repos} 个硬核工程项目，按 score 降序；排除纯列表/教程/水库。\n"
        f"3. 只能从我提供的候选 id 中选择，绝对不能编造 id 或论文内容。"
    )

    payload_for_llm = {
        "papers": [
            {
                "id": p["id"],
                "title": p["title"],
                "published": p.get("published", ""),
                "categories": p.get("categories", []),
                "org": p.get("org", ""),
                "has_code": bool(p.get("code_url")),
                "hf_upvotes": p.get("hf_upvotes", 0),
                "abstract": p.get("abstract", "")[:750],
            }
            for p in paper_candidates
        ],
        "repos": [
            {
                "id": r["id"],
                "stars": r.get("stars", 0),
                "language": r.get("language", ""),
                "topics": r.get("topics", []),
                "description": r.get("description", "")[:300],
            }
            for r in repo_candidates
        ],
    }

    try:
        raw_text = call_llm(
            llm_config,
            system_prompt=system_prompt,
            user_content=json.dumps(payload_for_llm, ensure_ascii=False),
            timeout=int(llm_config.get("timeout_seconds", 60)),
        )
        parsed = extract_json_object(raw_text)
    except Exception as exc:
        print(f"提示：LLM 重排打分失败（已自动降级为规则排序）-> {exc}", file=sys.stderr)
        return fallback_select(paper_candidates, repo_candidates, top_papers, top_repos)

    paper_map = {p["id"]: p for p in paper_candidates}
    repo_map = {r["id"]: r for r in repo_candidates}

    selected_papers = []
    seen_p = set()
    for item in parsed.get("papers") or []:
        if not isinstance(item, dict):
            continue
        pid = canonical_arxiv_id(item.get("id", ""))
        if pid in paper_map and pid not in seen_p:
            seen_p.add(pid)
            merged = dict(paper_map[pid])
            merged["llm_score"] = item.get("score")
            merged["tag"] = clean(item.get("tag")) or "AI Infra"
            merged["takeaway"] = clean(item.get("takeaway")).replace("**", "").replace("`", "")
            selected_papers.append(merged)
            if len(selected_papers) >= top_papers:
                break

    selected_repos = []
    seen_r = set()
    for item in parsed.get("repos") or []:
        if not isinstance(item, dict):
            continue
        rid = clean(item.get("id"))
        if rid in repo_map and rid not in seen_r:
            seen_r.add(rid)
            merged = dict(repo_map[rid])
            merged["llm_score"] = item.get("score")
            merged["tag"] = clean(item.get("tag")) or "开源"
            merged["takeaway"] = clean(item.get("takeaway")).replace("**", "").replace("`", "")
            selected_repos.append(merged)
            if len(selected_repos) >= top_repos:
                break

    overview = clean(parsed.get("overview")).replace("**", "").replace("`", "")
    # Respect LLM's deliberate filtering (e.g., returning [] when all repo candidates are noise/spam).
    if "papers" not in parsed and paper_candidates:
        selected_papers, _, _ = fallback_select(paper_candidates, [], top_papers, 0)
    if "repos" not in parsed and repo_candidates:
        _, selected_repos, _ = fallback_select([], repo_candidates, 0, top_repos)
    return selected_papers, selected_repos, overview


def fallback_select(
    paper_candidates: list[dict],
    repo_candidates: list[dict],
    top_papers: int,
    top_repos: int,
) -> tuple[list[dict], list[dict], str]:
    sel_p = []
    for p in paper_candidates[:top_papers]:
        item = dict(p)
        item["llm_score"] = None
        item["tag"] = (p.get("matched_keywords") or ["AI Infra"])[0]
        item["takeaway"] = p.get("abstract", "")[:120] + ("…" if len(p.get("abstract", "")) > 120 else "")
        sel_p.append(item)

    sel_r = []
    for r in repo_candidates[:top_repos]:
        item = dict(r)
        item["llm_score"] = None
        item["tag"] = r.get("language") or "开源"
        item["takeaway"] = r.get("description", "")[:110]
        sel_r.append(item)

    return sel_p, sel_r, ""


# ---------------------------------------------------------------------------
# Rendering (WeChat-copy-ready plain text + optional WeCom Markdown)
# ---------------------------------------------------------------------------

def assign_indices(papers: list[dict], repos: list[dict]) -> list[dict]:
    indexed = []
    idx = 1
    for p in papers:
        p["index"] = idx
        indexed.append(p)
        idx += 1
    for r in repos:
        r["index"] = idx
        indexed.append(r)
        idx += 1
    return indexed


def render_radar_messages(
    today: date,
    papers: list[dict],
    repos: list[dict],
    overview: str,
    stats: dict,
    fmt: str = "wechat",
) -> list[str]:
    day_dot = today.strftime("%Y.%m.%d")
    total_picks = len(papers) + len(repos)
    total_scanned = stats.get("raw_papers", 0) + stats.get("raw_repos", 0)
    title = f"📡 AI Infra 每日雷达 {day_dot}（初筛 {total_scanned} → 精选 {total_picks}）"

    blocks: list[str] = []
    if overview:
        blocks.append(f"今日看点：{overview}")

    if papers:
        blocks.append(f"\n【论文精选｜预训练 & 后训练优化】")
        for p in papers:
            badges = []
            if p.get("llm_score") is not None:
                badges.append(f"{p['llm_score']}分")
            if p.get("tag"):
                badges.append(p["tag"])
            pub = clean(p.get("published"))
            if len(pub) >= 10:
                badges.append(pub[5:10])
            if p.get("code_url"):
                badges.append("有代码")
            if p.get("hf_upvotes", 0) > 0:
                badges.append(f"HF▲{p['hf_upvotes']}")
            badge_str = " · ".join(badges)
            org_suffix = f"（{p['org']}）" if p.get("org") else ""
            lines = [
                f"#{p['index']} [{badge_str}] {p['title']}{org_suffix}",
                f"  • {p.get('takeaway') or p.get('abstract', '')[:100]}",
                f"  • 论文：{p['url']}" + (f" | 代码：{p['code_url']}" if p.get("code_url") else ""),
            ]
            blocks.append("\n".join(lines))
    else:
        blocks.append("\n【论文精选】\n• 今日暂无高匹配新论文（周末/节假日 arXiv 停更属正常现象）")

    if repos:
        blocks.append(f"\n【开源动态｜核心版本 & 新项目】")
        for r in repos:
            badges = []
            if r.get("is_release"):
                badges.append("新版本")
            else:
                badges.append(f"★{r['stars']}")
            if r.get("tag"):
                badges.append(r["tag"])
            if r.get("language") and r["language"] not in {"-", "Release"} and r["language"] != r.get("tag"):
                badges.append(r["language"])
            badge_str = " · ".join(badges)
            lines = [
                f"#{r['index']} [{badge_str}] {r['title']}",
                f"  • {r.get('takeaway') or r.get('description', '')[:100]}",
                f"  • 链接：{r['url']}",
            ]
            blocks.append("\n".join(lines))

    blocks.append(
        "\n💡 按需精读：直接运行 `python fetch_paper.py #1` 或给 AI Agent（Open Cowork / Claude Code / Codex 等）发「精读 #1」「对比 #1 #2」「扒源码 #6」即可深读全文并归档笔记。"
    )

    if fmt == "feishu":
        max_bytes = FEISHU_TEXT_MAX_BYTES
    elif fmt == "markdown":
        max_bytes = WECOM_MD_MAX_BYTES
    else:
        max_bytes = WECOM_TEXT_MAX_BYTES
    return chunk_blocks(title, blocks, max_bytes=max_bytes)


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------

def append_run_log(data_dir: Path, message: str) -> None:
    log_path = data_dir / "radar.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.is_file() and log_path.stat().st_size > 1024 * 1024:
        raw = log_path.read_bytes()[-(512 * 1024) :]
        nl = raw.find(b"\n")
        if nl != -1:
            raw = raw[nl + 1 :]
        log_path.write_bytes(raw)
    line = f"[{now_bj().isoformat(timespec='seconds')}] {message.rstrip()}\n"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def load_json_file(path: Path, hint: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RadarError(f"找不到 {path}，{hint}") from exc
    except json.JSONDecodeError as exc:
        raise RadarError(f"{path.name} 第 {exc.lineno} 行 JSON 格式错误。") from exc
    if not isinstance(data, dict):
        raise RadarError(f"{path.name} 顶层必须是 JSON 对象。")
    return data


def run(args) -> None:
    base_dir = Path(__file__).resolve().parent
    config_path = args.config.expanduser().resolve()
    profile_path = args.profile.expanduser().resolve()

    if config_path.exists():
        raw_config = load_json_file(config_path, "请检查 config.json 格式。")
    elif args.dry_run or args.export_only or os.environ.get("WECOM_WEBHOOK_URL") or os.environ.get("FEISHU_WEBHOOK_URL"):
        raw_config = {}
    else:
        raise RadarError(
            f"找不到 {config_path}，请先复制 config.example.json 为 config.json（或使用 --dry-run / 环境变量配置）。"
        )

    config = apply_env_overrides(raw_config)
    profile = load_json_file(profile_path, "请检查 profile.json 是否存在。")

    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    wecom_cfg = config.get("wecom", {})
    feishu_cfg = config.get("feishu", {})
    wecom_webhook = clean(wecom_cfg.get("webhook_url"))
    feishu_webhook = clean(feishu_cfg.get("webhook_url"))
    llm_cfg = dict(config.get("llm", {}))
    if args.no_llm:
        llm_cfg["enabled"] = False

    with exclusive_lock(data_dir / "radar.lock"):
        if args.test_wecom or args.test_webhook:
            now_s = now_bj().strftime("%Y-%m-%d %H:%M:%S")
            test_msg = f"📡 AI Infra 每日雷达连接测试成功（{now_s} 北京时间）"
            sent_channels = []
            if wecom_webhook:
                send_wecom(wecom_webhook, test_msg, fmt=clean(wecom_cfg.get("text_format") or "wechat").lower())
                sent_channels.append("企业微信")
            if feishu_webhook:
                send_feishu(feishu_webhook, test_msg)
                sent_channels.append("飞书")
            if not sent_channels:
                raise RadarError("未配置 wecom.webhook_url 或 feishu.webhook_url，无法发送测试消息。")
            print(f"测试消息已发送到：{' + '.join(sent_channels)}。")
            return

        today = args.date or now_bj().date()
        sent_marker = data_dir / f"sent-{today.isoformat()}"
        already_sent = sent_marker.exists() and not args.dry_run and not args.force
        if already_sent and args.export_dir is None:
            print(f"{today} 的 AI Infra 雷达已发送（如需重发请加 --force）。")
            return

        seen = {} if args.ignore_seen else load_seen(data_dir)
        arxiv_cfg = profile.get("arxiv", {})
        hf_cfg = profile.get("huggingface", {})
        lookback_days = int(arxiv_cfg.get("lookback_days", 21))
        hf_lookback = int(hf_cfg.get("lookback_days", 21))
        cutoff = datetime.combine(today - timedelta(days=lookback_days), datetime.min.time(), tzinfo=TZ)

        print(f"[{now_bj().strftime('%H:%M:%S')}] 开始采集近 {lookback_days} 天 arXiv / HuggingFace / GitHub ...", flush=True)
        source_errors: list[str] = []
        arxiv_papers = fetch_arxiv_papers(arxiv_cfg, cutoff=cutoff, errors=source_errors)
        hf_papers = fetch_hf_daily_papers(hf_cfg, target_day=today, errors=source_errors)
        all_papers = merge_papers(arxiv_papers, hf_papers)
        all_repos = fetch_github_repos(profile.get("github", {}), config=config, target_day=today, errors=source_errors)

        if not all_papers and not all_repos and source_errors:
            err_summary = (
                "所有数据源均采集失败，已中止本次推送（未写入已发标记，也未覆盖 latest.json）：\n- "
                + "\n- ".join(source_errors[:6])
            )
            append_run_log(data_dir, f"FAIL ({today}): {' | '.join(source_errors[:4])}")
            raise RadarError(err_summary)

        scoring_cfg = profile.get("scoring", {})
        out_cfg = profile.get("output", {})
        dedup_keep_days = max(int(out_cfg.get("dedup_keep_days", 90)), lookback_days * 2, hf_lookback * 2)

        scored_papers = []
        for p in all_papers:
            if f"paper:{p['id']}" in seen:
                continue
            sc, matched = score_paper_rule(p, scoring_cfg, target_day=today)
            if sc <= 0:
                continue
            p["rule_score"] = sc
            p["matched_keywords"] = matched
            scored_papers.append(p)
        scored_papers.sort(key=lambda x: (-x["rule_score"], -x.get("hf_upvotes", 0), x["id"]))

        scored_repos = []
        for r in all_repos:
            if f"repo:{r['id']}" in seen:
                continue
            sc, matched = score_repo_rule(r, scoring_cfg)
            if sc <= 0:
                continue
            r["rule_score"] = sc
            r["matched_keywords"] = matched
            scored_repos.append(r)
        scored_repos.sort(key=lambda x: (-x["rule_score"], -x.get("stars", 0), x["id"]))

        paper_cands = scored_papers[:int(out_cfg.get("paper_candidates_for_llm", 28))]
        repo_cands = scored_repos[:int(out_cfg.get("repo_candidates_for_llm", 16))]

        print(
            f"[{now_bj().strftime('%H:%M:%S')}] 抓取完成：arXiv {len(arxiv_papers)} + HF {len(hf_papers)} "
            f"(合并 {len(all_papers)} → 候选 {len(paper_cands)}) | GitHub {len(all_repos)} → 候选 {len(repo_cands)}",
            flush=True,
        )

        selected_papers, selected_repos, overview = rerank_with_llm(paper_cands, repo_cands, profile, llm_cfg)
        indexed = assign_indices(selected_papers, selected_repos)

        stats = {
            "raw_arxiv": len(arxiv_papers),
            "raw_hf": len(hf_papers),
            "raw_papers": len(all_papers),
            "raw_repos": len(all_repos),
            "paper_candidates": len(paper_cands),
            "repo_candidates": len(repo_cands),
            "selected_papers": len(selected_papers),
            "selected_repos": len(selected_repos),
        }
        fmt = clean(wecom_cfg.get("text_format") or "wechat").lower()
        messages = render_radar_messages(today, selected_papers, selected_repos, overview, stats, fmt=fmt)

        radar_record = {
            "date": today.isoformat(),
            "generated_at": now_bj().isoformat(),
            "overview": overview,
            "stats": stats,
            "items": indexed,
        }
        write_json(data_dir / f"radar-{today.isoformat()}.json", radar_record)
        write_json(data_dir / "latest.json", radar_record)

        if args.export_dir is not None:
            exp = args.export_dir.expanduser().resolve()
            exp.mkdir(parents=True, exist_ok=True)
            (exp / "radar.txt").write_text("\n\n".join(messages) + "\n", encoding="utf-8")
            (exp / "latest.json").write_text(
                json.dumps(radar_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"雷达已导出至目录：{exp}")

        if args.dry_run:
            for i, msg in enumerate(messages, start=1):
                print(f"========== 雷达消息预览 ({i}/{len(messages)}, {fmt}, {len(msg.encode('utf-8'))} bytes) ==========")
                print(msg)
            return

        if args.export_only:
            if not args.ignore_seen:
                for item in indexed:
                    seen[f"{item['kind']}:{item['id']}"] = today.isoformat()
                save_seen(data_dir, seen, keep_days=dedup_keep_days)
            print(f"{today} 的 AI Infra 雷达仅完成本地导出（精选 {len(indexed)} 项）。")
            return

        if already_sent:
            print(f"{today} 的 AI Infra 雷达已发送，本次仅完成本地导出（如需重推请加 --force）。")
            return

        sent_channels = []
        if wecom_webhook:
            for msg in messages:
                send_wecom(wecom_webhook, msg, fmt=fmt)
            sent_channels.append(f"企业微信({len(messages)}条)")
        if feishu_webhook:
            feishu_msgs = render_radar_messages(
                today, selected_papers, selected_repos, overview, stats, fmt="feishu"
            )
            for fmsg in feishu_msgs:
                send_feishu(feishu_webhook, fmsg)
            sent_channels.append(f"飞书({len(feishu_msgs)}条)")

        if not sent_channels:
            raise RadarError(
                "未配置任何推送通道（wecom.webhook_url 或 feishu.webhook_url）。"
                "如需仅本地预览/导出，请使用 --dry-run 或 --export-dir ... --export-only。"
            )

        # Mark delivered items as seen so future days won't repeat them.
        if not args.ignore_seen:
            for item in indexed:
                seen[f"{item['kind']}:{item['id']}"] = today.isoformat()
            save_seen(data_dir, seen, keep_days=dedup_keep_days)

        write_private(sent_marker, now_bj().isoformat() + "\n")
        ok_msg = f"{today} 的 AI Infra 雷达已推送至 {' + '.join(sent_channels)}（精选 {len(indexed)} 项）。"
        append_run_log(data_dir, f"OK {ok_msg}")
        print(ok_msg)


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="AI Infra（预训练/后训练优化）每日 arXiv + GitHub 雷达。")
    parser.add_argument("--config", type=Path, default=base_dir / "config.json", help="配置文件路径（默认 config.json）")
    parser.add_argument("--profile", type=Path, default=base_dir / "profile.json", help="研究画像配置路径（默认 profile.json）")
    parser.add_argument("--date", type=date.fromisoformat, metavar="YYYY-MM-DD", help="指定日期，默认今天（北京时间）")
    parser.add_argument("--dry-run", action="store_true", help="抓取并预览输出，不推送也不写入已读记录")
    parser.add_argument("--force", action="store_true", help="忽略今日已发标记强制重发")
    parser.add_argument("--ignore-seen", action="store_true", help="忽略 90 天历史去重记录（适合调试）")
    parser.add_argument("--no-llm", action="store_true", help="禁用 LLM 重排，仅按规则评分输出")
    parser.add_argument("--export-dir", type=Path, metavar="DIR", help="额外导出 radar.txt 和 latest.json 到指定目录")
    parser.add_argument("--export-only", action="store_true", help="配合 --export-dir 使用，仅导出不推送 Webhook")
    parser.add_argument("--test-webhook", action="store_true", help="向已配置的企微/飞书机器人发送测试消息")
    parser.add_argument("--test-wecom", action="store_true", help="--test-webhook 的兼容别名")
    args = parser.parse_args()

    if args.export_only and args.export_dir is None:
        parser.error("使用 --export-only 时请同时指定 --export-dir")

    if os.name != "nt":
        os.umask(0o077)
    try:
        run(args)
    except KeyboardInterrupt:
        print("任务已取消。", file=sys.stderr)
        return 130
    except (RadarError, OSError) as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
