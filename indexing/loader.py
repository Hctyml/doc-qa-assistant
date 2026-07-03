"""
内容抓取层：多模态文档 → 统一 Markdown 文本

数据源：
- llms.txt: LangChain 官方文档索引 → 逐页下载 Markdown
- GitHub API: Issues/Discussions → JSON → 结构化文本
- nbconvert: Jupyter Notebook (.ipynb) → Markdown
- MarkItDown: PDF/Word/图片/音频 → Markdown
"""
import requests
import tempfile
import subprocess
import os
import json
from pathlib import Path
from typing import Iterator, Optional
from dataclasses import dataclass, field


@dataclass
class Document:
    """统一文档表示"""
    content: str                    # Markdown 纯文本
    source: str                     # "langchain-docs" | "github-issue" | "notebook" | "upload"
    heading_path: str = ""          # 例如 "How-to Guides > Custom Tools"
    url: str = ""                   # 原始来源 URL


class LLMsLoader:
    """抓取 LangChain OSS Python 框架文档（通过 sitemap.xml + Mintlify .md 端点）"""

    SITEMAP_URL = "https://docs.langchain.com/sitemap.xml"
    OSS_PYTHON_PREFIX = "https://docs.langchain.com/oss/python/"

    # 不需要索引的分类（贡献指南、发布说明）
    SKIP_PREFIXES = [
        "contributing/",
        "releases/",
    ]

    def fetch_page_list(self) -> list[tuple[str, str]]:
        """解析 sitemap.xml，返回 OSS Python 文档页面列表

        如果 sitemap 拉取或解析失败，自动降级到 legacy llms.txt 方式。

        Returns:
            [(url_without_md, heading_path), ...]  如 (".../langchain/agents", "langchain > agents")
        """
        import xml.etree.ElementTree as ET
        try:
            resp = requests.get(self.SITEMAP_URL, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as e:
            print(f"  [WARN] sitemap.xml 拉取失败 ({e})，降级到 llms.txt")
            return self._fallback_llms_txt()

        ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}

        pages = []
        for url_elem in root.findall(".//ns:url/ns:loc", ns):
            url = url_elem.text
            if not url.startswith(self.OSS_PYTHON_PREFIX):
                continue
            # 提取相对路径: 去掉 "https://docs.langchain.com/oss/python/"
            rel_path = url[len(self.OSS_PYTHON_PREFIX):]
            if not rel_path:
                continue
            # 跳过不需要的分类
            if any(rel_path.startswith(p) for p in self.SKIP_PREFIXES):
                continue
            # 路径作为 heading_path: "langchain/agents" → "langchain > agents"
            heading_path = rel_path.replace("/", " > ")
            pages.append((url, heading_path))

        if not pages:
            print("  [WARN] sitemap.xml 中无 OSS Python 页面，降级到 llms.txt")
            return self._fallback_llms_txt()

        return pages

    def _fallback_llms_txt(self) -> list[tuple[str, str]]:
        """降级方案：从 llms.txt 提取 OSS Python 页面列表"""
        legacy_urls = self.fetch_page_list_legacy()
        pages = []
        for url in legacy_urls:
            if self.OSS_PYTHON_PREFIX in url:
                rel_path = url.split(self.OSS_PYTHON_PREFIX, 1)[-1]
                if rel_path:
                    heading_path = rel_path.replace("/", " > ")
                    clean_url = url[:-3] if url.endswith(".md") else url
                    pages.append((clean_url, heading_path))
        return pages

    def fetch_page(self, url: str) -> str:
        """下载单个文档页面（Mintlify 支持 .md 后缀直接返回 Markdown）"""
        md_url = url + ".md"
        resp = requests.get(md_url, timeout=30)
        resp.raise_for_status()
        return resp.text

    def fetch_page_list_legacy(self) -> list[str]:
        """[旧版] 通过 llms.txt 路由表抓取（保留作为备用，仅抓 LangSmith 平台文档）"""
        import re
        resp = requests.get("https://docs.langchain.com/llms.txt", timeout=30)
        resp.raise_for_status()
        urls = []
        md_link = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
        for line in resp.text.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = md_link.search(line)
            if match:
                url = match.group(2)
                if url.startswith("http"):
                    urls.append(url)
                else:
                    urls.append(f"https://docs.langchain.com/{url.lstrip('/')}")
            elif line.startswith("http") and (line.endswith(".md") or "/" in line):
                urls.append(line)
        return urls

    def load_all(self, max_pages: int = 0) -> list[Document]:
        """加载 OSS Python 框架文档
        Args:
            max_pages: 最大页数限制，0 = 全量（约 170 页）
        """
        pages = self.fetch_page_list()
        if max_pages > 0:
            pages = pages[:max_pages]

        docs = []
        for url, heading_path in pages:
            try:
                content = self.fetch_page(url)
                docs.append(Document(
                    content=content,
                    source="langchain-docs",
                    url=url,  # 去掉 .md 后缀，存干净的 URL
                    heading_path=heading_path,
                ))
            except Exception as e:
                print(f"  [WARN] Skip: {url} ({e})")
        return docs


class GitHubLoader:
    """通过 GitHub REST API 抓取 Issues 和 Discussions"""

    API_BASE = "https://api.github.com"
    REPO = "langchain-ai/langchain"

    def __init__(self, token: str = ""):
        self.headers = {"Accept": "application/vnd.github+json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def fetch_issues(self, state: str = "all", per_page: int = 30, max_items: int = 50) -> list[Document]:
        """抓取 Issues（含正文 + 前几条评论）"""
        docs = []
        page = 1
        while len(docs) < max_items:
            url = f"{self.API_BASE}/repos/{self.REPO}/issues"
            params = {"state": state, "per_page": per_page, "page": page, "sort": "reactions"}
            resp = requests.get(url, headers=self.headers, params=params, timeout=30)
            resp.raise_for_status()
            items = resp.json()
            if not items:
                break

            for issue in items:
                if len(docs) >= max_items:
                    break
                # 跳过 PR（GitHub API 把 PR 也当 issue 返回）
                if "pull_request" in issue:
                    continue

                body = f"# {issue['title']}\n\n"
                body += f"**作者**: {issue['user']['login']} | **标签**: "
                body += ", ".join(lbl['name'] for lbl in issue.get('labels', []))
                body += f"\n\n{issue.get('body', '')}\n"

                # 抓前 3 条评论
                if issue.get('comments', 0) > 0:
                    comments_url = issue['comments_url']
                    try:
                        cmt_resp = requests.get(comments_url, headers=self.headers, timeout=15)
                        cmt_resp.raise_for_status()
                        for cmt in cmt_resp.json()[:3]:
                            body += f"\n---\n**评论: {cmt['user']['login']}**\n{cmt.get('body', '')}"
                    except Exception:
                        pass

                docs.append(Document(
                    content=body,
                    source="github-issue",
                    heading_path=f"Issue #{issue['number']}",
                    url=issue['html_url']
                ))
            page += 1

        return docs


class NotebookLoader:
    """Jupyter Notebook → Markdown（用 nbconvert）"""

    def load(self, filepath: str) -> str:
        """转换单个 .ipynb 文件"""
        result = subprocess.run(
            ["jupyter", "nbconvert", "--to", "markdown", "--stdout", filepath],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            raise RuntimeError(f"nbconvert 失败: {result.stderr}")
        return result.stdout


class MultiModalLoader:
    """PDF/Word/图片/音频 → Markdown（用 MarkItDown）"""

    def __init__(self):
        self._md = None

    @property
    def md(self):
        if self._md is None:
            from markitdown import MarkItDown
            self._md = MarkItDown()
        return self._md

    def load(self, filepath: str) -> str:
        """自动识别文件类型，转为 Markdown 文本"""
        result = self.md.convert(filepath)
        return result.text_content


# ── 本地缓存：避免每次重建索引都重新抓取远程数据 ──

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


def _ensure_cache_dir():
    """确保缓存目录存在"""
    os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    """获取缓存文件路径"""
    return os.path.join(CACHE_DIR, f"{name}.json")


def _load_cache(name: str) -> Optional[list[dict]]:
    """从缓存读取文档列表，不存在返回 None"""
    path = _cache_path(name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _save_cache(name: str, docs: list[Document]):
    """将文档列表写入缓存"""
    _ensure_cache_dir()
    path = _cache_path(name)
    data = [{"content": d.content, "source": d.source,
             "heading_path": d.heading_path, "url": d.url} for d in docs]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _docs_from_cache(data: list[dict]) -> list[Document]:
    """将缓存 dict 列表还原为 Document 列表"""
    return [Document(**item) for item in data]


def load_documents(
    llms_max_pages: int = 0,
    github_max_issues: int = 50,
    github_token: str = "",
    notebook_paths: list[str] = None,
    extra_files: list[str] = None,
    include_source: bool = False,
    refresh: bool = False,
) -> list[Document]:
    """加载所有来源文档
    Args:
        llms_max_pages: LangChain 官方文档最大页数（0=全量）
        github_max_issues: GitHub Issues 最大条数
        github_token: GitHub Token（可选，提额度用）
        notebook_paths: .ipynb 文件路径列表
        extra_files: 其他文件路径列表（PDF/Word/图片/音频，通过 MarkItDown 转）
        include_source: 是否索引源码 API docstring
        refresh: 跳过本地缓存，强制从远程重新抓取
    Returns:
        统一 Document 列表
    """
    all_docs = []

    # 1. LangChain docs（优先读缓存）
    print("[FETCH] LangChain docs (sitemap.xml)...")
    cache_key = f"langchain_docs_{llms_max_pages}"
    if not refresh:
        cached = _load_cache(cache_key)
        if cached:
            all_docs.extend(_docs_from_cache(cached))
            print(f"  [OK] {len(cached)} pages (from cache)")

    if not all_docs or refresh:  # 无缓存或强制刷新
        try:
            llms = LLMsLoader()
            docs = llms.load_all(max_pages=llms_max_pages)
            all_docs.extend(docs)
            _save_cache(cache_key, docs)
            print(f"  [OK] {len(docs)} pages (fetched)")
        except Exception as e:
            print(f"  [FAIL] LangChain docs: {e}")

    # 2. GitHub Issues（优先读缓存）
    print("[FETCH] GitHub Issues...")
    cache_key = f"github_issues_{github_max_issues}"
    if not refresh:
        cached = _load_cache(cache_key)
        if cached is not None:
            issue_docs = _docs_from_cache(cached)
            all_docs.extend(issue_docs)
            print(f"  [OK] {len(issue_docs)} issues (from cache)")

    if (refresh or _load_cache(cache_key) is None):  # 无缓存或强制刷新
        try:
            gh = GitHubLoader(token=github_token)
            docs = gh.fetch_issues(max_items=github_max_issues)
            all_docs.extend(docs)
            _save_cache(cache_key, docs)
            print(f"  [OK] {len(docs)} issues (fetched)")
        except Exception as e:
            print(f"  [FAIL] GitHub Issues: {e}")

    # 3. Jupyter Notebook
    if notebook_paths:
        print("[FETCH] Jupyter Notebooks...")
        nb = NotebookLoader()
        for fp in notebook_paths:
            try:
                content = nb.load(fp)
                fname = os.path.basename(fp)
                all_docs.append(Document(content=content, source="notebook", heading_path=fname, url=fp))
                print(f"  [OK] {fname}")
            except Exception as e:
                print(f"  [WARN] {fp}: {e}")

    # 4. Extra files (MarkItDown)
    if extra_files:
        print("[FETCH] Extra files (MarkItDown)...")
        mm = MultiModalLoader()
        for fp in extra_files:
            try:
                content = mm.load(fp)
                fname = os.path.basename(fp)
                all_docs.append(Document(content=content, source="upload", heading_path=fname, url=fp))
                print(f"  [OK] {fname}")
            except Exception as e:
                print(f"  [WARN] {fp}: {e}")

    # 5. Source code API docs (langchain-core + langchain-openai)
    if include_source:
        print("[FETCH] Source code API docs...")
        try:
            from .source_loader import SourceLoader
            loader = SourceLoader()
            docs = loader.load()
            all_docs.extend(docs)
            print(f"  [OK] {len(docs)} API docs from source code")
        except Exception as e:
            print(f"  [FAIL] Source code: {e}")

    return all_docs
