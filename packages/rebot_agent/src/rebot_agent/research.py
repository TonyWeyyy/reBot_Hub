"""Task-scoped public research. Never sends Hub cookies, credentials, or LAN requests."""
from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import socket
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit

import httpx

from rebot_contracts import get_assets_root

_BLOCKED_HOST_SUFFIXES = (".local", ".lan", ".internal", ".localhost", ".home.arpa")
_FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")
_PRIVATE_NETS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_USER_AGENT = "ReBotHub-Research/1.0 (+https://github.com/TonyWeyyy/reBot_Hub)"


def _config_path() -> Path:
    return get_assets_root() / "hub_agent" / "research_config.json"


def _load_config() -> dict[str, str]:
    path = _config_path()
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
    return {
        "search_url": str(os.getenv("REBOT_SEARCH_URL") or data.get("search_url") or "").strip(),
        "tavily_api_key": str(os.getenv("TAVILY_API_KEY") or data.get("tavily_api_key") or "").strip(),
        "brave_api_key": str(os.getenv("BRAVE_API_KEY") or data.get("brave_api_key") or "").strip(),
    }


def get_research_config() -> dict[str, Any]:
    cfg = _load_config()
    return {
        "search_url": cfg["search_url"],
        "has_tavily_key": bool(cfg["tavily_api_key"]),
        "has_brave_key": bool(cfg["brave_api_key"]),
        "fallback_engines": ["arxiv", "github", "duckduckgo"],
    }


def save_research_config(
    *,
    search_url: str | None = None,
    tavily_api_key: str | None = None,
    brave_api_key: str | None = None,
) -> dict[str, Any]:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    current: dict[str, str] = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                current = {str(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError):
            current = {}
    if search_url is not None:
        cleaned = search_url.strip()
        if cleaned:
            _validate_public_url(cleaned)
        current["search_url"] = cleaned
    if tavily_api_key is not None:
        current["tavily_api_key"] = tavily_api_key.strip()
    if brave_api_key is not None:
        current["brave_api_key"] = brave_api_key.strip()
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return {"ok": True, **get_research_config()}


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _is_blocked_ip(ip_str: str, *, allow_fake_ip: bool) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip in _FAKE_IP_NET:
        return not allow_fake_ip
    if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return True
    return any(ip in net for net in _PRIVATE_NETS)


def _validate_public_url(url: str) -> tuple[str, str]:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.port not in (None, 443) or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("仅支持公开 HTTPS 资料")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ValueError("不能访问本地或内网地址")
    is_lit = _is_ip_literal(host)
    if is_lit and _is_blocked_ip(host, allow_fake_ip=False):
        raise ValueError("不能访问本地或内网地址")
    addresses = [r[4][0] for r in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    if not addresses:
        raise ValueError("无法解析域名地址")
    # Allow TUN Fake-IP (198.18.0.0/15) only when resolving a domain name, never a bare IP URL.
    if any(_is_blocked_ip(ip, allow_fake_ip=not is_lit) for ip in addresses):
        raise ValueError("不能访问本地或内网地址")
    return host, addresses[0]


def _research_proxy() -> str | None:
    raw = os.getenv("REBOT_RESEARCH_PROXY", "").strip()
    if not raw:
        return None
    p = urlsplit(raw)
    if p.scheme in ("http", "socks5", "socks5h") and p.hostname in ("127.0.0.1", "localhost", "::1"):
        return raw
    return None


def fetch_public(url: str, *, max_bytes: int = 900_000, timeout: float = 8.0, _hops: int = 0) -> str:
    host, first_ip = _validate_public_url(url)
    proxy = _research_proxy()
    headers = {"Host": host, "Accept-Encoding": "identity", "User-Agent": _USER_AGENT}
    if proxy:
        client_kwargs: dict[str, Any] = {"trust_env": False, "timeout": timeout, "follow_redirects": False, "proxy": proxy}
        target: Any = url
        extensions: dict[str, Any] = {}
        headers.pop("Host", None)
    else:
        client_kwargs = {"trust_env": False, "timeout": timeout, "follow_redirects": False}
        target = httpx.URL(url).copy_with(host=first_ip)
        extensions = {"sni_hostname": host}
    with httpx.Client(**client_kwargs) as client:
        with client.stream("GET", target, headers=headers, extensions=extensions) as response:
            if response.status_code in (301, 302, 303, 307, 308) and _hops < 2:
                loc = response.headers.get("location", "").strip()
                if loc:
                    next_url = urljoin(url, loc)
                    return fetch_public(next_url, max_bytes=max_bytes, timeout=timeout, _hops=_hops + 1)
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_bytes():
                data.extend(chunk)
                if len(data) >= max_bytes:
                    break
            return data.decode("utf-8", errors="replace")


def _strip_html(raw: str, limit: int = 1700) -> str:
    text = re.sub(r"<(script|style|noscript)\b.*?</\1>", " ", raw, flags=re.S | re.I)
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())
    return text[:limit]


def _search_searxng(endpoint: str, query: str) -> list[dict[str, str]]:
    url = endpoint.rstrip("/") + ("&" if "?" in endpoint else "?") + urlencode({"format": "json", "q": query[:240]})
    payload = json.loads(fetch_public(url, max_bytes=400_000))
    rows = []
    for item in payload.get("results", [])[:5]:
        u = str(item.get("url") or "")
        if not u.startswith("https://"):
            continue
        rows.append({
            "source": u,
            "title": str(item.get("title") or u),
            "content": str(item.get("content") or "")[:1200],
            "provider": "searxng",
        })
    return rows


def _search_tavily(api_key: str, query: str) -> list[dict[str, str]]:
    proxy = _research_proxy()
    kwargs: dict[str, Any] = {"trust_env": False, "timeout": 10.0}
    if proxy:
        kwargs["proxy"] = proxy
    with httpx.Client(**kwargs) as client:
        resp = client.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query[:240], "max_results": 4, "include_answer": False},
        )
        resp.raise_for_status()
        payload = resp.json()
    return [
        {
            "source": str(item.get("url") or ""),
            "title": str(item.get("title") or ""),
            "content": str(item.get("content") or "")[:1500],
            "provider": "tavily",
        }
        for item in payload.get("results", [])[:4]
        if str(item.get("url") or "").startswith("https://")
    ]


def _search_brave(api_key: str, query: str) -> list[dict[str, str]]:
    proxy = _research_proxy()
    kwargs: dict[str, Any] = {"trust_env": False, "timeout": 10.0}
    if proxy:
        kwargs["proxy"] = proxy
    with httpx.Client(**kwargs) as client:
        resp = client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query[:240], "count": 4},
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        )
        resp.raise_for_status()
        payload = resp.json()
    return [
        {
            "source": str(item.get("url") or ""),
            "title": str(item.get("title") or ""),
            "content": str(item.get("description") or "")[:1500],
            "provider": "brave",
        }
        for item in payload.get("web", {}).get("results", [])[:4]
        if str(item.get("url") or "").startswith("https://")
    ]


def _search_arxiv(query: str, max_results: int = 3) -> list[dict[str, str]]:
    clean_q = re.sub(r"[^\w\s+-]", " ", query).strip()[:160]
    if not clean_q:
        return []
    url = "https://export.arxiv.org/api/query?" + urlencode(
        {"search_query": f"all:{clean_q}", "start": 0, "max_results": max_results}
    )
    xml_text = fetch_public(url, max_bytes=350_000, timeout=8.0)
    root = ET.fromstring(xml_text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    rows = []
    for entry in root.findall("a:entry", ns)[:max_results]:
        link = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        if link.startswith("http://"):
            link = "https://" + link[len("http://"):]
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", default="", namespaces=ns) or "").split())[:1200]
        pub = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
        if link and title:
            rows.append({
                "source": link,
                "title": f"[arXiv {pub}] {title}" if pub else f"[arXiv] {title}",
                "content": summary,
                "provider": "arxiv",
            })
    return rows


def _search_github(query: str, max_results: int = 3) -> list[dict[str, str]]:
    clean_q = re.sub(r"\s+", " ", query).strip()[:140]
    if not clean_q:
        return []
    url = "https://api.github.com/search/repositories?" + urlencode(
        {"q": clean_q, "per_page": max_results, "sort": "stars"}
    )
    raw = fetch_public(url, max_bytes=350_000, timeout=8.0)
    data = json.loads(raw)
    rows = []
    for item in data.get("items", [])[:max_results]:
        html_url = str(item.get("html_url") or "")
        if not html_url.startswith("https://"):
            continue
        desc = str(item.get("description") or "")
        stars = item.get("stargazers_count", 0)
        lang = item.get("language") or "未知"
        rows.append({
            "source": html_url,
            "title": f"[GitHub ★{stars}] {item.get('full_name')}",
            "content": f"语言: {lang} · 星标: {stars} · {desc}"[:1200],
            "provider": "github",
        })
    return rows


def _search_duckduckgo(query: str, max_results: int = 4) -> list[dict[str, str]]:
    url = "https://html.duckduckgo.com/html/?" + urlencode({"q": query[:200]})
    body = fetch_public(url, max_bytes=450_000, timeout=8.0)
    # Do not bypass CAPTCHAs or bot challenges.
    if re.search(r"(anomaly-modal|captcha|verify you are human)", body, re.I):
        raise ValueError("搜索引擎触发人机验证，已跳过该源")
    matches = re.findall(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        body,
        flags=re.S | re.I,
    )
    snippets = re.findall(
        r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>',
        body,
        flags=re.S | re.I,
    )
    rows = []
    for idx, (href, raw_title) in enumerate(matches[:max_results]):
        target = html.unescape(href)
        if target.startswith("//duckduckgo.com/l/?") or "duckduckgo.com/l/?" in target:
            qs = parse_qs(urlsplit(target).query)
            target = unquote(qs.get("uddg", [""])[0])
        if not target.startswith("https://"):
            continue
        title = _strip_html(raw_title, limit=180)
        snip = _strip_html(snippets[idx], limit=800) if idx < len(snippets) else ""
        rows.append({"source": target, "title": title, "content": snip, "provider": "duckduckgo"})
    return rows


def search(query: str, sources: list[str] | None = None) -> list[dict[str, str]]:
    """Search public technical references via configured engine or zero-key fallbacks."""
    urls = re.findall(r'https://[^\s<>"，。]+', query)
    if urls:
        rows = []
        for u in urls[:4]:
            try:
                text = _strip_html(fetch_public(u))
                rows.append({"source": u, "title": u, "content": text, "provider": "direct_url"})
            except (httpx.HTTPError, ValueError, OSError):
                continue
        if rows:
            return rows
        raise ValueError("无法读取给定的公开 HTTPS 链接")

    cfg = _load_config()
    errors: list[str] = []
    rows: list[dict[str, str]] = []

    if cfg["search_url"]:
        try:
            rows = _search_searxng(cfg["search_url"], query)
        except (httpx.HTTPError, ValueError, OSError, KeyError) as exc:
            errors.append(f"SearXNG: {exc}")
    if not rows and cfg["tavily_api_key"]:
        try:
            rows = _search_tavily(cfg["tavily_api_key"], query)
        except (httpx.HTTPError, ValueError, OSError, KeyError) as exc:
            errors.append(f"Tavily: {exc}")
    if not rows and cfg["brave_api_key"]:
        try:
            rows = _search_brave(cfg["brave_api_key"], query)
        except (httpx.HTTPError, ValueError, OSError, KeyError) as exc:
            errors.append(f"Brave: {exc}")

    if rows:
        # Enrich top configured search hits if snippet is sparse.
        enriched = []
        for r in rows[:4]:
            if len(r["content"]) < 80:
                try:
                    r = {**r, "content": _strip_html(fetch_public(r["source"]), limit=1500)}
                except (httpx.HTTPError, ValueError, OSError):
                    pass
            enriched.append(r)
        return enriched

    # Zero-key built-in technical fallback chain (arXiv + GitHub + DuckDuckGo).
    want = {s.lower() for s in (sources or [])}
    low_q = query.lower()
    use_arxiv = (not want or "arxiv" in want) and (
        bool(want) or bool(re.search(r"论文|paper|arxiv|算法|原理|检测|标定|控制|视觉|模型|robot|slam|grasp|impedance|kinematic", low_q))
    )
    use_github = (not want or "github" in want) and (
        bool(want) or bool(re.search(r"开源|仓库|库|代码|实现|github|python|sdk|framework|yolo|mujoco|ros", low_q))
    )
    use_ddg = not want or "web" in want or "duckduckgo" in want

    # Build concise ASCII/mixed fallback query hints cleanly.
    if use_ddg:
        try:
            rows.extend(_search_duckduckgo(query, max_results=3))
        except (httpx.HTTPError, ValueError, OSError) as exc:
            errors.append(f"DuckDuckGo: {exc}")
    if use_arxiv or (not rows and not want):
        try:
            rows.extend(_search_arxiv(query, max_results=3))
        except (httpx.HTTPError, ValueError, OSError, ET.ParseError) as exc:
            errors.append(f"arXiv: {exc}")
    if use_github or (not rows and not want):
        try:
            rows.extend(_search_github(query, max_results=3))
        except (httpx.HTTPError, ValueError, OSError, json.JSONDecodeError) as exc:
            errors.append(f"GitHub: {exc}")

    # Deduplicate by source URL preserving order.
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for r in rows:
        src = r["source"]
        if src and src not in seen:
            seen.add(src)
            deduped.append(r)

    if not deduped:
        detail = "；".join(errors) if errors else "无匹配结果"
        raise ValueError(f"未能获取到可验证的公开资料（{detail}）。可在设置中配置 REBOT_SEARCH_URL / Tavily / Brave，或直接提供公开 HTTPS 链接。")
    return deduped[:6]
