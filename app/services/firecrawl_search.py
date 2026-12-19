from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from app.config import Settings


@dataclass
class FirecrawlDocument:
    url: str
    title: str
    text: str


class FirecrawlSearchService:
    def __init__(
        self,
        *,
        enabled: bool,
        api_key: str | None,
        base_url: str,
        top_k: int,
        max_chars_per_result: int,
        allowed_domains: list[str] | None = None,
        timeout: int = 20,
    ) -> None:
        self.enabled = enabled
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.top_k = max(1, int(top_k))
        self.max_chars_per_result = max(200, int(max_chars_per_result))
        self.allowed_domains = [d.strip().lower() for d in (allowed_domains or []) if d.strip()]
        self.timeout = timeout

    @property
    def is_available(self) -> bool:
        return self.enabled and bool(self.api_key)

    def _domain_allowed(self, url: str) -> bool:
        if not self.allowed_domains:
            return True
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if not host:
            return False
        return any(host == domain or host.endswith(f".{domain}") for domain in self.allowed_domains)

    def search(self, query: str, *, top_k: int | None = None) -> list[FirecrawlDocument]:
        if not self.is_available:
            return []
        q = query.strip()
        if not q:
            return []

        limit = max(1, min(int(top_k or self.top_k), 10))
        payload = {
            "query": q,
            "limit": limit,
            "scrapeOptions": {
                "formats": ["markdown"],
                "onlyMainContent": True,
            },
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/v1/search",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Firecrawl HTTP {exc.code}: {message}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Firecrawl request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError("Firecrawl request timed out.") from exc

        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError("Firecrawl response was not valid JSON.") from exc

        records = body.get("data")
        if not isinstance(records, list):
            raise RuntimeError("Firecrawl response missing data list.")

        docs: list[FirecrawlDocument] = []
        for item in records:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", "")).strip()
            if not url or not self._domain_allowed(url):
                continue
            title = str(item.get("title", "")).strip()
            text = (
                str(item.get("markdown", "")).strip()
                or str(item.get("content", "")).strip()
                or str(item.get("description", "")).strip()
            )
            if not text:
                continue
            docs.append(
                FirecrawlDocument(
                    url=url,
                    title=title,
                    text=text[: self.max_chars_per_result],
                )
            )

        return docs


def build_firecrawl_search(settings: Settings) -> FirecrawlSearchService:
    return FirecrawlSearchService(
        enabled=settings.firecrawl_enabled,
        api_key=settings.firecrawl_api_key,
        base_url=settings.firecrawl_base_url,
        top_k=settings.firecrawl_top_k,
        max_chars_per_result=settings.firecrawl_max_chars_per_result,
        allowed_domains=settings.firecrawl_allowed_domains,
    )

