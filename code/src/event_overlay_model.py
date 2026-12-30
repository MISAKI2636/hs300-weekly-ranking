from __future__ import annotations

import argparse
import csv
import html
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import pandas as pd


DEFAULT_OUTPUT_PATH = Path("data/market_event_overlay.csv")
DEFAULT_SOURCE_LIST = Path("data/event_text_sources.txt")
DEFAULT_LOOKBACK_HOURS = 36
USER_AGENT = "Mozilla/5.0 event-overlay-model/1.0"


@dataclass
class TextItem:
    title: str
    content: str = ""
    source: str = ""
    url: str = ""
    published_at: pd.Timestamp | None = None

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}".strip()


@dataclass
class EventScore:
    global_external_risk: float
    us_tech_risk: float
    healthcare_boost: float
    tech_penalty: float
    reason: str
    source_count: int


KEYWORDS = {
    "negative": {
        "暴跌": 2.0,
        "大跌": 1.5,
        "跳水": 1.4,
        "重挫": 1.6,
        "杀跌": 1.4,
        "回调": 0.7,
        "下挫": 1.2,
        "恐慌": 1.6,
        "避险": 1.0,
        "砍头": 1.8,
        "利空": 1.5,
        "风险": 0.8,
        "抛售": 1.5,
        "selloff": 1.5,
        "plunge": 1.6,
        "slump": 1.4,
        "risk-off": 1.5,
    },
    "positive": {
        "利好": 1.5,
        "政策支持": 1.8,
        "支持": 0.8,
        "获批": 1.2,
        "突破": 1.0,
        "大涨": 1.4,
        "上涨": 0.8,
        "反弹": 0.8,
        "修复": 0.7,
        "景气": 0.8,
        "超预期": 1.2,
        "benefit": 1.0,
        "boost": 1.0,
        "approval": 1.0,
    },
    "us_market": {
        "美股": 1.4,
        "美国股市": 1.4,
        "纳指": 1.6,
        "纳斯达克": 1.8,
        "标普": 1.0,
        "道指": 0.9,
        "隔夜": 0.8,
        "外盘": 1.2,
        "Nasdaq": 1.8,
        "S&P": 1.0,
        "Wall Street": 1.0,
    },
    "tech": {
        "科技": 1.0,
        "AI": 1.0,
        "人工智能": 1.0,
        "芯片": 1.4,
        "半导体": 1.5,
        "算力": 1.1,
        "通信": 0.8,
        "电子": 0.8,
        "软件": 0.8,
        "英伟达": 1.6,
        "NVIDIA": 1.6,
        "苹果": 0.8,
        "微软": 0.8,
        "特斯拉": 0.8,
        "费城半导体": 1.8,
        "SOX": 1.8,
        "semiconductor": 1.5,
        "chip": 1.2,
    },
    "healthcare": {
        "医疗": 1.2,
        "医药": 1.2,
        "创新药": 1.6,
        "生物医药": 1.4,
        "医疗器械": 1.4,
        "医保": 1.0,
        "药监": 1.1,
        "药品": 0.9,
        "CXO": 1.2,
        "疫苗": 1.0,
        "中药": 1.0,
        "healthcare": 1.2,
        "pharma": 1.2,
        "biotech": 1.2,
    },
    "macro_risk": {
        "加息": 1.0,
        "降息预期降温": 1.1,
        "通胀": 0.8,
        "CPI": 0.8,
        "关税": 1.0,
        "制裁": 1.0,
        "地缘": 1.0,
        "美元走强": 0.9,
        "美债收益率": 0.9,
        "tariff": 1.0,
        "sanction": 1.0,
        "inflation": 0.8,
        "yield": 0.7,
    },
}


def now_china() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Shanghai")


def strip_html(text: str) -> str:
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_datetime(value: object) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return pd.Timestamp(parsed).tz_convert("Asia/Shanghai")
    except Exception:
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed):
            return None
        ts = pd.Timestamp(parsed)
        if ts.tzinfo is None:
            return ts.tz_localize("Asia/Shanghai")
        return ts.tz_convert("Asia/Shanghai")


def fetch_url(url: str, timeout: int = 15) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        data = response.read()
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "big5"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def parse_rss_or_html(raw: str, source: str, url: str) -> list[TextItem]:
    raw = raw.strip()
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", raw, flags=re.I | re.S)
        title = strip_html(title_match.group(1)) if title_match else url
        content = strip_html(raw)
        return [TextItem(title=title, content=content[:5000], source=source, url=url, published_at=now_china())]

    items: list[TextItem] = []
    for node in root.findall(".//item") + root.findall(".//{http://www.w3.org/2005/Atom}entry"):
        title = ""
        content = ""
        published = None
        link = url
        for child in list(node):
            tag = child.tag.split("}", 1)[-1].lower()
            if tag == "title":
                title = strip_html(child.text or "")
            elif tag in {"description", "summary", "content", "encoded"}:
                content = strip_html(child.text or "")
            elif tag in {"pubdate", "published", "updated"}:
                published = parse_datetime(child.text)
            elif tag == "link":
                link = child.attrib.get("href") or child.text or url
        if title or content:
            items.append(TextItem(title=title, content=content, source=source, url=link, published_at=published))
    return items


def read_sources(path: Path) -> list[str]:
    if not path.exists():
        return []
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def load_items_from_urls(urls: Iterable[str]) -> list[TextItem]:
    items: list[TextItem] = []
    for url in urls:
        try:
            raw = fetch_url(url)
        except (URLError, TimeoutError, OSError) as exc:
            print(f"warning: failed to fetch {url}: {exc}", file=sys.stderr)
            continue
        items.extend(parse_rss_or_html(raw, source=url, url=url))
    return items


def load_items_from_csv(path: Path) -> list[TextItem]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    title_col = next((c for c in ["title", "标题", "headline"] if c in df.columns), None)
    content_col = next((c for c in ["content", "正文", "summary", "摘要", "text"] if c in df.columns), None)
    date_col = next((c for c in ["published_at", "publish_time", "datetime", "date", "日期"] if c in df.columns), None)
    source_col = next((c for c in ["source", "来源"] if c in df.columns), None)
    url_col = next((c for c in ["url", "link"] if c in df.columns), None)
    if title_col is None and content_col is None:
        raise ValueError(f"{path} must contain title/content text columns")
    items = []
    for _, row in df.iterrows():
        items.append(
            TextItem(
                title=str(row.get(title_col, "")) if title_col else "",
                content=str(row.get(content_col, "")) if content_col else "",
                source=str(row.get(source_col, path.name)) if source_col else path.name,
                url=str(row.get(url_col, "")) if url_col else "",
                published_at=parse_datetime(row.get(date_col)) if date_col else None,
            )
        )
    return items


def load_items_from_text(path: Path) -> list[TextItem]:
    if not path.exists():
        return []
    blocks = [block.strip() for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if block.strip()]
    return [TextItem(title=block.splitlines()[0][:120], content=block, source=path.name, published_at=now_china()) for block in blocks]


def filter_recent(items: Sequence[TextItem], lookback_hours: int) -> list[TextItem]:
    cutoff = now_china() - pd.Timedelta(hours=lookback_hours)
    out = []
    for item in items:
        if item.published_at is None or item.published_at >= cutoff:
            out.append(item)
    return out


def keyword_score(text: str, group: str) -> tuple[float, list[str]]:
    score = 0.0
    hits: list[str] = []
    lower_text = text.lower()
    for keyword, weight in KEYWORDS[group].items():
        count = lower_text.count(keyword.lower())
        if count:
            score += weight * min(count, 3)
            hits.append(keyword)
    return score, hits


def squash(value: float, scale: float = 6.0) -> float:
    if value <= 0:
        return 0.0
    return float(1.0 - math.exp(-value / scale))


def score_items(items: Sequence[TextItem]) -> EventScore:
    if not items:
        return EventScore(0.0, 0.0, 0.0, 0.0, "no recent text items", 0)

    global_raw = 0.0
    us_tech_raw = 0.0
    healthcare_raw = 0.0
    tech_penalty_raw = 0.0
    reason_hits: dict[str, set[str]] = {"risk": set(), "us_tech": set(), "healthcare": set(), "tech": set()}

    for item in items:
        title_weight = 1.6
        title = item.title or ""
        body = item.content or ""
        text = f"{title} {body}"
        neg, neg_hits = keyword_score(text, "negative")
        pos, pos_hits = keyword_score(text, "positive")
        us, us_hits = keyword_score(text, "us_market")
        tech, tech_hits = keyword_score(text, "tech")
        healthcare, healthcare_hits = keyword_score(text, "healthcare")
        macro, macro_hits = keyword_score(text, "macro_risk")

        title_neg, _ = keyword_score(title, "negative")
        title_pos, _ = keyword_score(title, "positive")
        title_us, _ = keyword_score(title, "us_market")
        title_tech, _ = keyword_score(title, "tech")
        title_healthcare, _ = keyword_score(title, "healthcare")

        neg += title_weight * title_neg
        pos += title_weight * title_pos
        us += title_weight * title_us
        tech += title_weight * title_tech
        healthcare += title_weight * title_healthcare

        global_raw += max(0.0, neg * (0.6 + 0.2 * us) + macro - 0.35 * pos)
        us_tech_raw += max(0.0, neg * us * (0.5 + 0.25 * tech) + 0.4 * tech * us - 0.25 * pos)
        tech_penalty_raw += max(0.0, neg * tech * 0.7 + us * tech * 0.2 - 0.25 * pos)
        healthcare_raw += max(0.0, healthcare * (0.4 + 0.55 * pos) - 0.20 * neg)

        reason_hits["risk"].update(neg_hits + macro_hits)
        reason_hits["us_tech"].update(us_hits)
        reason_hits["healthcare"].update(healthcare_hits + pos_hits)
        reason_hits["tech"].update(tech_hits)

    reason_parts = []
    for name, hits in reason_hits.items():
        if hits:
            reason_parts.append(f"{name}:{'/'.join(sorted(hits)[:8])}")
    reason = "; ".join(reason_parts) if reason_parts else "low-signal recent text"
    return EventScore(
        global_external_risk=squash(global_raw),
        us_tech_risk=squash(us_tech_raw),
        healthcare_boost=squash(healthcare_raw),
        tech_penalty=squash(tech_penalty_raw),
        reason=reason[:500],
        source_count=len(items),
    )


def merge_overlay(output_path: Path, row: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        existing = pd.read_csv(output_path, dtype=str)
    else:
        existing = pd.DataFrame()
    new_df = pd.DataFrame([row])
    if existing.empty:
        merged = new_df
    else:
        key_cols = [col for col in ["start_date", "end_date", "date"] if col in new_df.columns and col in existing.columns]
        if key_cols:
            key = tuple(str(row[col]) for col in key_cols)
            mask = existing[key_cols].astype(str).apply(lambda r: tuple(r.tolist()) == key, axis=1)
            existing = existing.loc[~mask].copy()
        merged = pd.concat([existing, new_df], ignore_index=True)
    merged.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build data/market_event_overlay.csv from recent market text.")
    parser.add_argument("--source-url", action="append", default=[], help="RSS or web page URL. Can be repeated.")
    parser.add_argument("--source-list", type=Path, default=DEFAULT_SOURCE_LIST)
    parser.add_argument("--input-csv", type=Path, default=None, help="Local text CSV with title/content/date columns.")
    parser.add_argument("--input-text", type=Path, default=None, help="Local text file; blank lines split items.")
    parser.add_argument("--lookback-hours", type=int, default=DEFAULT_LOOKBACK_HOURS)
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--date", type=str, default=None, help="Single-day overlay date. Ignored when start/end are set.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    urls = list(args.source_url) + read_sources(args.source_list)
    items: list[TextItem] = []
    items.extend(load_items_from_urls(urls))
    if args.input_csv:
        items.extend(load_items_from_csv(args.input_csv))
    if args.input_text:
        items.extend(load_items_from_text(args.input_text))
    items = filter_recent(items, args.lookback_hours)
    score = score_items(items)

    target_date = pd.Timestamp(args.date).date() if args.date else now_china().date()
    start_date = pd.Timestamp(args.start_date).date() if args.start_date else target_date
    end_date = pd.Timestamp(args.end_date).date() if args.end_date else start_date
    row = {
        "start_date": str(start_date),
        "end_date": str(end_date),
        "global_external_risk": round(score.global_external_risk, 4),
        "us_tech_risk": round(score.us_tech_risk, 4),
        "healthcare_boost": round(score.healthcare_boost, 4),
        "tech_penalty": round(score.tech_penalty, 4),
        "source_count": score.source_count,
        "generated_at": now_china().isoformat(),
        "reason": score.reason,
    }
    print(pd.DataFrame([row]).to_string(index=False))
    if not args.dry_run:
        merge_overlay(args.output, row)
        print(f"Saved event overlay to {args.output}")


if __name__ == "__main__":
    main()
