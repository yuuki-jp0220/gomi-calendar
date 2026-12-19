import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote

import fitz
import pdfplumber
import numpy as np
from PIL import Image
import requests
from bs4 import BeautifulSoup
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/official-sources.json"
STATUS = ROOT / "data/pdf-source-status.json"
OUTPUT = ROOT / "data/imported-collection-dates.json"
ASSET_DIR = ROOT / "temp_assets"
HEADERS = {"User-Agent": "IbarakiGarbageCalendar/1.0 (official municipal calendar importer)"}
EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
MAX_ASSET_BYTES = 20 * 1024 * 1024
MAX_ASSETS_PER_PAGE = 24

# 小規模な文字分類モデル。日程の抽出自体は原文の行・表記を優先する。
TRAINING = [
    ("燃えるごみ", "可燃ごみ"), ("燃やすごみ", "可燃ごみ"), ("可燃ごみ", "可燃ごみ"),
    ("燃えないごみ", "不燃ごみ"), ("燃やさないごみ", "不燃ごみ"), ("不燃ごみ", "不燃ごみ"), ("不燃ごみ（プラスチック類）", "不燃ごみ"), ("不燃ごみ（金属類・割れ物）", "不燃ごみ"),
    ("資源ごみ", "資源ごみ"), ("資源物", "資源ごみ"), ("びん", "資源ごみ"), ("ビン", "資源ごみ"),
    ("かん", "資源ごみ"), ("缶", "資源ごみ"), ("ペットボトル", "資源ごみ"),
    ("古紙", "資源ごみ"), ("紙", "資源ごみ"), ("布類", "資源ごみ"), ("新聞紙", "資源ごみ"), ("段ボール", "資源ごみ"),
    ("プラスチック", "プラスチック"), ("容器包装プラ", "プラスチック"),
    ("粗大ごみ", "粗大ごみ"), ("有害ごみ", "有害ごみ"), ("危険ごみ", "有害ごみ"),
]
class GarbageBuiltInAI:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
        texts, labels = zip(*TRAINING)
        self.matrix = self.vectorizer.fit_transform(texts)
        self.model = MultinomialNB().fit(self.matrix, labels)
        self.examples = [x for x, _ in TRAINING]

    def classify(self, text):
        text = clean(text)
        if not text:
            return text, 0.0, True
        # 短い・未知の語は無理にカテゴリ変更しない
        if not any(term in text for term in self.examples):
            return text, 0.0, True
        vec = self.vectorizer.transform([text])
        probs = self.model.predict_proba(vec)[0]
        best = int(probs.argmax())
        confidence = float(probs[best])
        if confidence < 0.72:
            return text, confidence, True
        return str(self.model.classes_[best]), confidence, False

def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default

def clean(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()

def fetch_page_assets(url, extra_asset_urls=None, only_explicit=False):
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    response = session.get(url, timeout=35)
    response.raise_for_status()
    html = response.text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    page_text = "\n".join(clean(x) for x in soup.stripped_strings if clean(x))
    links = {}
    for tag in soup.find_all(["a", "img"]):
        raw = tag.get("href") or tag.get("src") or tag.get("data-src") or ""
        if not raw:
            continue
        full = urljoin(url, raw)
        path = urlparse(full).path.lower()
        label = clean(tag.get_text(" ", strip=True)) if tag.name == "a" else clean(tag.get("alt", ""))
        if path.endswith(EXTENSIONS):
            links[full] = label or Path(path).name

    for extra_url in (extra_asset_urls or []):
        full = urljoin(url, extra_url)
        if urlparse(full).path.lower().endswith(EXTENSIONS):
            links[full] = Path(urlparse(full).path).name

    downloaded = []
    # 明示された自治体公式PDFを優先し、HTML内の添付資料も従来どおり取得する。
    ordered_links = list(links.items())
    explicit = [(u, label) for u, label in ordered_links if u in {urljoin(url, x) for x in (extra_asset_urls or [])}]
    remaining = [(u, label) for u, label in ordered_links if u not in {x[0] for x in explicit}]
    candidates = explicit if only_explicit else (explicit + remaining)
    for asset_url, label in candidates[:MAX_ASSETS_PER_PAGE]:
        try:
            r = session.get(asset_url, timeout=40)
            r.raise_for_status()
            content = r.content
            if len(content) > MAX_ASSET_BYTES:
                continue
            suffix = Path(urlparse(asset_url).path).suffix.lower()
            if suffix == ".pdf" and not content.startswith(b"%PDF"):
                continue
            if suffix in (".png", ".jpg", ".jpeg", ".webp") and not r.headers.get("Content-Type", "").startswith("image/"):
                continue
            digest = hashlib.sha256(content).hexdigest()
            path = ASSET_DIR / (digest[:16] + suffix)
            path.write_bytes(content)
            downloaded.append({"path": path, "url": asset_url, "label": label, "sha256": digest})
            time.sleep(0.15)
        except Exception as exc:
            print("Asset download failed:", asset_url, str(exc)[:120])
    # JavaScript描画型ページだけPlaywrightで補完。通常ページはrequestsを優先して高速化。
    if len(page_text) < 80:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=25000)
                page_text = "\n".join(x.strip() for x in page.locator("body").inner_text(timeout=10000).splitlines() if x.strip())
                browser.close()
        except Exception as exc:
            print("Dynamic page fallback:", str(exc)[:120])
    return page_text[:50000], downloaded


def fetch_linked_calendar_text(url):
    """守谷市などの公式テキスト版カレンダーから月別日程を取得する。"""
    session = requests.Session()
    session.headers.update(HEADERS)
    response = session.get(url, timeout=35)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    text_link = ""
    for link in soup.find_all("a", href=True):
        label = clean(link.get_text(" ", strip=True))
        if "テキスト版" in label and "クリーンカレンダー" in label:
            text_link = urljoin(url, link["href"])
            break
    if not text_link:
        return ""

    index_response = session.get(text_link, timeout=35)
    index_response.raise_for_status()
    index_soup = BeautifulSoup(index_response.text, "html.parser")
    index_text = clean(index_soup.get_text(" ", strip=True))
    year_match = re.search(r"(20\d{2})年度", index_text)
    if not year_match:
        return ""
    fiscal_year = int(year_match.group(1))

    lines = []
    for link in index_soup.find_all("a", href=True):
        label = clean(link.get_text(" ", strip=True))
        month_match = re.search(r"(1[0-2]|[1-9])月クリーンカレンダー", label)
        if not month_match:
            continue
        month = int(month_match.group(1))
        month_url = urljoin(text_link, link["href"])
        try:
            month_response = session.get(month_url, timeout=30)
            month_response.raise_for_status()
            month_soup = BeautifulSoup(month_response.text, "html.parser")
            body = month_soup.find("main") or month_soup.find(id="contents") or month_soup.body or month_soup
            body_text = body.get_text("\n", strip=True)
            calendar_year = fiscal_year + (1 if month <= 3 else 0)
            lines.append("【公式月別ページ " + month_url + "】")
            for raw_line in body_text.splitlines():
                line = clean(raw_line)
                match = re.match(r"^(\d{1,2})日[（(]([^）)]+)[）)]\s*(.*)$", line)
                if not match:
                    continue
                day, weekday, details = match.groups()
                try:
                    date_text = datetime(calendar_year, month, int(day)).strftime("%Y年%m月%d日")
                except ValueError:
                    continue
                lines.append(f"{date_text}（{weekday}）{details}")
        except Exception as exc:
            print("Monthly text page failed:", month_url, str(exc)[:120])
    return "\n".join(lines)

def extract_asset_text(asset, ocr):
    path = asset["path"]
    suffix = path.suffix.lower()
    chunks = []
    if suffix == ".pdf":
        try:
            with pdfplumber.open(str(path)) as pdf:
                for page_no, page in enumerate(pdf.pages, 1):
                    text = page.extract_text(layout=False) or ""
                    if text.strip():
                        chunks.append((page_no, text))
        except Exception as exc:
            print("pdfplumber warning:", str(exc)[:120])
        try:
            doc = fitz.open(str(path))
            text_page_numbers = {page_no for page_no, _ in chunks}
            for i, page in enumerate(doc):
                if i + 1 in text_page_numbers:
                    continue
                pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                img_path = ASSET_DIR / ("ocr_" + str(i) + ".png")
                pix.save(str(img_path))
                result, _ = ocr(str(img_path))
                text = "\n".join(x[1] for x in result) if result else ""
                img_path.unlink(missing_ok=True)
                if text.strip():
                    chunks.append((i + 1, text))
            doc.close()
        except Exception as exc:
            print("PDF OCR warning:", str(exc)[:160])
    else:
        try:
            result, _ = ocr(str(path))
            text = "\n".join(x[1] for x in result) if result else ""
            if text.strip():
                chunks.append((1, text))
        except Exception as exc:
            print("Image OCR warning:", str(exc)[:120])
    return chunks

def extract_toride_grid_calendar(asset, municipality, page_url, ocr):
    """取手市公式PDFの月間カレンダーを、PDF内の文字座標と罫線から保守的に解析する。"""
    events = []
    review = []
    try:
        with pdfplumber.open(str(asset["path"])) as pdf:
            for page_index, page in enumerate(pdf.pages):
                words = page.extract_words(x_tolerance=1, y_tolerance=2, keep_blank_chars=False)
                # 画像PDFの場合はRapidOCRの文字枠をPDF座標へ換算して使う。
                pix = None
                scale = 2.2
                if not words:
                    fitz_doc = fitz.open(str(asset["path"]))
                    fitz_page = fitz_doc[page_index]
                    pix = fitz_page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                    image_path = ASSET_DIR / ("toride_grid_" + str(page_index) + ".png")
                    pix.save(str(image_path))
                    ocr_result, _ = ocr(str(image_path))
                    image_path.unlink(missing_ok=True)
                    if ocr_result:
                        for item in ocr_result:
                            try:
                                box, text_value, score = item[0], clean(item[1]), float(item[2])
                                if not text_value or score < 0.25:
                                    continue
                                xs = [float(p[0]) for p in box]
                                ys = [float(p[1]) for p in box]
                                words.append({
                                    "text": text_value, "x0": min(xs) / scale,
                                    "x1": max(xs) / scale, "top": min(ys) / scale,
                                    "bottom": max(ys) / scale, "ocr_score": score
                                })
                            except Exception:
                                continue
                    fitz_doc.close()

                horizontal = []
                vertical = []
                for line in page.lines:
                    x0, x1 = float(line.get("x0", 0)), float(line.get("x1", 0))
                    y0, y1 = float(line.get("top", line.get("y0", 0))), float(line.get("bottom", line.get("y1", 0)))
                    if abs(y1 - y0) <= 1.2 and abs(x1 - x0) >= 25:
                        horizontal.append((round((y0 + y1) / 2, 1), min(x0, x1), max(x0, x1)))
                    elif abs(x1 - x0) <= 1.2 and abs(y1 - y0) >= 25:
                        vertical.append((round((x0 + x1) / 2, 1), min(y0, y1), max(y0, y1)))

                # スキャン画像ではPDFの罫線オブジェクトがないため、画像上の直線を検出する。
                if (not horizontal or not vertical) and pix is not None:
                    gray = np.asarray(Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L"))
                    dark = gray < 175
                    def pixel_runs(mask, min_length, join_gap=2):
                        positions = np.where(mask)[0]
                        if len(positions) == 0:
                            return []
                        groups, current = [], [int(positions[0])]
                        for value in positions[1:]:
                            value = int(value)
                            if value - current[-1] <= join_gap + 1:
                                current.append(value)
                            else:
                                if current[-1] - current[0] + 1 >= min_length:
                                    groups.append((current[0], current[-1]))
                                current = [value]
                        if current[-1] - current[0] + 1 >= min_length:
                            groups.append((current[0], current[-1]))
                        return groups

                    # 月ごとの表はページ全体の約1/3幅・1/10高さなので、
                    # ページ全体に対する割合ではなく短い線分を各行・列で検出する。
                    if not horizontal:
                        for y in range(pix.height):
                            for x0, x1 in pixel_runs(dark[y, :], max(90, int(pix.width * 0.12))):
                                horizontal.append((y / scale, x0 / scale, x1 / scale))
                    if not vertical:
                        for x in range(pix.width):
                            for y0, y1 in pixel_runs(dark[:, x], max(55, int(pix.height * 0.045))):
                                vertical.append((x / scale, y0 / scale, y1 / scale))

                    # 隣接ピクセルに重複した罫線候補をまとめる。
                    def merge_near_lines(lines, axis_index, span_indices, tolerance=2.0):
                        merged = []
                        for line in sorted(lines, key=lambda z: (z[axis_index], z[span_indices[0]])):
                            same_axis = bool(merged) and abs(line[axis_index] - merged[-1][axis_index]) <= tolerance
                            touches_span = bool(merged) and line[span_indices[0]] <= merged[-1][span_indices[1]] + 3 and line[span_indices[1]] >= merged[-1][span_indices[0]] - 3
                            if same_axis and touches_span:
                                prev = merged[-1]
                                if axis_index == 0:
                                    merged[-1] = ((prev[0] + line[0]) / 2, min(prev[1], line[1]), max(prev[2], line[2]))
                                else:
                                    merged[-1] = ((prev[0] + line[0]) / 2, min(prev[1], line[1]), max(prev[2], line[2]))
                            else:
                                merged.append(line)
                        return merged
                    horizontal = merge_near_lines(horizontal, 0, (1, 2))
                    vertical = merge_near_lines(vertical, 0, (1, 2))

                if not words:
                    review.append({
                        "municipality": municipality, "district": "A面/B面の判別済み・日付未判定",
                        "type": "カレンダー解析未完了", "source_page": page_url,
                        "source_asset": asset["url"], "source_page_number": page_index + 1,
                        "verification": "要確認", "engine": "PDF-grid-parser-v2",
                        "raw_text": "PDFからOCR文字枠を取得できませんでした。",
                        "candidate_dates": [], "candidate_types": [],
                        "reason": "OCRで日付・品目の位置情報を取得できない"
                    })
                    continue

                # 月見出しの「数字 + 月」を同じ行から検出する。
                month_heads = []
                for w in words:
                    token = clean(w.get("text", "")).translate(str.maketrans("０１２３４５６７８９", "0123456789"))
                    # OCRが「4月」「２０２６年４月」を一つの文字枠として返す場合にも対応。
                    inline_month = re.search(r"(?:20\d{2}年)?(1[0-2]|[1-9])月", token)
                    if inline_month:
                        month = int(inline_month.group(1))
                        month_heads.append((month, (float(w["x0"]) + float(w["x1"])) / 2, float(w["bottom"])))
                        continue
                    if not re.fullmatch(r"(?:[1-9]|1[0-2])", token):
                        continue
                    month = int(token)
                    near_month = [
                        z for z in words
                        if clean(z.get("text", "")).translate(str.maketrans("０１２３４５６７８９", "0123456789")) == "月"
                        and abs(float(z["top"]) - float(w["top"])) < 6
                        and 0 <= float(z["x0"]) - float(w["x1"]) < 18
                    ]
                    if near_month:
                        month_heads.append((month, (float(w["x0"]) + float(near_month[0]["x1"])) / 2, float(w["bottom"])))
                unique_heads = []
                for item in sorted(month_heads, key=lambda x: (x[2], x[1])):
                    if not any(item[0] == old[0] and abs(item[1] - old[1]) < 12 and abs(item[2] - old[2]) < 8 for old in unique_heads):
                        unique_heads.append(item)

                side = "A面地区" if page_index == 0 else "B面地区"
                fiscal_year = 2026
                parsed_months = 0
                for month, center_x, header_bottom in unique_heads:
                    # 見出し直下にある月間表の上辺を特定。
                    top_candidates = [
                        h for h in horizontal
                        if header_bottom + 3 <= h[0] <= header_bottom + 42
                        and h[1] < center_x < h[2]
                        and (h[2] - h[1]) >= 100
                    ]
                    if not top_candidates:
                        continue
                    top_line = min(top_candidates, key=lambda h: h[0])
                    grid_top, gx0, gx1 = top_line
                    vxs = sorted(set(round(x, 1) for x, y0, y1 in vertical if abs(y0 - grid_top) <= 4 and y1 > grid_top + 45 and gx0 - 2 <= x <= gx1 + 2))
                    # 罫線の検出誤差を許容し、表幅内の8本だけを採用する。
                    if len(vxs) != 8:
                        vxs = sorted(set(round(x, 1) for x, y0, y1 in vertical if y0 <= grid_top + 4 and y1 >= grid_top + 55 and gx0 - 2 <= x <= gx1 + 2))
                    if len(vxs) != 8:
                        continue
                    hys = sorted(set(round(y, 1) for y, x0, x1 in horizontal if grid_top - 2 <= y <= grid_top + 145 and x0 <= gx0 + 2 and x1 >= gx1 - 2))
                    if len(hys) < 7:
                        continue
                    # 表の下側にある説明欄の罫線を混ぜない。最大8本（曜日見出し+最大6週）。
                    hys = hys[:8]
                    if hys[0] < grid_top - 2 or hys[-1] - hys[0] < 45:
                        continue

                    year = fiscal_year + (1 if month <= 3 else 0)
                    month_events = 0
                    for row_index in range(1, len(hys) - 1):
                        y_top, y_bottom = hys[row_index], hys[row_index + 1]
                        for col in range(7):
                            x_left, x_right = vxs[col], vxs[col + 1]
                            cell_words = [
                                w for w in words
                                if x_left + 0.5 <= (float(w["x0"]) + float(w["x1"])) / 2 <= x_right - 0.5
                                and y_top + 0.5 <= (float(w["top"]) + float(w["bottom"])) / 2 <= y_bottom - 0.5
                            ]
                            day_words = []
                            for w in cell_words:
                                t = clean(w.get("text", ""))
                                if re.fullmatch(r"0?(?:[1-9]|[12]\d|3[01])日?", t.translate(str.maketrans("０１２３４５６７８９", "0123456789"))):
                                    cy = (float(w["top"]) + float(w["bottom"])) / 2
                                    if cy <= y_top + (y_bottom - y_top) * 0.58:
                                        day_words.append(w)
                            if not day_words:
                                continue
                            day_word = min(day_words, key=lambda w: (float(w["top"]), float(w["x0"])))
                            day = int(re.sub(r"日$", "", clean(day_word["text"]).translate(str.maketrans("０１２３４５６７８９", "0123456789"))))
                            try:
                                date_obj = datetime(year, month, day)
                            except ValueError:
                                continue
                            # 日曜始まりの曜日列と実際の曜日が一致しないセルは採用しない。
                            if date_obj.weekday() != ((col + 6) % 7):
                                continue
                            label_words = [
                                w for w in cell_words
                                if w is not day_word
                                and (float(w["top"]) + float(w["bottom"])) / 2 > (float(day_word["top"]) + float(day_word["bottom"])) / 2
                            ]
                            label = re.sub(r"\s+", "", "".join(clean(w.get("text", "")) for w in sorted(label_words, key=lambda w: (float(w["top"]), float(w["x0"])))))
                            if not label:
                                continue
                            categories = []
                            if "年始休" in label or "年末年始休" in label:
                                categories.append(("収集なし", "収集なし"))
                            if "プラ容器包装" in label or "プラスチック製容器包装" in label:
                                categories.append(("プラスチック製容器包装", "プラ容器包装"))
                            if "ペット" in label:
                                categories.append(("ペットボトル", "ペット"))
                            if "古紙" in label or "古布" in label:
                                categories.append(("古紙・古布", "古紙・古布"))
                            if "不燃" in label:
                                m = re.search(r"不燃[（(]([アアイイ])[）)]", label)
                                categories.append(("不燃ごみ（" + (m.group(1) if m else "区分未判定") + "）", "不燃"))
                            if "可燃" in label:
                                categories.append(("可燃ごみ", "可燃"))
                            if "ビン" in label or "びん" in label:
                                categories.append(("びん", "ビン"))
                            if "缶" in label:
                                categories.append(("缶", "缶"))
                            if not categories:
                                if "休" in label:
                                    categories.append(("収集なし", "休"))
                                else:
                                    continue
                            for category, raw in categories:
                                events.append({
                                    "municipality": municipality, "district": side,
                                    "type": category, "raw_type": raw,
                                    "date": date_obj.strftime("%Y-%m-%d"),
                                    "note": f"取手市公式カレンダー {side} / {month}月 / {day}日 / {label}",
                                    "source_page": page_url, "source_asset": asset["url"],
                                    "source_page_number": page_index + 1,
                                    "verification": "曜日・セル位置確認済み（要目視確認）",
                                    "engine": "PDF-grid-parser-v1", "confidence": 0.95
                                })
                                month_events += 1
                    if month_events:
                        parsed_months += 1

                if parsed_months == 0:
                    review.append({
                        "municipality": municipality, "district": side,
                        "type": "カレンダー解析未完了", "source_page": page_url,
                        "source_asset": asset["url"], "source_page_number": page_index + 1,
                        "verification": "要確認", "engine": "PDF-grid-parser-v1",
                        "raw_text": "月見出し・罫線・日付セルの対応を十分に検出できませんでした。",
                        "candidate_dates": [], "candidate_types": [],
                        "reason": "カレンダーの座標構造を安全に確定できない"
                    })
    except Exception as exc:
        review.append({
            "municipality": municipality, "district": "A面/B面",
            "type": "カレンダー解析エラー", "source_page": page_url,
            "source_asset": asset.get("url", ""), "source_page_number": None,
            "verification": "要確認", "engine": "PDF-grid-parser-v1",
            "raw_text": str(exc)[:400], "candidate_dates": [], "candidate_types": [],
            "reason": "PDF座標解析で例外が発生"
        })
    return events, review


DATE_PATTERNS = [
    re.compile(r"(?<!\d)(20\d{2})[年./-](\d{1,2})[月./-](\d{1,2})日?"),
    re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)"),
]
WEEKDAY_RULE = re.compile(r"(?:毎週|週\d回|第[1-5一二三四五]?[・、,と及び]*[1-5一二三四五]?)(?:月|火|水|木|金|土|日)(?:曜(?:日)?)?(?:[・、,／/と](?:月|火|水|木|金|土|日)(?:曜(?:日)?)?)*")
GARBAGE_TERMS = [
    "燃えるごみ", "燃やすごみ", "可燃ごみ", "燃えないごみ", "燃やさないごみ", "不燃ごみ",
    "資源ごみ", "資源物", "びん", "かん", "缶", "ペットボトル", "古紙", "新聞紙", "段ボール",
    "プラスチック", "容器包装プラ", "粗大ごみ", "有害ごみ", "危険ごみ"
]

def explicit_dates(line):
    found = []
    for pat in DATE_PATTERNS:
        for m in pat.finditer(line):
            try:
                if len(m.groups()) == 3:
                    y, mo, d = map(int, m.groups())
                else:
                    raw = m.group(1)
                    y, mo, d = int(raw[:4]), int(raw[4:6]), int(raw[6:8])
                value = datetime(y, mo, d).strftime("%Y-%m-%d")
                if value not in found:
                    found.append(value)
            except Exception:
                pass
    return found

def terms_in(line):
    # 公式テキスト版の「ビン、ペットボトル」のような列挙を品目ごとに分ける。
    # 括弧内の補足は残し、分類モデルにはその品目全体を渡す。
    found = []
    for part in re.split(r"[、,，／/]", clean(line)):
        part = clean(part)
        if not part:
            continue
        matches = [term for term in GARBAGE_TERMS if term in part]
        if matches:
            candidate = part[:100]
            if candidate not in found:
                found.append(candidate)
    return found

def district_for_source(source_name):
    """公式PDFのファイル名から小美玉市の地区を識別する。"""
    filename = unquote(urlparse(source_name).path.rsplit("/", 1)[-1]).lower()
    districts = {
        "69a78a9cc28ae.pdf": "小川A",
        "69a78aaca9f0f.pdf": "小川B",
        "69a78ac763eae.pdf": "美野里A",
        "69a78afd2a0fb.pdf": "美野里B",
        "69a78b067165a.pdf": "玉里",
    }
    return districts.get(filename, "地区不明")

def parse_text(municipality, page_url, page_text, asset_texts, ai):
    events, rules, review = [], [], []
    source_units = [("ページ本文", 0, page_text)]
    for asset in asset_texts:
        for page_no, txt in asset["pages"]:
            source_units.append((asset["url"], page_no, txt))
    seen = set()
    for source_name, page_no, text in source_units:
        lines = [clean(x) for x in text.splitlines() if clean(x)]
        for i, line in enumerate(lines):
            # ひとつの行の中だけで日付と品目を結び付ける。前後行の安易な結合はしない。
            dates = explicit_dates(line)
            terms = terms_in(line)
            rule_match = WEEKDAY_RULE.search(line)
            if not dates and not rule_match:
                continue
            # 「無し」はごみの品目ではなく「収集なし」として日程に記録する。
            # 同じ行に実際の品目があれば、その品目を優先して通常どおり抽出する。
            no_collection = re.search(r"(?:収集なし|無し|なし)", line)
            if not terms and no_collection:
                if len(dates) == 1:
                    key = (dates[0], "収集なし", source_name, page_no, line)
                    if key not in seen:
                        events.append({
                            "municipality": municipality,
                            "district": district_for_source(source_name),
                            "type": "収集なし",
                            "raw_type": no_collection.group(0),
                            "date": dates[0],
                            "note": line[:300],
                            "source_page": page_url,
                            "source_asset": source_name if source_name != "ページ本文" else "",
                            "source_page_number": page_no or None,
                            "verification": "要確認",
                            "engine": "BuiltIn-Lightweight-AI (v1.0)",
                            "confidence": 1.0,
                        })
                        seen.add(key)
                continue
            if len(terms) > 1 and len(dates) == 1:
                for raw_type in terms:
                    normalized, confidence, uncertain = ai.classify(raw_type)
                    common_multi = {
                        "municipality": municipality,
                        "district": district_for_source(source_name),
                        "type": normalized or raw_type,
                        "note": line[:300],
                        "source_page": page_url,
                        "source_asset": "",
                        "source_page_number": None,
                        "verification": "要確認",
                        "engine": "BuiltIn-Lightweight-AI (v1.0)",
                    }
                    if not uncertain:
                        key = (dates[0], normalized, source_name, page_no, line, raw_type)
                        if key not in seen:
                            events.append({**common_multi, "date": dates[0], "raw_type": raw_type, "confidence": round(confidence, 3)})
                            seen.add(key)
                    else:
                        review.append({**common_multi, "raw_text": line[:500], "candidate_dates": dates, "candidate_types": [raw_type], "reason": "品目分類の確信度が低いため"})
                continue
            if len(terms) == 1:
                raw_type = terms[0]
                normalized, confidence, uncertain = ai.classify(raw_type)
            else:
                raw_type, normalized, confidence, uncertain = "", "", 0.0, True
            common = {
                "municipality": municipality,
                "district": district_for_source(source_name),
                "type": normalized or raw_type or "品目未判定",
                "note": line[:300],
                "source_page": page_url,
                "source_asset": source_name if source_name != "ページ本文" else "",
                "source_page_number": page_no or None,
                "verification": "要確認",
                "engine": "BuiltIn-Lightweight-AI (v1.0)",
            }
            if len(terms) == 1 and not uncertain and dates and len(dates) == 1:
                key = (dates[0], normalized, source_name, page_no, line)
                if key not in seen:
                    events.append({**common, "date": dates[0], "raw_type": raw_type, "confidence": round(confidence, 3)})
                    seen.add(key)
            elif len(terms) == 1 and not uncertain and rule_match and not dates:
                key = (rule_match.group(0), normalized, source_name, page_no, line)
                if key not in seen:
                    rules.append({**common, "rule": rule_match.group(0), "raw_type": raw_type, "confidence": round(confidence, 3)})
                    seen.add(key)
            else:
                review.append({
                    **common,
                    "raw_text": line[:500],
                    "candidate_dates": dates,
                    "candidate_types": terms,
                    "reason": "日付・品目・地区の対応を一意に確定できないため",
                })
    return events, rules, review


def extract_omitama_grid_calendar(asset, page_url):
    """小美玉市PDFの文字座標から月別カレンダーの各日セルを抽出する。"""
    import unicodedata

    district = district_for_source(asset["url"])
    if district == "地区不明":
        raise RuntimeError("小美玉市の地区をPDF名から特定できません")

    category_patterns = [
        ("蛍光灯・電球・乾電池", "蛍光灯・電球・乾電池"),
        ("古布・紙パック", "古布・紙パック"),
        ("ガラス・陶磁器", "ガラス・陶磁器"),
        ("カン・金属", "カン・金属"),
        ("ペットボトル", "ペットボトル"),
        ("その他ビン", "その他ビン"),
        ("無色ビン", "無色ビン"),
        ("茶色ビン", "茶色ビン"),
        ("燃やすごみ", "燃やすごみ"),
        ("粗大ごみ", "粗大ごみ（要予約）"),
        ("古紙", "古紙"),
    ]
    expected_months = {(2026, m) for m in range(4, 13)} | {(2027, m) for m in range(1, 4)}
    found_months, events = set(), []
    weekdays = {"日", "月", "火", "水", "木", "金", "土"}

    with pdfplumber.open(asset["path"]) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(x_tolerance=1, y_tolerance=2, keep_blank_chars=False)
            headings = page.search(r"[0-9０-９]{1,2}月")
            page_events = 0

            for heading in headings:
                heading_text = unicodedata.normalize("NFKC", heading["text"])
                mm = re.search(r"(\d{1,2})月", heading_text)
                if not mm:
                    continue
                month = int(mm.group(1))
                if month < 1 or month > 12:
                    continue
                year = 2026 if month >= 4 else 2027
                hx = float(heading["x0"])
                hy = float(heading["bottom"])

                # 月見出しの直下にある「日〜土」の7列見出しを座標で特定する。
                header_candidates = {}
                for w in words:
                    txt = unicodedata.normalize("NFKC", w["text"]).strip()
                    if txt not in weekdays or not (hy <= w["top"] <= hy + 65):
                        continue
                    cx = (float(w["x0"]) + float(w["x1"])) / 2
                    if hx - 5 <= cx <= hx + 700:
                        key = round(float(w["top"]) / 3) * 3
                        header_candidates.setdefault(key, []).append((cx, txt, w))
                valid_rows = []
                for row_y, items in header_candidates.items():
                    by_day = {}
                    for cx, txt, w in items:
                        by_day.setdefault(txt, []).append((cx, w))
                    if all(day in by_day for day in weekdays):
                        chosen = [min(by_day[day], key=lambda z: z[1]["top"])[0] for day in ["日","月","火","水","木","金","土"]]
                        if len(chosen) == 7 and sorted(chosen) == chosen:
                            valid_rows.append((row_y, chosen))
                if not valid_rows:
                    continue
                header_y, centers = min(valid_rows, key=lambda z: abs(z[0] - (hy + 25)))
                found_months.add((year, month))

                # その月見出しより下、同じ6列幅の範囲にある日付と品目を対応づける。
                next_heading_y = min(
                    [float(h["top"]) for h in headings
                     if float(h["top"]) > hy + 5
                     and abs(float(h["x0"]) - hx) < 35] or [header_y + 290]
                )
                grid_words = [
                    w for w in words
                    if header_y + 8 <= float(w["top"]) < min(next_heading_y, header_y + 300)
                    and centers[0] - 35 <= (float(w["x0"]) + float(w["x1"])) / 2 <= centers[-1] + 35
                ]
                date_words = []
                for w in grid_words:
                    txt = unicodedata.normalize("NFKC", w["text"]).strip()
                    if re.fullmatch(r"(?:[1-9]|[12][0-9]|3[01])", txt):
                        date_words.append(w)

                for dw in date_words:
                    day = int(unicodedata.normalize("NFKC", dw["text"]))
                    cx = (float(dw["x0"]) + float(dw["x1"])) / 2
                    col = min(range(7), key=lambda i: abs(centers[i] - cx))
                    # 日付数字の直下、同じ曜日列内にある品目文字だけを読む。
                    cell_words = []
                    for w in grid_words:
                        if w is dw:
                            continue
                        wx = (float(w["x0"]) + float(w["x1"])) / 2
                        left_bound = centers[col] - (centers[1] - centers[0]) / 2 if col == 0 else (centers[col-1] + centers[col]) / 2
                        right_bound = centers[col] + (centers[1] - centers[0]) / 2 if col == 6 else (centers[col] + centers[col+1]) / 2
                        if left_bound <= wx < right_bound:
                            if float(dw["top"]) - 1 <= float(w["top"]) <= float(dw["top"]) + 29:
                                cell_words.append(w)
                    cell_text = unicodedata.normalize(
                        "NFKC",
                        "".join(x["text"] for x in sorted(cell_words, key=lambda z: (z["top"], z["x0"])))
                    )
                    try:
                        date_value = datetime(year, month, day).date().isoformat()
                    except ValueError:
                        continue
                    for pattern, category in category_patterns:
                        if pattern in cell_text:
                            events.append({
                                "municipality": "小美玉市",
                                "district": district,
                                "type": category,
                                "date": date_value,
                                "note": "令和8年度公式PDFの文字座標から同一日セルを抽出",
                                "source_page": page_url,
                                "source_asset": asset["url"],
                                "source_page_number": page_no,
                                "verification": "公式PDFセル抽出済み",
                                "engine": "pdfplumber-word-coordinate-v2",
                                "confidence": 1.0,
                            })
                            page_events += 1
            print("Omitama PDF:", district, "page", page_no, "events", page_events)

    if found_months != expected_months:
        missing = sorted(expected_months - found_months)
        raise RuntimeError(f"{district}: 月別カレンダー12か月を抽出できませんでした。未検出={missing}")
    unique = {}
    for item in events:
        unique[(item["date"], item["type"])] = item
    events = list(unique.values())
    if len(events) < 70:
        raise RuntimeError(f"{district}: 抽出件数が少なすぎます ({len(events)}件)")
    return events, []


def extract_mito_grid_calendar(asset, page_url):
    """水戸市の年間カレンダーを、各月の曜日列・日付・同一セルの品目表示から抽出する。"""
    import unicodedata
    asset_id = Path(urlparse(asset["url"]).path).stem
    district_ids = {
        "64831":"1","64833":"2","64834":"3","64835":"4","64837":"5","64838":"6",
        "64839":"7","64840":"8","64841":"9","64842":"10","64843":"11","64844":"12",
        "64846":"13","64847":"14","64848":"15","64849":"16","64850":"17","64851":"18",
    }
    if asset_id not in district_ids:
        raise RuntimeError("水戸市カレンダーの地区番号を特定できません")
    district = "カレンダー" + district_ids[asset_id]
    expected = {(2026,m) for m in range(4,13)} | {(2027,m) for m in range(1,4)}
    found, events = set(), []
    weekdays = ["日","月","火","水","木","金","土"]
    norm = lambda x: unicodedata.normalize("NFKC", clean(x)).replace(" ", "")
    category_map = [
        (("燃える",), "燃えるごみ"),
        (("燃えない",), "燃えないごみ"),
        (("資A","資Ａ"), "資源A（紙類・布類・びん・缶類）"),
        (("資B","資Ｂ"), "資源B（ペットボトル・白色トレイ）"),
        (("プラ",), "プラスチック製容器包装"),
        (("有害",), "有害ごみ"),
    ]
    with pdfplumber.open(str(asset["path"])) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(x_tolerance=1, y_tolerance=2, keep_blank_chars=False)
            # 水戸市PDFの見出しは「令和8年 4 月 April」のように年・月が分割される。
            # 年号まで含む正規表現だとPDF内の文字分割状態によって一部の月しか拾えないため、
            # 月数字＋「月」だけを検索し、座標は月見出し位置から取得する。
            headings = page.search(r"([0-9０-９]{1,2})\s*月")
            # searchで拾えない場合は文字枠も確認する（「4月」が1つの文字枠の場合を含む）。
            if len(headings) < 12:
                for month_word in words:
                    token = norm(month_word.get("text", ""))
                    inline = re.search(r"(?:令和[0-9]{1,2}年)?([1-9]|1[0-2])月", token)
                    if inline:
                        month = int(inline.group(1))
                        headings.append({
                            "text": str(month) + "月",
                            "x0": float(month_word["x0"]),
                            "x1": float(month_word["x1"]),
                            "top": float(month_word["top"]),
                            "bottom": float(month_word["bottom"]),
                        })
                        continue
                    if token != "月":
                        continue
                    nearby_numbers = [
                        w for w in words
                        if re.fullmatch(r"(?:[1-9]|1[0-2])", norm(w.get("text", "")))
                        and abs(float(w["top"]) - float(month_word["top"])) <= 5
                        and 0 <= float(month_word["x0"]) - float(w["x1"]) <= 40
                    ]
                    for number_word in nearby_numbers:
                        headings.append({
                            "text": norm(number_word["text"]) + "月",
                            "x0": float(number_word["x0"]),
                            "x1": float(month_word["x1"]),
                            "top": min(float(number_word["top"]), float(month_word["top"])),
                            "bottom": max(float(number_word["bottom"]), float(month_word["bottom"])),
                        })
            print("Mito PDF page:", asset_id, page_no, "month headings:", len(headings), "word boxes:", len(words))
            for h in headings:
                hm = re.search(r"([0-9０-９]{1,2})\s*月", norm(h.get("text","")))
                if not hm: 
                    continue
                month = int(hm.group(1))
                if month < 1 or month > 12: 
                    continue
                year = 2026 if month >= 4 else 2027
                hx, hy = float(h["x0"]), float(h["bottom"])
                # 月見出し直下の曜日行。PDFでは「日Sun」等の英語併記もある。
                weekday_items = []
                for w in words:
                    t = norm(w.get("text",""))
                    # 見出し文字は「■日Sun」のように先頭に記号が付く場合がある。
                    # 月間表は左右2列なので、見出し位置から約480ptの範囲に限定する。
                    match = re.search(r"(日|月|火|水|木|金|土)(?:Sun|Mon|Tue|Wed|Thu|Fri|Sat)?", t)
                    wd = match.group(1) if match else None
                    if not wd or not (hy <= float(w["top"]) <= hy + 65):
                        continue
                    cx = (float(w["x0"])+float(w["x1"]))/2
                    if hx - 20 <= cx <= hx + 480:
                        weekday_items.append((float(w["top"]), cx, wd))
                # 左右2列の月間表が同じ高さに並ぶため、曜日行をY座標で束ねた後、
                # 「日」が再登場する位置で左右それぞれ7曜日に分割する。
                rows = []
                for item in sorted(weekday_items, key=lambda z: z[0]):
                    target = next((r for r in rows if abs(item[0] - sum(x[0] for x in r)/len(r)) <= 4.5), None)
                    if target is None:
                        rows.append([item])
                    else:
                        target.append(item)
                valid = []
                for items in rows:
                    y = sum(x[0] for x in items) / len(items)
                    ordered = sorted(items, key=lambda z: z[1])
                    segments = []
                    current = []
                    seen_weekdays = set()
                    for item in ordered:
                        if item[2] in seen_weekdays:
                            if len(current) == 7:
                                segments.append(current)
                            current = [item]
                            seen_weekdays = {item[2]}
                        else:
                            current.append(item)
                            seen_weekdays.add(item[2])
                    if len(current) == 7:
                        segments.append(current)
                    for segment in segments:
                        if [x[2] for x in segment] == weekdays:
                            centers = [x[1] for x in segment]
                            valid.append((y, centers))
                print("Mito month row candidates:", asset_id, month, len(weekday_items), len(valid))
                if not valid:
                    continue
                # 月見出しの左端に近い曜日列を選び、隣の月の曜日を混ぜない。
                header_y, centers=min(valid,key=lambda z: (abs(z[0]-(hy+20)), abs(z[1][0]-hx)))
                found.add((year,month))
                spacing=(centers[-1]-centers[0])/6
                bounds=[centers[0]-spacing/2]+[(centers[i]+centers[i+1])/2 for i in range(6)]+[centers[-1]+spacing/2]
                # 月表の範囲内にある日付数字を曜日列で確定する。
                next_heads=[float(x["top"]) for x in headings if float(x["top"])>hy+8 and abs(float(x["x0"])-hx)<40]
                bottom=min(next_heads or [header_y+210])
                grid=[w for w in words if header_y+5 <= float(w["top"]) < bottom and bounds[0] <= (float(w["x0"])+float(w["x1"]))/2 <= bounds[-1]]
                for dw in grid:
                    token=norm(dw.get("text",""))
                    if not re.fullmatch(r"(?:[1-9]|[12][0-9]|3[01])",token):
                        continue
                    day=int(token)
                    cx=(float(dw["x0"])+float(dw["x1"]))/2
                    col=min(range(7),key=lambda i:abs(centers[i]-cx))
                    try:
                        dt=datetime(year,month,day)
                    except ValueError:
                        continue
                    if dt.weekday()!=((col+6)%7):
                        continue
                    # 同じ曜日セル・同じ日付行にあるバッジ文字のみを品目として読む。
                    dy=(float(dw["top"])+float(dw["bottom"]))/2
                    cell=[]
                    for w in grid:
                        if w is dw: 
                            continue
                        wx=(float(w["x0"])+float(w["x1"]))/2
                        wy=(float(w["top"])+float(w["bottom"]))/2
                        if bounds[col] <= wx < bounds[col+1] and abs(wy-dy)<=11:
                            cell.append(norm(w.get("text","")))
                    label="".join(cell)
                    cats=[]
                    for variants, category in category_map:
                        if any(v in label for v in variants):
                            cats.append(category)
                    # 年末年始の収集休みはカレンダー上の明示表示だけを登録。
                    if "収集休み" in label:
                        cats=["収集休み"]
                    for category in cats:
                        events.append({
                            "municipality":"水戸市","district":district,"type":category,
                            "date":dt.strftime("%Y-%m-%d"),
                            "note":f"令和8年度水戸市公式カレンダー {district} / {month}月 / {day}日",
                            "source_page":page_url,"source_asset":asset["url"],
                            "source_page_number":page_no,"verification":"公式PDFセル抽出済み",
                            "engine":"mito-pdf-cell-coordinate-v1","confidence":1.0
                        })
    if found != expected:
        raise RuntimeError(f"{district}: 12か月のカレンダーを確認できません。未検出={sorted(expected-found)}")
    unique={(x["date"],x["type"]):x for x in events}
    events=list(unique.values())
    if len(events)<100:
        raise RuntimeError(f"{district}: 抽出件数が少なすぎます ({len(events)}件)")
    return events, []

def main():
    sources = read_json(SOURCES, [])
    old_status = read_json(STATUS, {"pdfs": []})
    old_by_url = {x.get("page_url"): x for x in old_status.get("pdfs", []) if not x.get("batch")}
    mito_batch = max(1, min(6, int(os.getenv("MITO_BATCH", "1"))))
    mito_only = os.getenv("MITO_ONLY", "0") == "1"
    skip_mito = os.getenv("SKIP_MITO", "0") == "1"
    mito_ids = ["64831","64833","64834","64835","64837","64838","64839","64840","64841","64842","64843","64844","64846","64847","64848","64849","64850","64851"]
    mito_start = (mito_batch - 1) * 3
    mito_selected = set(mito_ids[mito_start:mito_start + 3])
    status_rows = [
        x for x in old_status.get("pdfs", [])
        if x.get("municipality") == "水戸市" and (
            skip_mito or (int(x.get("batch", 0) or 0) != mito_batch and (x.get("batch") or mito_batch != 1))
        )
    ]
    if mito_only:
        status_rows.extend(x for x in old_status.get("pdfs", []) if x.get("municipality") != "水戸市")
    existing = read_json(OUTPUT, {"events": [], "rules": [], "review_items": []})
    events = list(existing.get("events", []))
    rules = list(existing.get("rules", []))
    review_items = list(existing.get("review_items", []))
    ocr = RapidOCR()
    ai = GarbageBuiltInAI()

    for source in sources:
        municipality = source.get("municipality", "")
        page_url = source.get("url", "")
        if not municipality or not page_url:
            continue
        if mito_only and municipality != "水戸市":
            continue
        if skip_mito and municipality == "水戸市":
            continue
        row = {"municipality": municipality, "page_url": page_url}
        assets = []
        try:
            source_assets = source.get("assets", [])
            if municipality == "水戸市":
                source_assets = [u for u in source_assets if Path(urlparse(u).path).stem in mito_selected]
                row["batch"] = mito_batch
            page_text, assets = fetch_page_assets(page_url, source_assets, only_explicit=(municipality == "水戸市"))
            linked_calendar_text = "" if municipality == "水戸市" else fetch_linked_calendar_text(page_url)
            if linked_calendar_text:
                page_text = page_text + "\n" + linked_calendar_text
            asset_texts = []
            if municipality not in ("小美玉市", "水戸市"):
                for asset in assets:
                    pages = extract_asset_text(asset, ocr)
                    asset_texts.append({"url": asset["url"], "pages": pages})
            if not page_text.strip() and not assets:
                raise RuntimeError("公式ページから本文・添付資料を取得できませんでした")
            PARSER_VERSION = "2026-12-19-mito-batch-v4"
            digest = hashlib.sha256((PARSER_VERSION + str(mito_batch if municipality == "水戸市" else "all") + page_text + "".join(a["sha256"] for a in assets)).encode("utf-8")).hexdigest()
            row.update({"sha256": digest, "asset_count": len(assets)})
            old = next((x for x in old_status.get("pdfs", []) if x.get("page_url") == page_url and (x.get("batch") == mito_batch if municipality == "水戸市" else not x.get("batch"))), {})
            if old.get("sha256") == digest and old.get("status") in ("processed", "processed_unchanged"):
                row["status"] = "processed_unchanged"
                status_rows.append(row)
                for asset in assets:
                    asset["path"].unlink(missing_ok=True)
                continue

            if municipality == "取手市":
                # 取手市はA面・B面の月間マス目を座標解析し、通常の行単位OCRとは分離する。
                new_events, new_rules, new_review = parse_text(municipality, page_url, page_text, [], ai)
                for asset in assets:
                    if asset["url"].endswith("/r8ab.pdf"):
                        grid_events, grid_review = extract_toride_grid_calendar(asset, municipality, page_url, ocr)
                        new_events.extend(grid_events)
                        new_review.extend(grid_review)
            elif municipality == "水戸市":
                # 水戸市は18種類の年間PDFをそれぞれ地区番号と月間セルの座標で解析する。
                new_events, new_rules, new_review = [], [], []
                districts_found = set()
                for asset in assets:
                    if asset["url"].lower().endswith(".pdf"):
                        grid_events, grid_review = extract_mito_grid_calendar(asset, page_url)
                        new_events.extend(grid_events)
                        new_review.extend(grid_review)
                        districts_found.add(grid_events[0]["district"] if grid_events else "")
                expected_districts = {"カレンダー" + str(i) for i in range(mito_start + 1, mito_start + 4)}
                if districts_found != expected_districts:
                    raise RuntimeError(f"水戸市バッチ{mito_batch}のPDFが揃っていません: {sorted(districts_found)}")
            elif municipality == "小美玉市":
                # 小美玉市は5地区それぞれの公式PDFを、月・曜日・日付の表セル単位で抽出する。
                new_events, new_rules, new_review = [], [], []
                districts_found = set()
                for asset in assets:
                    if asset["url"].lower().endswith(".pdf"):
                        grid_events, grid_review = extract_omitama_grid_calendar(asset, page_url)
                        new_events.extend(grid_events)
                        new_review.extend(grid_review)
                        districts_found.add(district_for_source(asset["url"]))
                expected_districts = {"小川A", "小川B", "美野里A", "美野里B", "玉里"}
                if districts_found != expected_districts:
                    raise RuntimeError(f"小美玉市の5地区PDFが揃っていません: {sorted(districts_found)}")
            else:
                new_events, new_rules, new_review = parse_text(municipality, page_url, page_text, asset_texts, ai)
            # 自動抽出結果は誤読の可能性があるため、明示的に公式PDF照合済みの項目だけを公開データへ反映する。
            approved_verifications = ("公式PDF照合済み", "公式PDFセル抽出済み")
            approved_events = [x for x in new_events if x.get("verification") in approved_verifications]
            approved_rules = [x for x in new_rules if x.get("verification") == "公式PDF照合済み"]
            pending_events = [
                {**x, "reason": x.get("reason") or "自動抽出結果のため、公式PDFとの目視照合が必要"}
                for x in new_events if x.get("verification") not in approved_verifications
            ]
            pending_rules = [
                {**x, "reason": x.get("reason") or "自動抽出結果のため、公式資料との目視照合が必要"}
                for x in new_rules if x.get("verification") != "公式PDF照合済み"
            ]
            if municipality == "水戸市":
                batch_districts = {"カレンダー" + str(i) for i in range(mito_start + 1, mito_start + 4)}
                review_items = [x for x in review_items if not (x.get("source_page") == page_url and x.get("district") in batch_districts)] + new_review + pending_events + pending_rules
            else:
                review_items = [x for x in review_items if x.get("source_page") != page_url] + new_review + pending_events + pending_rules

            if approved_events or approved_rules:
                if municipality == "水戸市":
                    events = [x for x in events if not (x.get("source_page") == page_url and x.get("district") in batch_districts)] + approved_events
                    rules = [x for x in rules if not (x.get("source_page") == page_url and x.get("district") in batch_districts)] + approved_rules
                else:
                    events = [x for x in events if x.get("source_page") != page_url or x.get("verification") in ("公式PDF目視照合済み", "公式テキスト版照合済み")] + approved_events
                    rules = [x for x in rules if x.get("source_page") != page_url or x.get("verification") in ("公式PDF目視照合済み", "公式テキスト版照合済み")] + approved_rules
                row_status = "processed"
            else:
                # 変更後の資料から確定日を得られない場合、古い日付を公開し続けない。
                if municipality == "水戸市":
                    events = [
                        ({**x, "verification": "更新確認待ち"} if x.get("source_page") == page_url and x.get("district") in batch_districts and x.get("verification") not in ("公式PDF目視照合済み", "公式テキスト版照合済み") else x)
                        for x in events
                    ]
                    rules = [
                        ({**x, "verification": "更新確認待ち"} if x.get("source_page") == page_url and x.get("district") in batch_districts else x)
                        for x in rules
                    ]
                else:
                    events = [
                        ({**x, "verification": "更新確認待ち"} if x.get("source_page") == page_url and x.get("verification") not in ("公式PDF目視照合済み", "公式テキスト版照合済み") else x)
                        for x in events
                    ]
                    rules = [
                        ({**x, "verification": "更新確認待ち"} if x.get("source_page") == page_url else x)
                        for x in rules
                    ]
                row_status = "needs_review"

            row.update({
                "status": row_status,
                "date_events": len(approved_events),
                "rule_events": len(approved_rules),
                "pending_date_events": len(pending_events),
                "pending_rule_events": len(pending_rules),
                "review_items": len(new_review) + len(pending_events) + len(pending_rules),
                "processed_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            row.update({"status": "error", "error": str(exc)[:300]})
        finally:
            for asset in assets:
                try:
                    asset["path"].unlink(missing_ok=True)
                except Exception:
                    pass
        status_rows.append(row)

    timestamp = datetime.now(timezone.utc).isoformat()
    STATUS.write_text(json.dumps({"checked_at": timestamp, "pdfs": status_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUTPUT.write_text(json.dumps({
        "updated_at": timestamp,
        "count": len(events),
        "events": events,
        "rules_count": len(rules),
        "rules": rules,
        "review_count": len(review_items),
        "review_items": review_items,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Mito-only importer finished. Imported events:", len(events), "rules:", len(rules), "review:", len(review_items))

if __name__ == "__main__":
    main()