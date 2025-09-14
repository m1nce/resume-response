import argparse
import os
import re
import sys
from pathlib import Path


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1) Dehyphenate only for word-wrapped words (letter -> hyphen -> newline -> lowercase letter)
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    # 2) Preserve dashes in ranges broken by a newline (e.g., "2022-\n2024" or "Aug 2023 –\nMay 2024")
    #    Join lines around a dash/en dash/em dash and keep a single spaced dash.
    text = re.sub(r"\s*([\-–—])\s*\n\s*", r" \1 ", text)

    # 3) Tidy whitespace and newlines
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
_DATE_RANGE_RE = re.compile(rf"^\s*{_MONTH}\s+\d{{4}}\s*[–-]\s*(?:{_MONTH}\s+\d{{4}}|Present|Current)\s*$", re.IGNORECASE)
_LOCATION_RE = re.compile(r"^[A-Za-z .'-]+,\s*[A-Za-z]{2}(?:\s*,\s*[A-Za-z]{2})?$")


def _restructure_education_and_dates(text: str) -> str:
    lines = text.split("\n")

    # Find key section anchors
    def find_line_idx(predicate):
        for i, ln in enumerate(lines):
            if predicate(ln.strip()):
                return i
        return -1

    edu_idx = find_line_idx(lambda s: s.lower() == "education")
    if edu_idx == -1:
        return text

    # Common next headers; extend as needed
    known_headers = {
        "relevant coursework",
        "experience",
        "projects",
        "skills",
        "activities",
        "certifications",
        "awards",
        "publications",
    }
    next_idx = find_line_idx(lambda s: s.lower() in known_headers and lines.index(lines[edu_idx]) < lines.index(s))
    # The above isn't reliable due to index-of by value; do a scan after edu_idx instead
    next_idx = -1
    for i in range(edu_idx + 1, len(lines)):
        s = lines[i].strip().lower()
        if s in known_headers:
            next_idx = i
            break

    if next_idx == -1:
        next_idx = len(lines)

    left_block = lines[edu_idx + 1 : next_idx]

    # Parse left entries (institution + degree blocks)
    entries: list[list[str]] = []
    cur: list[str] = []
    for ln in left_block:
        if ln.strip() == "":
            if cur:
                entries.append(cur)
                cur = []
            continue
        # Skip accidental date/location in left block
        if _DATE_RANGE_RE.match(ln) or _LOCATION_RE.match(ln.strip()):
            continue
        cur.append(ln)
    if cur:
        entries.append(cur)

    # Collect meta pairs (date + optional location) appearing after the left block.
    metas: list[tuple[str, str | None]] = []
    i = next_idx + 1
    while i < len(lines) and len(metas) < len(entries):
        ln = lines[i].strip()
        if _DATE_RANGE_RE.match(ln):
            date_ln = lines[i].strip()
            loc_ln = None
            # Look ahead for a location on next non-empty line
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines) and _LOCATION_RE.match(lines[j].strip()):
                loc_ln = lines[j].strip()
                i = j  # advance to location line
            metas.append((date_ln, loc_ln))
        i += 1

    # If we couldn't confidently pair, leave text untouched
    if not entries or len(metas) != len(entries):
        return text

    # Rebuild section: Education header + paired entries, then keep the next header line
    rebuilt: list[str] = []
    rebuilt.extend(lines[:edu_idx])
    rebuilt.append(lines[edu_idx])  # "Education"
    rebuilt.append("")
    for entry, meta in zip(entries, metas):
        # Preserve the entry block as-is, then add date/location line
        rebuilt.extend(entry)
        date_ln, loc_ln = meta
        if loc_ln:
            rebuilt.append(f"{date_ln} — {loc_ln}")
        else:
            rebuilt.append(date_ln)
        rebuilt.append("")

    # Append the next header (e.g., Relevant Coursework) and the rest of the document,
    # but drop the consumed meta lines from their original place.
    # Determine the end index of consumed meta lines
    consumed_end = next_idx
    consumed = 0
    i = next_idx + 1
    while i < len(lines) and consumed < len(metas):
        if _DATE_RANGE_RE.match(lines[i].strip()):
            consumed += 1
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines) and _LOCATION_RE.match(lines[j].strip()):
                i = j
            consumed_end = i
        i += 1

    # Now append from next_idx to consumed_end, keeping the next header and any blank line after it
    rebuilt.extend(lines[next_idx : consumed_end + 1])
    # Then append the remainder
    rebuilt.extend(lines[consumed_end + 1 :])

    return "\n".join(rebuilt)


def _extract_with_pdfminer(pdf_path: str, max_pages: int | None) -> str:
    try:
        from pdfminer.high_level import extract_text  # type: ignore
    except Exception as e:
        raise RuntimeError(f"pdfminer.six not available: {e}")

    maxpages = max_pages or 0  # 0 means all pages
    return extract_text(pdf_path, maxpages=maxpages) or ""


def _ocr_with_tesseract(pdf_path: str, max_pages: int | None, dpi: int = 300, lang: str = "eng") -> str:
    try:
        from pdf2image import convert_from_path  # type: ignore
        import pytesseract  # type: ignore
    except Exception as e:
        raise RuntimeError(f"OCR dependencies not available: {e}")

    images = convert_from_path(pdf_path, dpi=dpi)
    if max_pages is not None:
        images = images[: max_pages]

    parts: list[str] = []
    for img in images:
        parts.append(pytesseract.image_to_string(img, lang=lang))
    return "\n".join(parts)


def parse_pdf_to_text(
    input_pdf: str,
    *,
    force_ocr: bool = False,
    max_pages: int | None = None,
    min_chars: int = 100,
) -> tuple[str, str]:
    if not os.path.isfile(input_pdf):
        raise FileNotFoundError(f"File not found: {input_pdf}")

    used = ""
    text = ""
    if force_ocr:
        text = _ocr_with_tesseract(input_pdf, max_pages=max_pages)
        used = "ocr"
    else:
        try:
            text = _extract_with_pdfminer(input_pdf, max_pages=max_pages)
            used = "pdfminer"
        except Exception:
            text = ""
        if len(text.strip()) < min_chars:
            text = _ocr_with_tesseract(input_pdf, max_pages=max_pages)
            used = "ocr"

    text = _normalize_text(text)
    if not text:
        raise RuntimeError("No text could be extracted from the PDF.")
    return used, text


def _default_output_path(input_pdf: str) -> str:
    p = Path(input_pdf)
    return str(p.with_suffix(".txt"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse a PDF resume and save as .txt")
    parser.add_argument("input_pdf", help="Path to the input PDF resume")
    parser.add_argument("-o", "--output", help="Path to output .txt (defaults to alongside PDF)")
    parser.add_argument("--force-ocr", action="store_true", help="Force OCR path even if text is extractable")
    parser.add_argument("--max-pages", type=int, default=None, help="Limit number of pages to process")
    parser.add_argument("--min-chars", type=int, default=100, help="Threshold to trigger OCR fallback")
    parser.add_argument("--quiet", action="store_true", help="Reduce stdout/stderr messages")

    args = parser.parse_args(argv)

    try:
        used, text = parse_pdf_to_text(
            args.input_pdf,
            force_ocr=args.force_ocr,
            max_pages=args.max_pages,
            min_chars=args.min_chars,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    out_path = args.output or _default_output_path(args.input_pdf)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        print(f"Failed to write output: {e}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"Saved text to: {out_path}", file=sys.stderr)
        print(f"Method: {used}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
