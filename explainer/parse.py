"""Split a policy wording PDF into clauses, keeping track of which section
each clause sits in.

That section matters more than anything else here. "Dental treatment" shows
up in a policy three times: in Definitions (what the words mean), in Coverage
(what's paid for) and in an Exclusions list (what isn't). A chunker that
cuts every 500 tokens throws that away and the model ends up quoting a
definition as if it were a promise to pay.

Indian policy wordings follow the IRDAI layout closely enough to rely on:
  A. Preamble / B. Definitions / C. Benefits / D. Exclusions / E. Terms
(home policies use "Clause A ... Clause L" with similar titles), with
numbered clauses inside each section.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import fitz

SECTION = re.compile(r"^(?:Clause\s+)?([A-L])[.:]\s+([A-Z][A-Za-z&(),'’/\- ]{3,90})$")
CLAUSE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.?\s+(?=[A-Z(])")
EXCL_CODE = re.compile(r"\(Code\s*-\s*(Excl\d+)\)", re.I)
ANNEX = re.compile(r"^(ANNEXURE|Annexure|TABLE OF BENEFITS|List\s+[IVX]+\b|Standard Special Clause)", re.I)
SUBHEAD = re.compile(r"^(STANDARD|SPECIFIC|OPTIONAL)\s+(DEFINITIONS|EXCLUSIONS|GENERAL TERMS|TERMS|COVERS?)", re.I)

MAX_WORDS = 230


@dataclass
class Clause:
    policy_id: str
    clause_id: str      # "D.Excl03", "C.1.1", "B.14"
    section: str        # "Exclusions", "Coverage", ...
    kind: str           # definition | coverage | exclusion | waiting_period | condition | list | other
    title: str
    page: int
    text: str

    def to_dict(self):
        return asdict(self)


def _kind_for(title: str) -> str:
    t = title.lower()
    if "definition" in t:
        return "definition"
    if "exclusion" in t or "do not cover" in t:
        return "exclusion"
    if any(w in t for w in ("benefit", "cover", "insured event", "additional")):
        return "coverage"
    if any(w in t for w in ("term", "condition", "clause", "cancell", "grievance", "claim", "change", "waiver", "detail")):
        return "condition"
    if "preamble" in t or "this policy" in t:
        return "preamble"
    return "other"


def _section_name(kind: str, title: str) -> str:
    return {
        "definition": "Definitions", "exclusion": "Exclusions", "coverage": "Coverage",
        "condition": "Terms and conditions", "preamble": "Preamble",
    }.get(kind, title.title())


def _lines(pdf: Path) -> list[tuple[int, str]]:
    doc = fitz.open(pdf)
    pages = [[ln.strip() for ln in p.get_text().splitlines()] for p in doc]
    # running headers and footers repeat on most pages; drop any line that does
    counts = Counter(re.sub(r"\d+", "#", ln) for pg in pages for ln in set(pg) if ln)
    boiler = {k for k, v in counts.items() if v >= max(3, len(pages) * 0.4)}
    out = []
    for pno, pg in enumerate(pages, start=1):
        if any(ln.lower() in ("contents", "table of contents") for ln in pg):
            continue  # a table of contents looks like headings but isn't
        for ln in pg:
            if not ln or re.sub(r"\d+", "#", ln) in boiler:
                continue
            if re.match(r"^page\s+\d+\s+of\s+\d+$", ln, re.I):
                continue
            out.append((pno, ln))
    return out


def parse_policy(policy_id: str, pdf: Path) -> list[Clause]:
    lines = _lines(pdf)
    clauses: list[Clause] = []
    sec_letter, sec_title, kind = "A", "Preamble", "preamble"
    cur: dict | None = None
    seen_body = False  # skip the table of contents at the start

    def flush():
        nonlocal cur
        if cur and len(" ".join(cur["text"]).split()) >= 6:
            text = re.sub(r"\s+", " ", " ".join(cur["text"])).strip()
            k = cur["kind"]
            if k == "exclusion" and re.search(r"waiting period", text, re.I) \
                    and re.search(r"\b\d+\s*(days|months|years)\b|\b(thirty|twenty-four|forty-eight)\b", text, re.I):
                k = "waiting_period"
            clauses.append(Clause(policy_id, cur["id"], cur["section"], k, cur["title"], cur["page"], text))
        cur = None

    for pno, ln in lines:
        m = SECTION.match(ln)
        # sections run A, B, C... in order. "A. Cancellation by You" inside the
        # terms section is a sub-heading, not a new section, and is skipped here
        expected = chr(ord(sec_letter) + 1) if len(sec_letter) == 1 else None
        first = m.group(2).split()[0] if m else ""
        is_heading = bool(m) and (ln.startswith("Clause") or (first.isupper() and len(first) >= 4))
        if is_heading and (m.group(1) == expected or not seen_body):
            # contents pages list "Clause C: Home Building Cover 6"; real headings have no page number
            flush()
            seen_body = True
            sec_letter, sec_title = m.group(1), m.group(2).strip()
            kind = _kind_for(sec_title)
            cur = {"id": f"{sec_letter}", "section": _section_name(kind, sec_title), "kind": kind,
                   "title": sec_title, "page": pno, "text": []}
            continue
        if not seen_body:
            continue
        if ANNEX.match(ln):
            flush()
            sec_letter, sec_title, kind = "Annex", ln.strip(), "list"
            cur = {"id": f"Annex-{len(clauses)}", "section": "Annexures", "kind": "list",
                   "title": ln.strip()[:60], "page": pno, "text": [ln]}
            continue
        if SUBHEAD.match(ln):
            flush()
            cur = {"id": sec_letter, "section": _section_name(kind, sec_title), "kind": kind,
                   "title": ln.title(), "page": pno, "text": []}
            continue
        c = CLAUSE.match(ln)
        if c and kind != "list":
            flush()
            num = c.group(1)
            title = re.split(r"[:.–-]\s", ln[c.end():], maxsplit=1)[0][:70]
            cur = {"id": f"{sec_letter}.{num}", "section": _section_name(kind, sec_title), "kind": kind,
                   "title": title, "page": pno, "text": [ln]}
            continue
        if cur is None:
            cur = {"id": sec_letter, "section": _section_name(kind, sec_title), "kind": kind,
                   "title": sec_title, "page": pno, "text": []}
        code = EXCL_CODE.search(ln)
        if code and cur["kind"] == "exclusion":
            real_text = [t for t in cur["text"] if not re.fullmatch(r"\d{1,2}\.?", t)]
            if real_text and "Code" not in " ".join(cur["text"][:2]):
                # a new coded exclusion that doesn't start with a number
                flush()
                cur = {"id": "", "section": "Exclusions", "kind": "exclusion",
                       "title": ln.split("(")[0].strip(" :")[:70], "page": pno, "text": []}
            elif real_text and "Code" in " ".join(cur["text"][:2]) and not cur["id"].endswith(code.group(1)):
                flush()
                cur = {"id": "", "section": "Exclusions", "kind": "exclusion",
                       "title": ln.split("(")[0].strip(" :")[:70], "page": pno, "text": []}
            cur["id"] = f"{sec_letter}.{code.group(1)}"
        cur["text"].append(ln)
    flush()

    # split oversized clauses but keep the id, so a citation still points somewhere real
    out: list[Clause] = []
    for cl in clauses:
        # some wordings tuck the glossary inside the opening clause ("Special meaning of certain words")
        if cl.kind == "preamble" and re.search(r"definition|meaning of (certain )?words", cl.title, re.I):
            cl = Clause(cl.policy_id, cl.clause_id, "Definitions", "definition", cl.title, cl.page, cl.text)
        words = cl.text.split()
        if len(words) <= MAX_WORDS:
            out.append(cl)
            continue
        for i, start in enumerate(range(0, len(words), MAX_WORDS - 30)):
            piece = " ".join(words[start:start + MAX_WORDS])
            out.append(Clause(cl.policy_id, cl.clause_id, cl.section, cl.kind,
                              cl.title + (f" (part {i + 1})" if i else ""), cl.page, piece))
    return out
