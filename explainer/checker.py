"""Is this covered? Returns an Eligibility object, never free text.

offline engine (default, no key needed)
    Retrieves clauses, then decides from what kind of clause matched:
    a coverage clause on its own -> yes; a matching exclusion -> no, unless
    the exclusion carves out an exception the question meets ("unless
    arising from accident" + a question about an accident) -> yes with a
    condition; nothing relevant enough -> not_in_document. It's a heuristic,
    and the eval numbers in the README say how far it gets.

claude engine (ANTHROPIC_API_KEY set)
    Same retrieved clauses, but Claude reads them and fills in a forced tool
    call with the same schema. Any clause id it returns that wasn't in the
    retrieved set is thrown away, so it can't cite a clause it made up.
"""
from __future__ import annotations

import re

from . import config
from .retrieve import Scored, get_index, lexical_hits
from .schema import CLAUDE_TOOL, ClauseRef, Eligibility

# reranker scores (ms-marco MiniLM logits); tuned on the dev questions
RELEVANT = 0.0       # below this the clause is about something else

EXCEPTION = re.compile(
    r"\b(unless|except(?:ing)?|other than|but (?:will|shall) be covered|provided that|however)\b[^.;]{0,140}", re.I)
TRIGGERS = {
    "accident": re.compile(r"accident|injur|fell|fall|crash|collision", re.I),
    "hospitalisation": re.compile(r"hospital|admit|admission|in-?patient", re.I),
    "malignancy": re.compile(r"cancer|malignan", re.I),
    "fire": re.compile(r"fire|burn", re.I),
}


def _ref(s: Scored) -> ClauseRef:
    c = s.clause
    quote = c.text if len(c.text) < 600 else c.text[:600].rsplit(" ", 1)[0] + " ..."
    return ClauseRef(clause_id=c.clause_id, section=c.section, page=c.page, quote=quote)


def _exception_met(clause_text: str, question: str) -> str | None:
    """If the exclusion says 'unless X' and the question is about X, return X."""
    for m in EXCEPTION.finditer(clause_text):
        carve = m.group(0)
        for name, rx in TRIGGERS.items():
            if rx.search(carve) and rx.search(question):
                return carve.strip()
    return None


LEX_MIN = 0.45   # share of the question's (IDF-weighted) topic words a clause must contain


def offline_check(question: str, policy_id: str, hits: list[Scored]) -> Eligibility:
    """Decide from which kind of clause the question's topic shows up in.

    Two signals: the reranker score from retrieval, and plain topic-word
    overlap with each exclusion / cover item (see retrieve.lexical_hits).
    An exclusion that matches at least as well as any cover wins, unless it
    carves out an exception the question meets. A waiting period makes the
    answer "unclear": it depends on how long the policy has been running.
    """
    index = get_index(policy_id)
    base = dict(question=question, policy_id=policy_id, engine="offline")
    by_id = {h.clause.clause_id: h for h in hits}

    ex = [h for h in lexical_hits(index, question, ("exclusion", "waiting_period"), use_anchor=True) if h.overlap >= LEX_MIN]
    cov = [h for h in lexical_hits(index, question, ("coverage",)) if h.overlap >= LEX_MIN]
    other = [h for h in lexical_hits(index, question, ("definition", "condition", "other"))
             if h.overlap >= LEX_MIN]
    ce_cover = next((h for h in hits if h.clause.kind == "coverage" and h.score >= RELEVANT), None)
    ce_excl = [h for h in hits if h.clause.kind in ("exclusion", "waiting_period") and h.score >= RELEVANT]

    def ref(clause, piece=""):
        # a short matched item ("Hernia of all types") needs its heading for context
        if piece and len(piece) >= 80:
            quote = piece
        elif piece and piece not in clause.text[:500]:
            quote = f"{clause.title.rstrip(':')}: ... {piece}"
        else:
            quote = clause.text
        if len(quote) > 600:
            quote = quote[:600].rsplit(" ", 1)[0] + " ..."
        return ClauseRef(clause_id=clause.clause_id, section=clause.section, page=clause.page, quote=quote)

    # strongest exclusion item: lexical first, reranker as a fallback
    excl_items = [(h.clause, h.piece, h.overlap) for h in ex] + [(h.clause, h.snippet, 0.5) for h in ce_excl]
    cover_items = [(h.clause, h.piece, h.overlap) for h in cov]
    if ce_cover:
        cover_items.append((ce_cover.clause, ce_cover.snippet, 0.5 + min(ce_cover.score, 5) / 10))
    excl_items.sort(key=lambda x: -x[2])
    cover_items.sort(key=lambda x: -x[2])
    best_ex = excl_items[0] if excl_items else None
    best_cov = cover_items[0] if cover_items else None

    seen, excl_refs = set(), []
    for c, piece, score in excl_items:
        if best_ex and score < 0.75 * best_ex[2]:
            continue   # weak partial matches are noise next to the one that applies
        if c.clause_id not in seen:
            seen.add(c.clause_id)
            excl_refs.append(ref(c, piece))
    excl_refs = excl_refs[:3]

    if best_ex and (not best_cov or best_ex[2] >= best_cov[2] - 0.05):
        clause, piece, _ = best_ex
        carve = _exception_met(piece or clause.text, question)
        if carve:
            return Eligibility(**base, verdict="yes", confidence="medium",
                               summary=f"Covered, because {clause.clause_id} makes an exception that fits your case.",
                               summary_hi=f"हाँ, कवर है, क्योंकि क्लॉज़ {clause.clause_id} में आपकी स्थिति के लिए छूट दी गई है।",
                               covering_clause=ref(best_cov[0], best_cov[1]) if best_cov else None,
                               exclusions=excl_refs, conditions=[f'Exception in {clause.clause_id}: "{carve}"'])
        if clause.kind == "waiting_period":
            return Eligibility(**base, verdict="unclear", confidence="medium",
                               summary=f"It depends on how long you've held the policy: {clause.clause_id} "
                                       "puts this under a waiting period.",
                               summary_hi=f"यह इस पर निर्भर है कि पॉलिसी कितने समय से चल रही है: क्लॉज़ "
                                          f"{clause.clause_id} में इसके लिए प्रतीक्षा अवधि (waiting period) है।",
                               covering_clause=ref(best_cov[0], best_cov[1]) if best_cov else None,
                               exclusions=excl_refs,
                               conditions=[f"Waiting period in {clause.clause_id} must be over"])
        return Eligibility(**base, verdict="no", confidence="high" if best_ex[2] >= 0.7 else "medium",
                           summary=f"Not covered. {clause.clause_id} lists this as an exclusion.",
                           summary_hi=f"कवर नहीं है। क्लॉज़ {clause.clause_id} में इसे बाहर रखा गया है (exclusion)।",
                           exclusions=excl_refs)

    if best_cov:
        clause, piece, score = best_cov
        conds = [f"Check {r.clause_id}, which may limit this" for r in excl_refs]
        return Eligibility(**base, verdict="yes", confidence="high" if score >= 0.7 and not conds else "medium",
                           summary=f"Covered under {clause.clause_id} ({clause.title.rstrip(':')})."
                                   + (" Subject to the conditions listed." if conds else ""),
                           summary_hi=f"हाँ, यह क्लॉज़ {clause.clause_id} के तहत कवर है।"
                                      + (" नीचे दी गई शर्तें लागू हो सकती हैं।" if conds else ""),
                           covering_clause=ref(clause, piece), exclusions=excl_refs, conditions=conds)

    if other or (hits and hits[0].score >= RELEVANT):
        return Eligibility(**base, verdict="unclear", confidence="low",
                           summary="The policy mentions this, but not in a clause that clearly grants or excludes "
                                   "cover. Read the clauses below or ask the insurer.",
                           summary_hi="पॉलिसी में इसका ज़िक्र है, लेकिन किसी क्लॉज़ में साफ़ तौर पर कवर या बाहर नहीं लिखा है। "
                                      "नीचे दिए क्लॉज़ पढ़ें या बीमा कंपनी से पूछें।",
                           exclusions=[ref(h.clause, h.piece) for h in other[:3]])

    return Eligibility(**base, verdict="not_in_document", confidence="high",
                       summary="This policy wording doesn't say anything about that, so I can't tell you it's "
                               "covered. Check with the insurer before relying on it.",
                       summary_hi="इस पॉलिसी में इसके बारे में कुछ नहीं लिखा है, इसलिए मैं नहीं कह सकता कि यह कवर है। "
                                  "भरोसा करने से पहले बीमा कंपनी से पूछ लें।")


def claude_check(question: str, policy_id: str, hits: list[Scored], hindi: bool) -> Eligibility:
    import anthropic

    client = anthropic.Anthropic()
    by_id = {}
    blocks = []
    for h in hits:
        c = h.clause
        by_id.setdefault(c.clause_id, h)
        blocks.append(f"<clause id=\"{c.clause_id}\" section=\"{c.section}\" kind=\"{c.kind}\" page=\"{c.page}\">\n"
                      f"{c.text}\n</clause>")
    system = (
        "You check insurance coverage questions against policy wording. Use only the clauses given. "
        "Exclusions and waiting periods override coverage unless the exclusion itself makes an exception. "
        "If the clauses don't address the question, the verdict is not_in_document; never guess. "
        "If they address it but leave the answer open, the verdict is unclear. "
        "Cite clause ids exactly as given. Write the summary for a customer, in two sentences at most."
        + (" Also write summary_hi: the same summary in simple Hindi (Devanagari)." if hindi else "")
    )
    msg = client.messages.create(
        model=config.CLAUDE_MODEL, max_tokens=800, system=system,
        tools=[CLAUDE_TOOL], tool_choice={"type": "tool", "name": "record_eligibility"},
        messages=[{"role": "user", "content": "\n\n".join(blocks) + f"\n\nQuestion: {question}"}],
    )
    out = next(b.input for b in msg.content if b.type == "tool_use")
    cover = by_id.get(out.get("covering_clause_id") or "")
    excl = [by_id[i] for i in out.get("exclusion_clause_ids", []) if i in by_id]  # drop invented ids
    return Eligibility(question=question, policy_id=policy_id, engine="claude",
                       verdict=out["verdict"], summary=out["summary"], confidence=out["confidence"],
                       covering_clause=_ref(cover) if cover else None,
                       exclusions=[_ref(h) for h in excl], conditions=out.get("conditions", []),
                       summary_hi=out.get("summary_hi") if hindi else None)


def check(question: str, policy_id: str, hindi: bool = False, engine: str | None = None) -> Eligibility:
    engine = engine or config.llm_mode()
    hits = get_index(policy_id).search(question)
    if engine == "claude":
        return claude_check(question, policy_id, hits, hindi)
    result = offline_check(question, policy_id, hits)
    if not hindi:
        result.summary_hi = None
    return result
