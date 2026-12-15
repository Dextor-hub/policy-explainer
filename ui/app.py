"""Streamlit front end.  Run:  streamlit run ui/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from explainer import config  # noqa: E402
from explainer.checker import check  # noqa: E402
from explainer.retrieve import get_index  # noqa: E402

st.set_page_config(page_title="Policy Explainer", layout="wide")

BADGE = {
    "yes": ("Covered", "#1f7a46", "#e4f5ea"),
    "no": ("Not covered", "#a12626", "#fbe7e7"),
    "unclear": ("Unclear", "#8a5a00", "#fff4dc"),
    "not_in_document": ("Not in this policy", "#43505e", "#eceff3"),
}
EXAMPLES = {
    "arogya-sanjeevani": ["Is dental covered after an accident?", "Is cosmetic surgery covered?",
                          "Are pre-existing diseases covered from day one?", "Will it pay my child's school fees?"],
    "saral-suraksha-bima": ["Is death in a road accident covered?", "Is self-inflicted injury covered?",
                            "Is my laptop covered if it gets stolen?"],
    "bharat-griha-raksha": ["Is my house covered for flood damage?", "My TV was damaged by a short circuit. Is that covered?",
                            "Will the policy pay rent while my house is being repaired after a fire?"],
}

st.markdown("""
<style>
.badge {display:inline-block;padding:6px 14px;border-radius:16px;font-weight:600;font-size:15px}
.clause {border-left:4px solid #c9d2dc;padding:8px 12px;margin:6px 0;background:#fafbfc;font-size:14px}
.clause.excl {border-left-color:#d9534f}
.clause.cover {border-left-color:#2e8b57}
.meta {color:#5d6b7a;font-size:12.5px;margin-bottom:4px}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Policy")
    policy_id = st.selectbox("Policy wording", list(config.CATALOG),
                             format_func=lambda p: config.CATALOG[p]["name"])
    info = config.CATALOG[policy_id]
    st.caption(f"{info['insurer']} · UIN {info['uin']}")
    st.markdown(f"[Original PDF]({info['url']})")
    hindi = st.toggle("Also answer in Hindi", value=False,
                      help="The verdict summary is shown in Hindi too. Clauses stay in English because that wording is the binding one.")
    st.caption(f"Engine: **{config.llm_mode()}**" +
               ("" if config.llm_mode() == "claude" else " (set ANTHROPIC_API_KEY to use Claude)"))
    with st.expander("How the policy was split"):
        idx = get_index(policy_id)
        counts = {}
        for c in idx.clauses:
            counts[c.kind] = counts.get(c.kind, 0) + 1
        st.write(counts)

st.title("Policy Explainer")
st.caption("Ask whether something is covered. You get a verdict, the clause behind it, and any exclusions that apply.")

if "q" not in st.session_state:
    st.session_state.q = EXAMPLES[policy_id][0]
cols = st.columns(len(EXAMPLES[policy_id]))
for col, ex in zip(cols, EXAMPLES[policy_id]):
    if col.button(ex, use_container_width=True):
        st.session_state.q = ex

q = st.text_input("Your question", key="q")
if q:
    with st.spinner("Reading the policy..."):
        r = check(q, policy_id, hindi=hindi)
    label, fg, bg = BADGE[r.verdict]
    st.markdown(f'<span class="badge" style="color:{fg};background:{bg}">{label}</span> '
                f'<span class="meta">confidence: {r.confidence} · engine: {r.engine}</span>', unsafe_allow_html=True)
    st.write(r.summary)
    if r.summary_hi:
        st.write(r.summary_hi)

    left, right = st.columns(2)
    with left:
        st.subheader("Clause that covers it")
        if r.covering_clause:
            c = r.covering_clause
            st.markdown(f'<div class="clause cover"><div class="meta">{c.clause_id} · {c.section} · page {c.page}</div>{c.quote}</div>',
                        unsafe_allow_html=True)
        else:
            st.caption("None found.")
        if r.conditions:
            st.subheader("Conditions")
            for cond in r.conditions:
                st.markdown(f"- {cond}")
    with right:
        st.subheader("Exclusions and waiting periods")
        if r.exclusions:
            for c in r.exclusions:
                st.markdown(f'<div class="clause excl"><div class="meta">{c.clause_id} · {c.section} · page {c.page}</div>{c.quote}</div>',
                            unsafe_allow_html=True)
        else:
            st.caption("None that match.")
    with st.expander("Raw JSON"):
        st.json(r.model_dump())
