# Policy Explainer

Ask "is this covered?" about a real Indian insurance policy and get back a verdict (yes, no, unclear, or not in this policy), the clause it rests on, and any exclusion or waiting period that gets in the way. Every answer is a fixed JSON shape, so it could sit behind a claims desk or a chatbot without anyone parsing prose.

It works on three public policy wordings from one insurer: a health policy (Arogya Sanjeevani), a personal accident policy (Saral Suraksha Bima) and a home policy (Bharat Griha Raksha). It runs on a laptop with no API key. With `ANTHROPIC_API_KEY` set, Claude makes the call instead, with the same retrieved clauses and the same output schema.

![Cosmetic surgery: not covered, with the exclusion clause and a Hindi summary](docs/images/cosmetic-no-hindi.png)

## Why this is harder than normal RAG

A word like "dental" shows up in a health policy three times: in Definitions (what the word means), under Benefits (what gets paid) and in an Exclusions list (what doesn't). If you cut the PDF every 500 tokens, you lose track of which is which, and the answer ends up quoting a definition as if it were a promise to pay.

So the parser keeps the policy's own structure. IRDAI-format wordings follow a set layout (A. Preamble, B. Definitions, C. Benefits, D. Exclusions, E. Terms; home policies use "Clause A" to "Clause L"). Every chunk is one numbered clause, and it carries its section and a kind: `coverage`, `exclusion`, `waiting_period`, `definition`, `condition`. Exclusion codes like `Excl08` are kept as clause ids, because a claims person would cite them the same way.

## How it decides

```mermaid
flowchart LR
    Q[Question] --> R[Hybrid retrieval<br/>BM25 + bge-small, fused]
    R --> X[Cross-encoder rerank]
    Q --> L[Topic words<br/>'war', 'hernia', 'TV']
    L --> E[Match against every<br/>exclusion and cover item]
    X --> D{Decide}
    E --> D
    D -->|exclusion matches<br/>at least as well as a cover| N[no<br/>or unclear if it's a waiting period]
    D -->|exclusion has an exception<br/>the question meets| Y2[yes, with the condition]
    D -->|only a cover matches| Y[yes]
    D -->|mentioned, but neither| U[unclear]
    D -->|nothing| O[not_in_document]
```

The first version leaned only on the reranker, and it got 52% of verdicts right. The problem was exclusion lists. A personal accident policy puts war, suicide, intoxication, flying and criminal acts in one long paragraph. Scored as one block against "Are injuries caused by war covered?", the reranker preferred a cover clause about injuries. Two changes fixed most of it:

- Exclusion clauses are cut into their list items, and every item in the policy is checked on every question (a policy has only 15 to 100 of them, so that's cheap). An exclusion can't be missed just because retrieval didn't surface it.
- Plain topic-word overlap, IDF-weighted, sits alongside the reranker. The reranker is good at "which clause is about this?" and bad at telling a cover apart from an exclusion of the same thing. Word overlap is blunt but predictable: if the question says "war" and an exclusion item says "war", that item applies.

Exclusions often carve out exceptions ("joint replacement, unless arising from accident"). When the question meets the exception, the answer is a yes with that exception shown as the condition. Waiting periods give "unclear", because the answer depends on how long the policy has been running, which the question rarely says.

| | Offline (default) | Claude |
|---|---|---|
| Needs | nothing | `ANTHROPIC_API_KEY` |
| Decides by | the rules above | reading the retrieved clauses, forced tool call with the same schema |
| Citations | always real clauses | any clause id it returns that wasn't retrieved is dropped |
| Hindi | fixed templates with the clause id filled in | Claude writes the Hindi summary |

![Hernia surgery in year one: unclear, because of the waiting period](docs/images/waiting-period.png)

## Hindi

Turn on "Also answer in Hindi" and the verdict summary also appears in Hindi. Clause text stays in English on purpose, since the English wording is the legally binding one and a translated clause isn't something anyone can check against the PDF.

I first tried a small offline translation model (opus-mt-en-hi). Asked to translate "Treatment for dental problems is covered only if it follows an accident", it produced Hindi that says the treatment *stops* if there's an accident, which is the opposite of what a customer needs to hear. So offline Hindi uses fixed templates per verdict, with the clause id filled in. They're less flexible, but they don't change the meaning.

## Evaluation

33 questions across the three policies, written by me against the PDFs. Each has the verdict a careful reader would give and the clause it rests on. Some accept two verdicts (cataract surgery is "yes" or "unclear", because of a waiting period), and 5 are about things the policy has nothing to say about (a stolen car under a health policy). `python -m evals.run_eval` scores it.

| Metric | Offline |
|---|---|
| Verdict accuracy | **85%** (28/33) |
| Right clause cited (answerable questions) | 85% |
| Out-of-scope questions refused | 80% (4/5) |
| Out-of-scope questions answered "yes" | **0** |
| Answerable questions wrongly refused | 8% |
| By policy: health / accident / home | 92% / 90% / 73% |
| Time per question (i3 laptop, CPU) | ~11 s |

The one I care about most is the zero: on questions the policy doesn't cover, it never said "covered". The one out-of-scope miss says "unclear" for third party liability on a car, because the home policy's terrorism endorsement does use the phrase "third party liability" (to exclude it). That's a fair outcome, and there's a test that it never becomes a yes.

What it still gets wrong:

- "I got injured while paragliding": the exclusion says "para-gliding", which splits into two words, so the topic word doesn't match and it says not in document.
- "Is damage I caused deliberately covered?": the exclusion says "deliberate, wilful or intentional act", and "caused deliberately" loses to the general "What we cover" clause. Simple stemming doesn't bridge "deliberately" and "deliberate".
- "Will the policy pay rent while my house is being repaired?": the cover exists (C.6), but "rent" and "repair" each match too weakly to clear the bar.

**Be fair about these numbers.** I wrote the questions and tuned the rules while looking at the same questions, so 85% is an optimistic number for unseen questions. The structure (clause-level parsing, every exclusion checked, refusal over guessing) is what carries over. The Claude path hasn't been scored yet because I don't have a key on this machine. `python -m evals.run_eval --engine claude` runs the same eval once one is set.

![Laptop theft under a personal accident policy: not in this policy](docs/images/out-of-scope.png)

## Run it

```
pip install -r requirements.txt
python scripts/download_policies.py
streamlit run ui/app.py
```

The first run downloads two small models (bge-small and a MiniLM reranker, about 150 MB together) and caches each policy's embeddings in `data/cache/`.

```
python -m pytest -q              # 15 tests
python -m evals.run_eval         # the 33-question eval
```

## Output shape

```json
{
  "verdict": "no",
  "summary": "Not covered. F.5 lists this as an exclusion.",
  "covering_clause": null,
  "exclusions": [{"clause_id": "F.5", "section": "Exclusions", "page": 9,
                  "quote": "Loss, damage or destruction to any electrical/electronic machine ... short circuiting ..."}],
  "conditions": [],
  "confidence": "high",
  "summary_hi": null
}
```

![TV damaged by a short circuit: excluded under F.5](docs/images/tv-short-circuit.png)

## Project layout

```
explainer/
  parse.py      PDF -> clauses with section, kind and page
  retrieve.py   BM25 + embeddings + reranker, exclusion items, topic-word overlap
  checker.py    offline rules and the Claude path, both return Eligibility
  schema.py     the output shape (pydantic) and the tool Claude must fill in
evals/          33 questions and the scorer
ui/app.py       Streamlit app
scripts/        policy download, README screenshots
tests/          parser, exception handling, refusals, Hindi templates
```

## Limits

- It answers from the policy wording only. It doesn't know your sum insured, your plan variant or your policy schedule, and a real claim depends on all of those.
- The parser is built for IRDAI-style wordings. A policy with a very different layout would need its section patterns adjusted.
- This is a portfolio project, not advice. Ask the insurer before you rely on a verdict.

## Resume line

Built a policy Q&A tool over three public Indian insurance wordings that returns a structured yes/no/unclear verdict with the exact clause, checking every exclusion item and refusing out-of-scope questions; 85% verdict accuracy and zero false "covered" answers on a 33-question eval, with Hindi summaries and a Claude path behind the same schema.
