import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "data" / "policies"
CACHE = ROOT / "data" / "cache"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

# Three public policy wordings, all from the insurer's own site. They aren't
# committed; scripts/download_policies.py fetches them into data/policies/.
CATALOG = {
    "arogya-sanjeevani": {
        "name": "Arogya Sanjeevani (health)",
        "insurer": "Go Digit General Insurance",
        "uin": "GODHLIP24179V022324",
        "url": "https://www.godigit.com/content/dam/godigit/directportal/en/downloads/health/policy-wordings-arogya-sanjeevani-policy-go-digit.pdf",
    },
    "saral-suraksha-bima": {
        "name": "Saral Suraksha Bima (personal accident)",
        "insurer": "Go Digit General Insurance",
        "uin": "GODPAIP21616V012021",
        "url": "https://www.godigit.com/content/dam/godigit/directportal/en/downloads/health/saral-suraksha-bima-go-digit-policy-wordings.pdf",
    },
    "bharat-griha-raksha": {
        "name": "Bharat Griha Raksha (home)",
        "insurer": "Go Digit General Insurance",
        "uin": "IRDAN158RP0081V01202021",
        "url": "https://www.godigit.com/content/dam/godigit/directportal/en/downloads/property/Go%20Digit,%20Bharat%20Griha%20Raksha.pdf",
    },
}


def llm_mode() -> str:
    forced = os.getenv("EXPLAINER_LLM")
    if forced:
        return forced
    return "claude" if os.getenv("ANTHROPIC_API_KEY") else "offline"
