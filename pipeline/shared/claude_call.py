"""Every Claude request in the pipeline goes through create(), so model rules live in one place.

claude-sonnet-4-5 and claude-haiku-4-5 were retired on 2026-11-30 (404 from the API). Their
successors differ in ways that break old request code:
  - Sonnet 5.5 / Haiku 5.5 reject a non-default temperature/top_p/top_k (400). The calls that
    sent temperature=0 now rely on the prompt and the code's own checks for consistency.
  - Both think by default, and thinking counts against max_tokens, so a call with a small
    max_tokens could come back cut short. The retired models ran without thinking; to keep the
    same behavior and cost, thinking is turned off here ('between_tools' on Sonnet 5.5, which
    rejects 'disabled'; 'disabled' on Haiku 5.5). A call that wants thinking passes its own.
  - Callers read response.content[0].text, so text blocks are moved ahead of any thinking block.
  - A retired ID still set in .env (VALIDATION_MODEL, RESEARCH_MODEL ...) is mapped forward.
"""
from __future__ import annotations

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
RETIRED = {"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU, "claude-haiku-4-5-20251001": HAIKU}


def model(m: str | None) -> str:
    return RETIRED.get(m or "", m or SONNET)


def create(client, **kw):
    kw["model"] = model(kw.get("model"))
    for k in ("temperature", "top_p", "top_k"):
        kw.pop(k, None)
    if "thinking" not in kw:
        if kw["model"].startswith("claude-sonnet-5-5"):
            kw["thinking"] = {"type": "between_tools"}
        elif kw["model"].startswith("claude-haiku-5-5"):
            kw["thinking"] = {"type": "disabled"}
    resp = client.messages.create(**kw)
    # Callers read response.content[0].text. With thinking on, a thinking block comes first: put the
    # text blocks first so that still works (the other blocks are kept after them).
    if resp.content and getattr(resp.content[0], "type", "") != "text":
        resp.content = ([b for b in resp.content if getattr(b, "type", "") == "text"]
                        + [b for b in resp.content if getattr(b, "type", "") != "text"])
    return resp
