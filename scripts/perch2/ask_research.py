#!/usr/bin/env python3
# ruff: noqa: DOC201
"""Ask an external research model (OpenAI ``gpt-6-sol``, web search, high reasoning effort).

Used to prioritise or generate experiments for the fast-mode hill-climb. Follows the access
pattern of the NatureLM-audio v1.5 tooling (key ``openai_api_key`` in the project's
``secrets.yml``; plain HTTPS via ``requests``), but calls the Responses API so the model can
search the web. The answer and its sources are saved under ``runs/perch2/fast/research/``.

Usage:
    python3 scripts/perch2/ask_research.py <slug> "<question>" [--effort high] [--no-web]
    echo "<question>" | python3 scripts/perch2/ask_research.py <slug> -

Privacy: the question is sent to an outside service. Keep it about methods and public
literature; do not include names, internal paths, credentials or unpublished results beyond
what is needed to pose the question.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests
import yaml

SECRETS = "/home/{user}/esp-research/projects/NatureLM-audio-data-synth/secrets.yml"
API = "https://api.openai.com/v1/responses"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs/perch2/fast/research"
)
SYSTEM = (
    "You are a research assistant for a machine-learning team working on bioacoustic audio "
    "classification. Search the web for primary sources (papers, official docs, code) and answer "
    "precisely. Separate what the sources state from your own inference, give concrete numbers and "
    "settings where they exist, say when evidence is weak or conflicting, and list the sources "
    "you relied on with URLs. Be concise: lead with the answer, then the evidence."
)


def ask(question: str, model: str, effort: str, web: bool, max_tokens: int, timeout: int) -> dict:
    key = yaml.safe_load(open(SECRETS.format(user=os.environ["USER"])))["openai_api_key"]
    payload = {
        "model": model,
        "instructions": SYSTEM,
        "input": question,
        "reasoning": {"effort": effort},
        "max_output_tokens": max_tokens,
    }
    if web:
        payload["tools"] = [{"type": "web_search"}]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = ""
    for attempt in range(4):
        r = requests.post(API, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        last = f"{r.status_code}: {r.text[:400]}"
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * 2**attempt)
            continue
        break
    raise RuntimeError(f"research API call failed ({last})")


def extract(body: dict) -> tuple[str, list[str]]:
    """Return the answer text and the cited URLs from a Responses API body."""
    texts, urls = [], []
    for item in body.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                texts.append(part.get("text", ""))
                for ann in part.get("annotations", []) or []:
                    if ann.get("url") and ann["url"] not in urls:
                        urls.append(ann["url"])
    return "\n".join(texts).strip(), urls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug", help="short name for the saved answer file")
    ap.add_argument("question", help="the question, or '-' to read it from stdin")
    ap.add_argument("--model", default="gpt-6-sol")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--max-output-tokens", type=int, default=12000)
    ap.add_argument("--timeout", type=int, default=1500)
    a = ap.parse_args()
    question = sys.stdin.read() if a.question == "-" else a.question
    t0 = time.time()
    body = ask(question, a.model, a.effort, not a.no_web, a.max_output_tokens, a.timeout)
    text, urls = extract(body)
    usage = body.get("usage", {})
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{a.slug}.md")
    with open(path, "w") as fh:
        fh.write(
            f"# {a.slug}\n\nmodel: {body.get('model', a.model)} | effort: {a.effort} | web: {not a.no_web} | "
            f"status: {body.get('status')} | {time.time() - t0:.0f}s | tokens: {json.dumps(usage)[:200]}\n\n"
            f"## Question\n\n{question.strip()}\n\n## Answer\n\n{text}\n\n## Sources\n\n"
            + "\n".join(f"- {u}" for u in urls)
            + "\n"
        )
    print(
        f"saved {path} (status={body.get('status')}, {len(text)} chars, {len(urls)} sources, {time.time() - t0:.0f}s)"
    )
    if not text:
        print(
            "EMPTY ANSWER; incomplete_details:",
            body.get("incomplete_details"),
            "| output types:",
            [o.get("type") for o in body.get("output", [])],
        )


if __name__ == "__main__":
    main()
