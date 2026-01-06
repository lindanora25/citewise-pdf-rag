import argparse
import json
import re
import time
from typing import Any, Dict, List

from src.rag import answer_question


_ABSTAIN_PATTERNS = [
    r"\bi don't know\b",
    r"\bi do not know\b",
    r"\bnot in (the )?provided context\b",
    r"\bcontext does not mention\b",
    r"\bcannot find\b",
    r"\bnot stated\b",
]


def _lower(s: str) -> str:
    return (s or "").lower()


def _is_abstention(answer: str) -> bool:
    a = _lower(answer)
    return any(re.search(p, a) for p in _ABSTAIN_PATTERNS)


def _parse_pages(pages: List[Any]) -> List[int]:
    out = []
    for p in pages or []:
        if isinstance(p, int):
            out.append(p)
        elif isinstance(p, str):
            m = re.search(r"(\d+)", p)
            if m:
                out.append(int(m.group(1)))
    return out


def _parse_source_pages(sources: List[str]) -> List[int]:
    # sources like ["p. 1", "p. 2"]
    return _parse_pages(sources)


def _passes(answer: str, item: Dict[str, Any]) -> bool:
    """
    Backward compatible:
    - expected_contains: ALL must appear (existing behavior)
    - expected_any: ANY must appear (new)
    - If answerable=false: pass means "correctly abstained"
    """
    answerable = item.get("answerable", True)

    if not answerable:
        return _is_abstention(answer)

    a = _lower(answer)

    expected_contains = (
        item.get("expected_contains") or item.get("expected_contains_all") or []
    )
    expected_any = item.get("expected_any") or []

    all_ok = (
        all(_lower(x) in a for x in expected_contains) if expected_contains else True
    )
    any_ok = any(_lower(x) in a for x in expected_any) if expected_any else True

    return all_ok and any_ok


def _cite_hit(sources: List[str], item: Dict[str, Any]) -> bool:
    answerable = item.get("answerable", True)
    if not answerable:
        return True  # don't penalize citations for unanswerable questions

    expected_pages = _parse_pages(item.get("expected_pages") or [])
    if not expected_pages:
        return True  # old behavior: no page expectation => no penalty

    got_pages = set(_parse_source_pages(sources))
    return any(p in got_pages for p in expected_pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--model", default="llama3.1")
    ap.add_argument("--base_url", default="http://127.0.0.1:11434")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    items: List[Dict[str, Any]] = []
    with open(args.eval, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))

    total = len(items)
    if total == 0:
        raise SystemExit("Eval file is empty.")

    pass_count = 0
    cite_count = 0
    latencies: List[float] = []

    answerable_total = 0
    answerable_pass = 0
    answerable_cite = 0
    answerable_lat: List[float] = []

    unanswerable_total = 0
    unanswerable_correct_unknown = 0

    for i, item in enumerate(items, start=1):
        q = item["question"]
        answerable = item.get("answerable", True)

        t0 = time.time()
        ans, sources = answer_question(
            file_path=args.pdf,
            question=q,
            model_name=args.model,
            temperature=args.temperature,
            base_url=args.base_url,
        )
        dt = time.time() - t0
        latencies.append(dt)

        ok = _passes(ans, item)
        ch = _cite_hit(sources, item)

        pass_count += int(ok)
        cite_count += int(ch)

        if answerable:
            answerable_total += 1
            answerable_pass += int(ok)
            answerable_cite += int(ch)
            answerable_lat.append(dt)
        else:
            unanswerable_total += 1
            unanswerable_correct_unknown += int(ok)  # ok == abstained

        print(f"[{i}/{total}] Q: {q}")
        print(f"  Answer: {ans}")
        print(f"  Sources: {sources}")
        print(f"  pass={ok}  cite_hit={ch}  latency={dt:.2f}s")
        print("-" * 80)

    def _avg(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    print("\nRESULTS")
    print(f"pass@1: {pass_count}/{total} = {100 * pass_count / total:.2f}%")
    print(f"citation_hit_rate: {cite_count}/{total} = {100 * cite_count / total:.2f}%")
    print(f"avg_latency: {_avg(latencies):.2f}s")

    # Extra recruiter-friendly breakdowns (only appear meaningfully if you use answerable=false)
    if answerable_total:
        print(
            f"\nanswerable_pass@1: {answerable_pass}/{answerable_total} = {100 * answerable_pass / answerable_total:.2f}%"
        )
        print(
            f"answerable_citation_hit_rate: {answerable_cite}/{answerable_total} = {100 * answerable_cite / answerable_total:.2f}%"
        )
        print(f"answerable_avg_latency: {_avg(answerable_lat):.2f}s")

    if unanswerable_total:
        print(
            f"\nunknown_accuracy: {unanswerable_correct_unknown}/{unanswerable_total} = {100 * unanswerable_correct_unknown / unanswerable_total:.2f}%"
        )
        print(
            "(*unknown_accuracy = how often the model correctly says “I don’t know” for unanswerable questions.)"
        )


if __name__ == "__main__":
    main()
