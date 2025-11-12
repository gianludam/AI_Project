"""Command-line utility for querying the RAG pipeline."""

from __future__ import annotations

import argparse
import json
import timeit
from typing import Any

from Applying_RAG import build_rag_pipeline


def _extract_json_fragment(text: str) -> tuple[Any, str] | tuple[None, None]:
    """Attempt to parse the first valid JSON object found in *text*."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        remainder = text[:start] + text[start + end :]
        return obj, remainder
    return None, None


def get_rag_response(query: str, chain) -> Any:
    """Send *query* to the QA chain and return a structured answer if present."""
    response = chain({"query": query})
    res = response.get("result", "")

    json_payload, remainder = _extract_json_fragment(res)
    if json_payload is not None:
        remainder = remainder.strip()
        if remainder:
            return {"data": json_payload, "extra_text": remainder}
        return json_payload

    res = res.strip()
    if res:
        return res
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input",
        type=str,
        default="Who was William Howe?",
        help="Enter the query to pass into the LLM",
    )
    args = parser.parse_args()

    qa_chain = build_rag_pipeline()

    print("Retrieving answer...")
    start = timeit.default_timer()
    answer = get_rag_response(args.input, qa_chain)
    end = timeit.default_timer()

    print("\nAnswer:\n", answer)
    print("=" * 50)
    print(f"Time to retrieve answer: {end - start:.2f} seconds")


if __name__ == "__main__":
    main()
