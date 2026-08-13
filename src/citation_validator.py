"""Post-generation validation: every citation must be one of the retrieved
section IDs, and every sentence carrying a factual claim must cite one.
"""
import re
from dataclasses import dataclass
from typing import List

CITATION_RE = re.compile(r"\[([A-Z]+-\d+)\]")
ABSTAIN_TEXT = "Not found in the provided documents."


@dataclass
class ValidationResult:
    valid: bool
    cleaned_answer: str
    used_citations: List[str]
    invalid_citations: List[str]
    uncited_claim_sentences: List[str]


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def validate(answer: str, allowed_section_ids: List[str]) -> ValidationResult:
    if answer.strip() == ABSTAIN_TEXT:
        return ValidationResult(True, ABSTAIN_TEXT, [], [], [])

    allowed = set(allowed_section_ids)
    found = CITATION_RE.findall(answer)
    invalid = sorted({c for c in found if c not in allowed})

    kept_sentences = []
    uncited = []
    for sentence in _split_sentences(answer):
        cites = CITATION_RE.findall(sentence)
        bad_cites = [c for c in cites if c not in allowed]
        if bad_cites:
            continue  # drop sentence with a fabricated/unretrieved citation
        if not cites:
            uncited.append(sentence)
            continue  # drop uncited claim sentence
        kept_sentences.append(sentence)

    cleaned = " ".join(kept_sentences).strip()
    used = sorted({c for c in CITATION_RE.findall(cleaned)})

    if not cleaned:
        return ValidationResult(False, ABSTAIN_TEXT, used, invalid, uncited)

    return ValidationResult(True, cleaned, used, invalid, uncited)


if __name__ == "__main__":
    r = validate("Evacuate low areas [FLOOD-3]. Send help [FAKE-9].", ["FLOOD-3", "FLOOD-4"])
    assert r.valid
    assert "[FLOOD-3]" in r.cleaned_answer
    assert "FAKE-9" not in r.cleaned_answer
    assert r.invalid_citations == ["FAKE-9"]

    r2 = validate("The sky is blue.", ["FLOOD-3"])
    assert r2.cleaned_answer == ABSTAIN_TEXT

    r3 = validate(ABSTAIN_TEXT, ["FLOOD-3"])
    assert r3.cleaned_answer == ABSTAIN_TEXT
    print("citation validator ok")
