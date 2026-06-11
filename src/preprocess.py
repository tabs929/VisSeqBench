"""Text preprocessing and synonym-graph normalisation.

The original project ran *every* token through both graphs, so the "action" and
"object" keyword sets were really just the whole vocabulary normalised two
different ways. The key fix here:

* A token only counts as an **action** if it (or its lemma / a multi-word
  phrase it starts) is recognised by the action graph, and likewise for
  **objects** via the object graph. The graphs therefore define the two
  vocabularies, which genuinely separates verbs-of-interest from things.
* Tokens are lemmatised with POS awareness so ``washing``/``washes`` collapse to
  ``wash`` before lookup.
* Stop-words and pure filler never enter either set because they are not in the
  graphs.

It also exposes the *ordered* sequence of action canonicals, which the temporal
reasoning metric consumes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Set, Tuple

from . import config  # noqa: F401  (configures caches on import)

import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

_LEMMATIZER = WordNetLemmatizer()
_TOKEN_RE = re.compile(r"[a-z][a-z\-']*")
_MAX_PHRASE_LEN = 3  # graphs contain up to ~3-word phrases ("place back", etc.)

# Terms that exist in the object graph but only describe the montage medium
# itself (not depicted content). Counting them inflates overlap because both
# the reference and every model mention "image/sequence/frame", so we drop them.
_META_TERMS = {
    "image", "images", "sequence", "series", "collage", "frame", "frames",
    "photo", "photos", "photograph", "photographs", "visuals", "video",
    "scene", "moment", "background", "view", "side", "setting",
}


def _penn_to_wordnet(tag: str):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def lemmatize_tokens(tokens: List[str]) -> List[Tuple[str, str]]:
    """Return (lemma, penn_pos) pairs, POS-aware."""
    tagged = nltk.pos_tag(tokens)
    out: List[Tuple[str, str]] = []
    for word, tag in tagged:
        lemma = _LEMMATIZER.lemmatize(word, _penn_to_wordnet(tag))
        out.append((lemma, tag))
    return out


def build_reverse_map(graph) -> Dict[str, str]:
    """Map every synonym/canonical phrase -> canonical term (lower-cased)."""
    reverse: Dict[str, str] = {}
    for canonical, edges in graph.graph.items():
        canon = canonical.strip().lower()
        reverse.setdefault(canon, canon)
        for _edge, synonyms in edges.items():
            for syn in synonyms:
                key = syn.strip().lower()
                if key:
                    reverse.setdefault(key, canon)
    return reverse


@dataclass
class KeywordExtraction:
    """Result of normalising one description against the two graphs."""

    actions: Set[str] = field(default_factory=set)
    objects: Set[str] = field(default_factory=set)
    action_sequence: List[str] = field(default_factory=list)  # ordered, de-duped


class Normalizer:
    """Extract canonical action/object keywords from free text."""

    def __init__(self, action_graph, object_graph) -> None:
        self.action_map = build_reverse_map(action_graph)
        self.object_map = build_reverse_map(object_graph)

    @lru_cache(maxsize=4096)
    def _extract_cached(self, text: str) -> Tuple[frozenset, frozenset, tuple]:
        ext = self._extract(text)
        return frozenset(ext.actions), frozenset(ext.objects), tuple(ext.action_sequence)

    def extract(self, text: str) -> KeywordExtraction:
        actions, objects, seq = self._extract_cached(text)
        return KeywordExtraction(set(actions), set(objects), list(seq))

    def _lookup(self, phrase: str, reverse: Dict[str, str]):
        return reverse.get(phrase)

    def _extract(self, text: str) -> KeywordExtraction:
        tokens = tokenize(text)
        lemmas = lemmatize_tokens(tokens)
        lemma_words = [lw for lw, _ in lemmas]

        actions: Set[str] = set()
        objects: Set[str] = set()
        seq: List[str] = []

        n = len(tokens)
        i = 0
        while i < n:
            matched = False
            # Greedy multi-word phrase match (longest first), on both the raw
            # surface form and the lemmatised form.
            for span in range(min(_MAX_PHRASE_LEN, n - i), 0, -1):
                raw_phrase = " ".join(tokens[i : i + span])
                lemma_phrase = " ".join(lemma_words[i : i + span])
                for phrase in (raw_phrase, lemma_phrase):
                    a = self._lookup(phrase, self.action_map)
                    if a is not None:
                        actions.add(a)
                        if not seq or seq[-1] != a:
                            seq.append(a)
                        matched = True
                        break
                    o = self._lookup(phrase, self.object_map)
                    if o is not None:
                        objects.add(o)
                        matched = True
                        break
                if matched:
                    i += span
                    break
            if not matched:
                i += 1

        actions -= _META_TERMS
        objects -= _META_TERMS
        seq = [a for a in seq if a not in _META_TERMS]
        return KeywordExtraction(actions, objects, seq)
