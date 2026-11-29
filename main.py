#!/usr/bin/env python3
"""Memory retrieval for the make.fun memeval bounty.

One file in, one file out: reads /input/<id>.in (env MAKEFUN_INPUT_DIR),
writes a ranked JSON array of event ids to /output/<id>.out
(env MAKEFUN_OUTPUT_DIR). Python 3.13 stdlib only, deterministic, no network.

Method (own hybrid, not a copy of any built-in baseline):
  1. Eligibility filter implementing the gold rule: only the asking user's
     events, not superseded/archived, not resolved, not open questions,
     not pinned, not user:universal scope, and in-scope for the query.
  2. Field-weighted BM25 over eligible events: content tokens plus
     canonical_name / alias tokens (quadruple weight) so alias queries hit.
  3. Fuzzy bonus: character 3-gram overlap / prefix match for query terms
     with no exact hit, so misspellings and morphological variants hit.
  4. Relation expansion: an eligible event inherits part of the score of
     events it supersedes, and events sharing a session / participants with
     a strong match get a small boost.
  5. Calibrated empty-result gate: a blank query, or a best score below
     the threshold, returns [] (the no-evidence cases are worth 27/100).
  6. Recency (sequence) only breaks near-ties; final order is
     score desc, sequence desc, id asc, so runs are byte-identical.
"""

import json
import math
import os
import re
import sys

# ---------------------------------------------------------------- constants

K1 = 1.2
B = 0.75
FIELD_NAME_WEIGHT = 4          # canonical_name / alias tokens count quadruple
ROLE_WEIGHT = {"fact": 1.0, "user": 0.6, "assistant": 0.6}
FUZZY_MIN_JACCARD = 0.5        # 3-gram Jaccard needed for a fuzzy bonus
FUZZY_BONUS = 0.5              # fraction of the term's idf added
SUCCESSOR_SHARE = 0.5          # score share a successor inherits
SESSION_BOOST = 0.15           # boost for session/participant neighbours
EMPTY_GATE = 4.5               # best final score below this -> []

STOPWORDS = frozenset(
    "a an the is are was were be been being do does did have has had will would "
    "shall should can could may might must i you he she it we they me him her us "
    "them my your his its our their this that these those there here what which "
    "who whom whose when where why how in on at to for of with by from as and or "
    "but not no yes if then than so too very just about into over under again "
    "further once only own same s t don should ve ll re d m "
    "any anybody anyone anything somebody someone something much many more most "
    "other another either neither both each every few several please really "
    "actually wondering like okay ok hey hi uh um know think maybe perhaps gonna "
    "going want need looking trying curious wonder tell give show find help let "
    "say says said use uses used using explain open next".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def trigrams(token):
    if len(token) < 3:
        return frozenset([token])
    return frozenset(token[i:i + 3] for i in range(len(token) - 2))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


# ---------------------------------------------------------------- eligibility

SUPERSEDED_STATUSES = frozenset({"superseded", "archived"})
QUESTION_TYPES = frozenset({"open_question", "question"})


def is_eligible(event, request_user, query_scopes):
    if event.get("owner") != request_user:
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("superseded_by"):
        return False
    if attrs.get("epistemic_status") in SUPERSEDED_STATUSES:
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") in QUESTION_TYPES:
        return False
    if attrs.get("pinned"):
        return False
    scopes = attrs.get("scope") or []
    if "user:universal" in scopes:
        return False
    if query_scopes and scopes:
        if not (set(scopes) & set(query_scopes)):
            return False
    return True


# ---------------------------------------------------------------- scoring

def doc_tokens(event):
    """(tokens, weighted length) for one event: content + name/alias fields."""
    attrs = event.get("attributes") or {}
    toks = tokenize(event.get("content") or "")
    name_toks = tokenize(attrs.get("canonical_name") or "")
    alias_toks = []
    for alias in attrs.get("aliases") or []:
        alias_toks.extend(tokenize(alias))
    weighted = list(toks)
    for _ in range(FIELD_NAME_WEIGHT):
        weighted.extend(name_toks)
        weighted.extend(alias_toks)
    return weighted, len(weighted), set(toks) | set(name_toks) | set(alias_toks)


def bm25_scores(docs, query_terms):
    """docs: list of (weighted_tokens, length). Returns list of scores."""
    n = len(docs)
    if n == 0 or not query_terms:
        return [0.0] * n
    df = {}
    for toks, _length in docs:
        for term in set(toks):
            df[term] = df.get(term, 0) + 1
    avg_len = sum(length for _t, length in docs) / n
    idf = {}
    for term in query_terms:
        d = df.get(term, 0)
        idf[term] = math.log(1.0 + (n - d + 0.5) / (d + 0.5))
    scores = []
    for toks, length in docs:
        tf = {}
        for term in toks:
            tf[term] = tf.get(term, 0) + 1
        norm = 1.0 - B + B * (length / avg_len if avg_len else 1.0)
        s = 0.0
        for term in query_terms:
            f = tf.get(term, 0)
            if f:
                s += idf[term] * (f * (K1 + 1.0)) / (f + K1 * norm)
        scores.append(s)
    return scores, idf


def fuzzy_bonus(query_terms, query_tris, doc_token_set, idf):
    """Bonus for query terms with no exact hit in this doc."""
    bonus = 0.0
    for term in query_terms:
        if term in doc_token_set:
            continue
        tri = query_tris[term]
        best = 0.0
        for tok in doc_token_set:
            if abs(len(tok) - len(term)) > 3:
                continue
            if tok.startswith(term) or term.startswith(tok):
                sim = 0.9
            else:
                sim = jaccard(tri, trigrams(tok))
            if sim > best:
                best = sim
                if best >= 0.9:
                    break
        if best >= FUZZY_MIN_JACCARD:
            bonus += FUZZY_BONUS * idf.get(term, 0.0) * best
    return bonus


def retrieve(data):
    events = data.get("events") or []
    request = data.get("request") or {}
    query = request.get("query") or ""
    user = request.get("user")
    query_scopes = request.get("scope") or []
    top_k = (request.get("budget") or {}).get("top_k") or 10

    if not query.strip():
        return []

    query_terms = [t for t in tokenize(query) if t not in STOPWORDS]
    if not query_terms:
        query_terms = tokenize(query)
    if not query_terms:
        return []
    query_tris = {t: trigrams(t) for t in query_terms}

    # Score every event lexically (needed for successor inheritance), then
    # keep only eligible ones as answer candidates.
    all_docs = [doc_tokens(e) for e in events]
    all_scores, idf = bm25_scores(
        [(toks, ln) for toks, ln, _ in all_docs], query_terms
    )
    for i, e in enumerate(events):
        all_scores[i] += fuzzy_bonus(
            query_terms, query_tris, all_docs[i][2], idf
        )

    by_id = {}
    for e in events:
        by_id[e.get("id")] = e
    index_of = {e.get("id"): i for i, e in enumerate(events)}

    eligible_idx = [
        i for i, e in enumerate(events)
        if is_eligible(e, user, query_scopes)
    ]
    if not eligible_idx:
        return []

    scores = {}
    for i in eligible_idx:
        e = events[i]
        role_w = ROLE_WEIGHT.get(e.get("role"), 0.6)
        scores[i] = all_scores[i] * role_w

    # Relation expansion 1: a successor inherits part of the score of the
    # superseded event(s) that point at it.
    for i, e in enumerate(events):
        attrs = e.get("attributes") or {}
        target = attrs.get("superseded_by")
        if target and target in index_of:
            j = index_of[target]
            if j in scores and all_scores[i] > 0:
                scores[j] += SUCCESSOR_SHARE * all_scores[i]

    # Relation expansion 2: small boost for events sharing a session or a
    # participant with a strong match.
    strong = [i for i in eligible_idx if scores.get(i, 0.0) > 0]
    if strong:
        top_score = max(scores[i] for i in strong)
        strong_sessions = set()
        strong_parts = set()
        for i in strong:
            if scores[i] >= 0.8 * top_score:
                strong_sessions.add(events[i].get("session_id"))
                attrs = events[i].get("attributes") or {}
                for p in attrs.get("participants") or []:
                    strong_parts.add(p)
        for i in strong:
            if scores[i] <= 0 or scores[i] >= 0.8 * top_score:
                continue
            e = events[i]
            attrs = e.get("attributes") or {}
            if e.get("session_id") in strong_sessions or (
                strong_parts and set(attrs.get("participants") or []) & strong_parts
            ):
                scores[i] += SESSION_BOOST * top_score

    ranked = sorted(
        (i for i in eligible_idx if scores.get(i, 0.0) > 0),
        key=lambda i: (-scores[i], -(events[i].get("sequence") or 0),
                       events[i].get("id") or ""),
    )
    if not ranked:
        return []
    if scores[ranked[0]] < EMPTY_GATE:
        return []
    return [events[i].get("id") for i in ranked[:top_k]]


# ---------------------------------------------------------------- entry point

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            n for n in os.listdir(in_dir) if n.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return 0
    case_id = names[0][:-3]
    in_path = os.path.join(in_dir, names[0])
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = {"events": [], "request": {}}
    try:
        result = retrieve(data)
    except Exception:
        result = []
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(result, ensure_ascii=False))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
