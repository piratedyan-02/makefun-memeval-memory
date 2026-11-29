[![make.fun](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/piratedyan-02/makefun-memeval-memory/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/piratedyan-02/makefun-memeval-memory/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

# MemEval Memory Retrieval

Entry for the make.fun bounty [Memory Systems Challenge: Beat the Baselines on memeval](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7) ($20, closes 2026-12-03 19:00 WIB).

A single-file Python 3.13 stdlib program (`main.py`) that reads one case
(`/input/<id>.in`) and writes a ranked list of evidence event ids
(`/output/<id>.out`). No network, no models, no dependencies, deterministic
(byte-identical across runs), ~40 ms per case against the 0.9 s cap.

## Method

An own hybrid retriever, built from the kit's `RULES.txt` and the 77 public
dev examples — not a copy of any built-in baseline:

1. **Eligibility filter first.** Only events that can be gold under the
   `relevantBeliefs` rule are ever returned: the asking user's own events,
   not superseded/archived, not resolved, not open questions, not pinned,
   not `user:universal` scope, and in-scope for the query's domains.
   This alone removes the traps that sink naive BM25 (pinned, superseded,
   other-user and out-of-domain events that lexically match the query).
2. **Field-weighted BM25** over the eligible events: content tokens plus
   `canonical_name` / `aliases` tokens at quadruple weight, so alias
   queries ("GHA" → GitHub Actions) hit. `fact` events outrank
   conversation turns.
3. **Fuzzy matching.** Character 3-gram overlap / prefix bonus for query
   terms with no exact hit, so typos and morphological variants
   ("typscript", "Reedis") still retrieve.
4. **Relation expansion.** An eligible event inherits part of the score of
   events it supersedes, and events sharing a session or participants with
   a strong match get a small boost. Superseded events themselves are
   never returned.
5. **Calibrated empty-result gate.** A blank query, or a best score below
   the threshold calibrated on the dev set, returns `[]`. The eight
   no-evidence hidden cases are worth 27/100 points — as much as seven
   evidence cases — so answering `[]` correctly matters as much as
   retrieving.
6. **Recency only breaks ties.** Final order is score desc, sequence desc,
   id asc, so both grading runs write identical bytes.

## Dev results (kit's `program/scorer`, all 77 public examples)

| Metric | Result |
|---|---|
| Cases passed | **72 / 77** (95 / 100 points) |
| Evidence hit@10 | 40 / 44 |
| Empty-case accuracy | 32 / 33 |
| Mean / worst runtime | 42 ms / 63 ms (cap 900 ms) |
| Determinism | byte-identical across two full runs |

For comparison, the built-in baselines score 65/100 (`bm25`), 27 (`null`)
and 25 (`recent`) on the hidden suite.

The five dev misses: three evidence cases whose gold matches only through
a single heavily-typo'd term (`typsecript`, `mongod`, `Mongoose` →
`mongodb`), one empty case whose eligible distractor matches the query
strongly, and the Lisbon case, which needs semantic inference
("moved to Lisbon" → "lives in Lisbon") no lexical system can make.

## Run locally

```sh
mkdir -p /tmp/in /tmp/out
cp <case>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
cat /tmp/out/<case>.out
```

## License

MIT.
