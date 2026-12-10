"""Spymaster: search every legal clue, keep only clues our operative will get
right, and pick the one with the biggest safety gap.

For each clue we sort the face-down words by similarity (exactly what our
operative does). k = how many of our words come before the first word that
isn't ours. We only ever send a count c <= k, so the operative's top c picks
are always all ours.
"""
import json
import sys
from dataclasses import dataclass

import numpy as np

from shared import Embeddings, is_legal, log, rank_order

# ============================================================
# SETTINGS
# ============================================================
MAX_COUNT = 4                   # never ask for more than this many words
GAP_WEIGHT = 1.0                # how much the safety gap matters vs. the count
CARRYOVER_BONUS = 0.25          # bonus per leftover word from an earlier clue
CARRYOVER_MIN_SIM = 0.25        # leftover must be at least this close to the old clue
OPPONENT_BLOCKER_PENALTY = 0.05 # if the first non-ours word is an opponent word
COMMONNESS_WEIGHT = 0.10        # tie-break: prefer more common clue words
CANDIDATES_PER_COUNT = 10       # best clues kept per count, then double-checked
TOP_CANDIDATES_TO_LOG = 5

#   min_target_sim:       weakest target must be at least this similar to the clue
#   min_gap:              weakest target minus first non-ours word, at least this
#   assassin_margin:      assassin must be this far below the weakest target
#   assassin_safe_ranks:  assassin must rank at least this many places after the
#                         last target (1 = not even the "bonus guess" slot)
SEARCH_STAGES = [
    {"name": "strict", "min_target_sim": 0.20, "min_gap": 0.02,
     "assassin_margin": 0.10, "assassin_safe_ranks": 2},
    {"name": "loose", "min_target_sim": 0.15, "min_gap": 0.02,
     "assassin_margin": 0.05, "assassin_safe_ranks": 1},
    {"name": "last_resort", "min_target_sim": -1.0, "min_gap": 0.0,
     "assassin_margin": 0.0, "assassin_safe_ranks": 1},
]

# Only used if the search crashes or finds nothing.
FALLBACK_CLUES = [
    "animal", "bright", "city", "cold", "country", "dark", "fast", "food",
    "game", "history", "house", "light", "loud", "metal", "money", "music",
    "nature", "ocean", "old", "power", "quiet", "science", "sharp", "small",
    "sport", "story", "travel", "water", "weather", "work",
]


# ============================================================
# Reading the game
# ============================================================
# The parts of the request the clue search needs.
@dataclass
class GameState:
    team: str
    live_words: list   # face-down words, in board order
    kinds: list        # same order: "mine", "opponent", "bystander" or "assassin"
    used_clues: set    # every clue given so far, by either team

    # Our team's face-down words.
    @property
    def my_words(self):
        return [w for w, k in zip(self.live_words, self.kinds) if k == "mine"]


# Label a card relative to our team: mine, opponent, bystander or assassin.
def card_kind(card_type, team):
    if card_type == team:
        return "mine"
    if card_type in ("assassin", "bystander"):
        return card_type
    return "opponent"


# Every clue word already given this game, by either team.
def get_used_clues(request):
    used = set()
    for turn in request.get("history", []):
        word = turn.get("clue", {}).get("word")
        if word:
            used.add(word.lower())
    return used


# Build a GameState from the raw request.
def parse_state(request):
    team = request["team"]
    live = [c for c in request["board"] if not c["revealed"]]
    return GameState(
        team=team,
        live_words=[c["word"] for c in live],
        kinds=[card_kind(c["type"], team) for c in live],
        used_clues=get_used_clues(request),
    )


# ============================================================
# Which clues are allowed
# ============================================================
# Boolean mask over clue rows: True where the clue is allowed.
def legal_clue_mask(emb, state):
    mask = np.ones(emb.num_clues, dtype=bool)
    for word in state.live_words:          # overlaps with face-down words
        rows = emb.conflicts.get(word)
        if rows:
            mask[rows] = False
    for clue in state.used_clues:          # already used this game
        row = emb.row.get(clue)
        if row is not None and row < emb.num_clues:
            mask[row] = False
    return mask


# Our words an earlier clue of ours likely targeted but the operative missed
# (guessed as our words most similar to that old clue).
def find_carryover_words(request, emb, state):
    carry = set()
    my_words = state.my_words
    if not my_words:
        return carry
    for turn in request.get("history", []):
        if turn.get("team") != state.team:
            continue
        clue = turn["clue"]["word"].lower()
        found = sum(1 for g in turn.get("guesses", []) if g.get("result") == state.team)
        missing = turn["clue"]["count"] - found  # targets the operative never hit
        if missing <= 0 or not emb.has(clue):
            continue
        sims = emb.matrix(my_words) @ emb.vector(clue)
        for i in np.argsort(-sims)[:missing]:
            if sims[i] >= CARRYOVER_MIN_SIM:
                carry.add(my_words[i])
    return carry


# ============================================================
# The search
# ============================================================
# Score every legal clue at every count; return the best candidates
# (best first), or [] if nothing passes this stage.
def search_clues(emb, state, legal_mask, carry_words, stage):
    clue_rows = np.flatnonzero(legal_mask)
    if len(clue_rows) == 0:
        return []

    words = state.live_words
    kinds = np.array(state.kinds)
    n, m = len(clue_rows), len(words)
    rows = np.arange(n)

    # 1. One precompute: similarity of every legal clue to every face-down word.
    sims = emb.vectors[clue_rows] @ emb.matrix(words).T            # n x m

    # 2. Sort the board for every clue, the way our operative will.
    order = rank_order(sims)
    sims_sorted = np.take_along_axis(sims, order, axis=1)
    kinds_sorted = kinds[order]

    # 3. k = how many of our words come before the first word that isn't ours.
    # (extra True column so k = m when every word is ours)
    not_mine = np.hstack([kinds_sorted != "mine", np.ones((n, 1), dtype=bool)])
    k = np.argmax(not_mine, axis=1)

    # 4. The first word that isn't ours (the "blocker").
    sims_padded = np.hstack([sims_sorted, -np.ones((n, 1), dtype=sims.dtype)])
    blocker_sim = sims_padded[rows, k]
    blocker_pos = np.minimum(k, m - 1)
    blocker_is_opponent = (k < m) & (kinds_sorted[rows, blocker_pos] == "opponent")

    # Extra information used for scoring.
    carry_flags = np.array([w in carry_words for w in words])
    carry_count = np.cumsum(carry_flags[order], axis=1)      # carryover words in top-c
    commonness = clue_rows / emb.num_clues                    # 0 = most common
    assassin_cols = [i for i, kd in enumerate(state.kinds) if kd == "assassin"]
    assassin_pos = {a: np.argmax(order == a, axis=1) for a in assassin_cols}  # rank of assassin per clue

    # 5. Try every count from 1 up to min(k, MAX_COUNT) for every clue.
    candidates = []
    for c in range(1, min(MAX_COUNT, m) + 1):
        weakest = sims_sorted[:, c - 1]          # least similar of the c targets
        gap = weakest - blocker_sim

        ok = (k >= c) & (weakest >= stage["min_target_sim"]) & (gap >= stage["min_gap"])
        for a in assassin_cols:
            ok &= sims[:, a] <= weakest - stage["assassin_margin"]
            ok &= assassin_pos[a] >= c + stage["assassin_safe_ranks"]

        value = (c
                 + GAP_WEIGHT * gap
                 + CARRYOVER_BONUS * carry_count[:, c - 1]
                 - OPPONENT_BLOCKER_PENALTY * blocker_is_opponent
                 - COMMONNESS_WEIGHT * commonness)
        value = np.where(ok, value, -np.inf)

        for i in np.argsort(-value)[:CANDIDATES_PER_COUNT]:
            if not np.isfinite(value[i]):
                break
            candidates.append({
                "clue": emb.words[clue_rows[i]],
                "count": c,
                "value": float(value[i]),
                "gap": float(gap[i]),
                "targets": [words[j] for j in order[i, :c]],
                "blocker": words[order[i, k[i]]] if k[i] < m else None,
            })

    candidates.sort(key=lambda cand: cand["value"], reverse=True)
    return candidates


# Final check, ranked exactly like operative.py: are the top `count` all ours?
def operative_gets_it_right(emb, state, clue, count):
    sims = emb.matrix(state.live_words) @ emb.vector(clue)
    top = rank_order(sims)[:count]
    return all(state.kinds[i] == "mine" for i in top)


# Run the search stages in order and return the first clue that passes the
# operative check.
def choose_clue(request, emb):
    state = parse_state(request)
    legal_mask = legal_clue_mask(emb, state)
    carry_words = find_carryover_words(request, emb, state)
    log(f"my words: {state.my_words}")
    log(f"legal clues: {int(legal_mask.sum())}, carryover: {sorted(carry_words)}")

    for stage in SEARCH_STAGES:
        candidates = search_clues(emb, state, legal_mask, carry_words, stage)
        log(f"stage {stage['name']}: {len(candidates)} candidates")
        for cand in candidates[:TOP_CANDIDATES_TO_LOG]:
            log(f"  {cand['clue']} {cand['count']}  value={cand['value']:.2f} "
                f"gap={cand['gap']:.3f} targets={cand['targets']} "
                f"blocker={cand['blocker']}")

        for cand in candidates:
            if operative_gets_it_right(emb, state, cand["clue"], cand["count"]):
                return cand["clue"], cand["count"]
            log(f"  rejected {cand['clue']}: failed the operative check")

    raise RuntimeError("no clue passed any search stage")


# ============================================================
# Fallback and entry point
# ============================================================
# First legal hard-coded clue, for a count of 1.
def fallback_clue(board):
    legal = [w for w in FALLBACK_CLUES if is_legal(w, board)]
    return (legal[0] if legal else "animal"), 1


# Read the request from stdin, write the clue as JSON to stdout.
def main():
    board = []
    try:
        request = json.load(sys.stdin)
        board = request["board"]
        clue, count = choose_clue(request, Embeddings())
    except Exception as e:
        log("spymaster error, using fallback clue:", repr(e))
        clue, count = fallback_clue(board)
    log(f"-> {clue} {count}")
    json.dump({"clue": clue, "count": count}, sys.stdout)


if __name__ == "__main__":
    main()
