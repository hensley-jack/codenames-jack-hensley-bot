"""Operative: rank the face-down words by similarity to the clue and guess the
top `count`. This uses the same ranking code (shared.rank_order) the spymaster
simulates, so a clue it approved will be answered the way it expected.
"""
import json
import sys

from shared import Embeddings, log, rank_order

# ============================================================
# SETTINGS
# ============================================================
# After the first guess, stop early if a word is less similar than this.
# Safety net only: the spymaster already guarantees the top `count` are ours.
MIN_SIM_AFTER_FIRST = 0.05


# Return the face-down words most similar to the clue, up to `count`.
def choose_guesses(request, emb):
    clue = request["clue"]["word"].lower()
    count = request["clue"]["count"]
    limit = min(count, request.get("guesses_allowed", count))
    options = [c["word"] for c in request["board"] if not c["revealed"]]

    if not emb.has(clue):
        log(f"unknown clue '{clue}', guessing the first option")
        return options[:1]

    sims = emb.matrix(options) @ emb.vector(clue)
    order = rank_order(sims)

    guesses = []
    for i in order[:limit]:
        if guesses and sims[i] < MIN_SIM_AFTER_FIRST:
            break
        guesses.append(options[i])
        log(f"  {options[i]}: {sims[i]:.3f}")
    return guesses


# Read the request from stdin, write guesses as JSON to stdout.
def main():
    options = []
    try:
        request = json.load(sys.stdin)
        options = [c["word"] for c in request["board"] if not c["revealed"]]
        guesses = choose_guesses(request, Embeddings())
    except Exception as e:
        log("operative error, guessing the first option:", repr(e))
        guesses = options[:1]
    json.dump({"guesses": guesses}, sys.stdout)


if __name__ == "__main__":
    main()
