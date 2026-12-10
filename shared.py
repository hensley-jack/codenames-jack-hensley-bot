"""Helpers shared by prepare_vocab.py, spymaster.py and operative.py.

Keeping the vectors, legality rules and ranking in one place means the
spymaster promises that our operative's top k picks are all our words
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# Print debug output to stderr (stdout is reserved for the JSON answer).
def log(*args):
    print(*args, file=sys.stderr)


# ------------------------------------------------------------------
# Legality
# ------------------------------------------------------------------
# All spellings of a board word a clue can't overlap with.
# e.g. ice_cream -> {ice_cream, icecream, ice, cream}
def board_forms(board_word):
    forms = {board_word, board_word.replace("_", "")}
    forms.update(board_word.split("_"))
    forms.discard("")
    return forms


# True if the clue contains, or is contained in, the board word.
def overlaps(clue, board_word):
    return any(clue in f or f in clue for f in board_forms(board_word))


# Slow string-based legality check, only used for fallback clues.
def is_legal(clue, board):
    if not re.fullmatch(r"[a-z]{1,30}", clue):
        return False
    return not any(overlaps(clue, c["word"].lower())
                   for c in board if not c["revealed"])


# ------------------------------------------------------------------
# Ranking (the operative's brain, also used to simulate it)
# ------------------------------------------------------------------
# Indices sorting similarities best to worst (works on a vector or a matrix).
# Stable sort breaks ties by board order so both bots agree.
def rank_order(sims):
    return np.argsort(-sims, axis=-1, kind="stable")


# ------------------------------------------------------------------
# Embeddings
# ------------------------------------------------------------------
# Word vectors made by prepare_vocab.py.
# Rows 0..num_clues-1 are clue candidates (most common first); the rest are
# board words. Vectors are unit length, so dot product = cosine similarity.
class Embeddings:

    # Load words, vectors and the clue/board-word conflict table.
    def __init__(self, folder=HERE):
        with open(os.path.join(folder, "words.txt")) as f:
            self.words = f.read().split()
        self.vectors = np.load(os.path.join(folder, "vectors.npy"))
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        self.num_clues = meta["num_clues"]
        self.conflicts = meta["conflicts"]  # board word -> clue rows it blocks
        self.row = {w: i for i, w in enumerate(self.words)}

    # True if the word is in the vocabulary.
    def has(self, word):
        return word in self.row

    # Vector for a single word.
    def vector(self, word):
        return self.vectors[self.row[word]]

    # Vectors for several words, one row per word.
    def matrix(self, words):
        return self.vectors[[self.row[w] for w in words]]
