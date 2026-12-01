"""Part 4.2 / 4.3 - What does the trained agent actually know? Run train.py first.

1. Enumerates every legal position and splits the ones missing from the Q-table.
2. Plays the agent against a perfect (minimax) O instead of a random one.
3. Searches every possible O reply against the greedy agent for any line O wins.
"""
import pickle
import random
from collections import Counter
from functools import lru_cache

import agent
from agent import greedy
from engine import moves, play, winner

with open('q_table.pkl', 'rb') as f:
    agent.Q.update(pickle.load(f))
Q = agent.Q


def to_move(b):
    return 'X' if b.count('X') == b.count('O') else 'O'


# --- every legal position --------------------------------------------------
legal, stack = set(), ['.........']
while stack:
    b = stack.pop()
    if b in legal:
        continue
    legal.add(b)
    if not winner(b):
        stack += [play(b, p, to_move(b)) for p in moves(b)]

terminal = [b for b in legal if winner(b)]
x_turn = [b for b in legal if not winner(b) and to_move(b) == 'X']
o_turn = [b for b in legal if not winner(b) and to_move(b) == 'O']
unseen = [b for b in x_turn if b not in Q]

print(f"Legal positions:            {len(legal):,}")
print(f"Positions in the Q-table:   {len(Q):,}")
print(f"Missing:                    {len(legal) - len(Q):,}")
print(f"  game already over:        {len(terminal):,}")
print(f"  O to move (agent never decides there): {len(o_turn):,}")
print(f"  X to move, never visited: {len(unseen):,}")
print("  ...by pieces on board:   ", dict(sorted(Counter(9 - b.count('.') for b in unseen).items())))
print("All X-to-move by pieces:   ", dict(sorted(Counter(9 - b.count('.') for b in x_turn).items())))


# --- perfect opponent -------------------------------------------------------
@lru_cache(None)
def minimax(b):
    r = winner(b)
    if r:
        return {'X': 1, 'O': -1, 'draw': 0}[r]
    vals = [minimax(play(b, p, to_move(b))) for p in moves(b)]
    return max(vals) if to_move(b) == 'X' else min(vals)


def perfect_o(b, rng):
    ms = moves(b)
    best = min(minimax(play(b, p, 'O')) for p in ms)
    return rng.choice([p for p in ms if minimax(play(b, p, 'O')) == best])


rng = random.Random(1)
tally = Counter()
for _ in range(1000):
    b = '.........'
    while not winner(b):
        b = play(b, greedy(b, rng), 'X')
        if not winner(b):
            b = play(b, perfect_o(b, rng), 'O')
    tally[winner(b)] += 1
print(f"\nAgent vs perfect O, 1,000 games: win {tally['X']}  draw {tally['draw']}  loss {tally['O']}")


# --- can any O line beat it? ----------------------------------------------
losing_lines = []


def search(b, path):
    row = Q.get(b)
    xs = [m for m, v in row.items() if v == max(row.values())] if row else moves(b)
    for a in xs:
        b2 = play(b, a, 'X')
        if winner(b2):
            continue
        for o in moves(b2):
            b3 = play(b2, o, 'O')
            r = winner(b3)
            if r == 'O':
                losing_lines.append(path + [a, o])
            elif not r:
                search(b3, path + [a, o])


search('.........', [])
print(f"O move sequences that beat the agent (agent moving first): {len(losing_lines)}")
for line in losing_lines[:5]:
    print("  ", line)
