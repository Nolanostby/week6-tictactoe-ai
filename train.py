"""Part 3 - Train the agent against a random opponent and measure it.

Run:  python train.py
Writes q_table.pkl (used by play.py), results.csv and learning_curve.png.
"""
import csv
import pickle
import random

import agent
from agent import Q, choose, greedy, update
from engine import moves, play, winner

EPISODES   = 50_000
EVAL_EVERY = 5_000
EVAL_GAMES = 1_000
SEED       = 42

FINAL_REWARD = {'X': agent.REWARD_WIN, 'O': agent.REWARD_LOSS, 'draw': agent.REWARD_DRAW}


def train_one_game(rng):
    """Agent is X, random opponent is O. Update the Q-table once the game is over."""
    board = '.........'
    history = []                          # (board X saw, move X made, reward, next board X sees)
    while True:
        action = choose(board, rng)
        after_x = play(board, action, 'X')
        result = winner(after_x)
        if result:                        # X won or filled the last square
            history.append((board, action, FINAL_REWARD[result], None))
            break
        after_o = play(after_x, rng.choice(moves(after_x)), 'O')
        result = winner(after_o)
        if result:                        # O won or drew it
            history.append((board, action, FINAL_REWARD[result], None))
            break
        history.append((board, action, 0.0, after_o))
        board = after_o
    # Replay the game backwards so the final reward reaches early moves in one pass.
    for board, action, reward, next_board in reversed(history):
        update(board, action, reward, next_board, rng)
    return result


def evaluate(n=EVAL_GAMES, seed=0):
    """Play n games with exploration off. Returns (win, draw, loss) rates."""
    rng = random.Random(seed)
    tally = {'X': 0, 'draw': 0, 'O': 0}
    for _ in range(n):
        board = '.........'
        while True:
            board = play(board, greedy(board, rng), 'X')
            result = winner(board)
            if result:
                break
            board = play(board, rng.choice(moves(board)), 'O')
            result = winner(board)
            if result:
                break
        tally[result] += 1
    return tally['X'] / n, tally['draw'] / n, tally['O'] / n


def main():
    rng = random.Random(SEED)

    rows = []
    w, d, l = evaluate()
    print(f"Baseline (empty Q-table): win {w:.1%}  draw {d:.1%}  loss {l:.1%}")
    rows.append((0, w, d, l, len(Q)))

    print(f"\n{'episodes':>9} | {'win':>6} | {'draw':>6} | {'loss':>6} | Q positions")
    print('-' * 50)
    for ep in range(1, EPISODES + 1):
        train_one_game(rng)
        if ep % EVAL_EVERY == 0:
            w, d, l = evaluate()
            rows.append((ep, w, d, l, len(Q)))
            print(f"{ep:>9,} | {w:>6.1%} | {d:>6.1%} | {l:>6.1%} | {len(Q):,}")

    print(f"\nPositions in the Q-table: {len(Q):,}")

    with open('q_table.pkl', 'wb') as f:
        pickle.dump(Q, f)
    with open('results.csv', 'w', newline='') as f:
        csv.writer(f).writerows([('episodes', 'win', 'draw', 'loss', 'q_positions'), *rows])

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        eps = [r[0] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(eps, [r[1] * 100 for r in rows], marker='o', label='win')
        ax.plot(eps, [r[2] * 100 for r in rows], marker='o', label='draw')
        ax.plot(eps, [r[3] * 100 for r in rows], marker='o', label='loss')
        ax.set_xlabel('training games')
        ax.set_ylabel('% of 1,000 evaluation games')
        ax.set_title('Q-learning X vs random O')
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig('learning_curve.png', dpi=120)
    except ImportError:
        pass


if __name__ == '__main__':
    main()
