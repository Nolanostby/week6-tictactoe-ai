"""Part 2 - The Q-learning agent."""
from engine import moves

ALPHA   = 0.3     # learning rate
GAMMA   = 0.9     # discount - how much future reward matters
EPSILON = 0.2     # 20% of moves are random, so it keeps exploring

# 2.2 Rewards (justification in README.md)
REWARD_WIN  = 1.0    # the goal; everything else is measured against it
REWARD_LOSS = -1.0   # losing must cost something, or the agent never learns to block
REWARD_DRAW = 0.5    # a draw is the best you can force against good play: a mild success

Q = {}            # board string -> {position: value}


def qrow(board):
    """Get this board's row of the Q-table, creating it the first time we see it."""
    if board not in Q:
        Q[board] = {m: 0.0 for m in moves(board)}
    return Q[board]


def greedy(board, rng):
    """Best known move. Ties (e.g. a brand-new all-zero row) are broken at random,
    so an untrained agent really does play randomly instead of always taking the
    lowest-numbered square. Does not add rows to Q, so evaluation leaves it untouched."""
    row = Q.get(board)
    if not row:
        return rng.choice(moves(board))
    best = max(row.values())
    return rng.choice([m for m, v in row.items() if v == best])


def choose(board, rng, epsilon=None):
    """Pick a move: explore at random, or take the best one we know about."""
    eps = EPSILON if epsilon is None else epsilon
    qrow(board)
    if rng.random() < eps:
        return rng.choice(moves(board))
    return greedy(board, rng)


def update(board, action, reward, next_board, rng):
    """Apply the Q-learning rule. This is the same line you wrote in Assignment 6."""

    # If the game ended there is no next position, so future value is 0.
    # Otherwise it is the best move available from where we landed.
    if next_board is None:
        future = 0.0
    else:
        future = max(qrow(next_board).values())

    # Q(s,a) <- Q(s,a) + alpha * (reward + gamma * max_a' Q(s',a') - Q(s,a))
    Q[board][action] = Q[board][action] + ALPHA * (reward + GAMMA * future - Q[board][action])
