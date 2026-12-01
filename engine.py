"""Part 1 - The game engine. Given by the assignment; not modified."""
import random

# The eight ways to win: three rows, three columns, two diagonals,
# written as positions on a board numbered 0-8 left to right, top to bottom.
WINS = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]


def winner(board):
    """Return 'X', 'O', 'draw', or None if the game is still going."""
    for a, b, c in WINS:
        if board[a] != '.' and board[a] == board[b] == board[c]:
            return board[a]
    return 'draw' if '.' not in board else None


def moves(board):
    """Every empty square, as a list of positions."""
    return [i for i, c in enumerate(board) if c == '.']


def play(board, pos, mark):
    """Return a NEW board with mark placed at pos. Boards are never edited in place."""
    return board[:pos] + mark + board[pos+1:]


def show(board):
    for r in range(0, 9, 3):
        print(' ' + ' | '.join(board[r:r+3]))
