"""Part 4.1 - Play against the trained agent. Run train.py first.

By default the agent is X and moves first (the side it trained on) and you are O.
Answer 'y' to "Do you want to go first?" to swap: then you are X and the agent has
to play O, a side it never trained on, so it has no Q-table rows for those boards.
Squares are numbered:
  0 | 1 | 2
  3 | 4 | 5
  6 | 7 | 8
"""
import pickle
import random

import agent
from agent import greedy
from engine import moves, play, show, winner


def ask_move(board):
    while True:
        text = input(f"Your move {moves(board)}: ").strip()
        if text.isdigit() and int(text) in moves(board):
            return int(text)
        print("  Not an empty square, try again.")


def main():
    with open('q_table.pkl', 'rb') as f:
        agent.Q.update(pickle.load(f))
    rng = random.Random()
    score = {'agent': 0, 'you': 0, 'draw': 0}

    while True:
        human_first = input("Do you want to go first? [y/N] ").strip().lower() == 'y'
        me, bot = ('X', 'O') if human_first else ('O', 'X')
        board = '.........'
        turn = 'X'
        if human_first:
            show(board)
        while not winner(board):
            if turn == bot:
                board = play(board, greedy(board, rng), bot)
                print(f"\nAgent ({bot}) plays:")
            else:
                board = play(board, ask_move(board), me)
            show(board)
            turn = 'O' if turn == 'X' else 'X'
        result = winner(board)
        key = 'draw' if result == 'draw' else ('agent' if result == bot else 'you')
        score[key] += 1
        print({'agent': "\nAgent wins.", 'you': "\nYou win!", 'draw': "\nDraw."}[key])
        print(f"Score - agent: {score['agent']}  you: {score['you']}  draws: {score['draw']}")
        if input("Play again? [y/n] ").strip().lower() != 'y':
            break


if __name__ == '__main__':
    main()
