# week6-tictactoe-ai

**Name:** Nolan Ostby

A Q-learning Tic-Tac-Toe agent trained against a random opponent, and an honest look at what it did and didn't learn.

## How to run

```
python train.py     # 50,000 training games (~2 s). Prints the table below, writes q_table.pkl, results.csv, learning_curve.png
python play.py      # play against the trained agent (Part 4.1)
python analyze.py   # position counts, agent vs a perfect opponent (Parts 4.2 / 4.3)
```

Python 3, standard library only (matplotlib is optional and only used for the plot).

| File | What it is |
|---|---|
| `engine.py` | Part 1: the game engine, unchanged from the brief |
| `agent.py` | Part 2: Q-table, `choose`, `update`, rewards |
| `train.py` | Part 3: training loop and `evaluate()` |
| `play.py` | Part 4.1: human vs agent |
| `analyze.py` | Parts 4.2 / 4.3: what the agent knows, and how it does against a perfect opponent |

---

## Part 1: The game engine

**Why does `play()` build a new string instead of changing the old one?**
The board string is the Q-table's key. Python strings are immutable, so they can be dictionary keys. Even with a mutable board, editing it in place would change a position we have already stored or are about to update. The training loop keeps `board` (where X decided) and `next_board` (where X landed) so it can update `Q[board][action]` after the game. If `play()` changed the board in place, both names would point to the same final position and the update would go into the wrong row.

**`winner()` can return four things. What does each mean to the agent?**
- `'X'`: the agent won. The game is over, so it gets `REWARD_WIN` and there is no future value.
- `'O'`: the opponent won. The game is over and it gets `REWARD_LOSS`.
- `'draw'`: the board is full with no line. The game is over and it gets `REWARD_DRAW`.
- `None`: the game is still going. The reward is 0, and what this move was worth comes from the best Q-value of the next position (`future`).

**How many squares does `moves()` return?**
9 on an empty board. After four turns (four marks placed) it returns 9 − 4 = **5**.

---

## Part 2: The agent

### 2.1 The update line

```python
Q[board][action] = Q[board][action] + ALPHA * (reward + GAMMA * future - Q[board][action])
```

The estimate moves a fraction `ALPHA` of the way toward the target `reward + GAMMA * future`.

### 2.2 Rewards

```python
REWARD_WIN  = 1.0
REWARD_LOSS = -1.0
REWARD_DRAW = 0.5
```

- **Win = +1:** winning is the goal, and every other value is measured against it.
- **Loss = −1:** losing has to cost something. If a loss were 0, it would be worth the same as an unfinished game. The agent would have no reason to block O, and it would only learn to chase its own wins.
- **Draw = +0.5:** a mild success. Against an opponent who plays well, a draw is the best result possible, so the agent should prefer a sure draw to a gamble that might lose. It is still well below a win, so against a weak opponent the agent keeps trying to win.

### Two small choices beyond the template (in `agent.py` / `train.py`)

1. **Random tie-breaking.** `max(row, key=row.get)` always returns the lowest-numbered square when values are tied. A brand-new all-zero row is always tied, so an "untrained" agent would always play square 0, then 1, and so on. It would not be random. `greedy()` picks at random among the tied best moves. That makes the untrained baseline really random, as 3.1 assumes. `greedy()` also reads `Q` without adding rows, so evaluation does not change the table.
2. **Updates after the game, last move first.** The loop records the game, then calls `update()` on each of X's moves starting from the last one. The final reward then reaches the earlier moves in the same game instead of taking many games to pass back.

---

## Part 3: Training and measurement

Agent = X, random opponent = O, 50,000 training games, seed 42. `evaluate()` = 1,000 games with exploration off (a fixed seed, so every checkpoint plays the same opponent moves).

### 3.1 Baseline before training

**Empty Q-table: 55.8% wins, 14.2% draws, 30.0% losses.**

A random player wins more than half the time because **X moves first**. X gets 5 of the 9 squares and O gets only 4. X can finish a line on move 5, before O has had its third mark. Every O threat also comes one move after X's, so X more often completes its line first. If both sides play randomly, the exact numbers are about 58.5% X wins, 28.8% O wins and 12.7% draws. My 55.8% is within sampling noise of that over 1,000 games.

### 3.2 Train and track

| Training games | Win | Draw | Loss | Positions in Q |
|---:|---:|---:|---:|---:|
| 0 | 55.8% | 14.2% | 30.0% | 0 |
| 5,000 | 96.4% | 3.0% | 0.6% | 1,522 |
| 10,000 | 97.8% | 2.2% | 0.0% | 1,770 |
| 15,000 | 98.3% | 1.1% | 0.6% | 1,912 |
| 20,000 | 97.8% | 2.2% | 0.0% | 1,990 |
| 25,000 | 96.7% | 3.1% | 0.2% | 2,066 |
| 30,000 | 99.0% | 1.0% | 0.0% | 2,126 |
| 35,000 | 99.6% | 0.4% | 0.0% | 2,160 |
| 40,000 | 99.5% | 0.5% | 0.0% | 2,200 |
| 45,000 | 98.8% | 1.1% | 0.1% | 2,231 |
| 50,000 | 99.6% | 0.4% | 0.0% | 2,255 |

![learning curve](learning_curve.png)

### 3.3 Read the curve

Almost all of the improvement happens in the **first 5,000 games**: 55.8% → 96.4%. That is about 41 of the 44 percentage points the agent ever gains. After that the curve is basically flat, moving between 96.7% and 99.6%.

The last 40,000 games (10k → 50k) added about 2 points, from 97.8% to 99.6%. The line is not smooth either. It drops to 96.7% at 25,000 and to 98.8% at 45,000. With only 1,000 evaluation games, ±1 point is close to noise, so the true gain from the last 40,000 games is small and hard to separate from luck. The agent kept adding positions to its table (1,770 → 2,255). But those are rare positions that a random opponent almost never produces, so they barely change the score against that opponent. Measured against this opponent, the last 80% of training was worth very little. Whether it mattered against a better opponent is a different question (Part 4).

---

## Part 4: Beat it

### 4.1 Play it yourself

`python play.py`. The agent plays X and moves first unless you answer `y` to *"Do you want to go first?"*

> **TO FILL IN YOURSELF.** Play at least five games and record what actually happened, including whether you went first.

| Game | Who went first | Result | Notes |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |

**What to expect (from `analyze.py`, not from my own games):** when the agent moves first, this particular table (seed 42) is hard to beat. I played it 1,000 times against a perfect minimax O and every game was a draw. I also searched every possible sequence of O moves against it and found **no sequence where O wins**. I retrained with 12 other settings (6 seeds × two update orders), and 4 of those tables could be beaten, by 1 or 2 specific lines each. So "you will probably win" is not guaranteed here when the agent goes first. Expect draws unless you find a hole. When **you go first**, the agent has to play O, which it never trained as. It has no Q-table rows for any O-to-move board, so it plays at random, and it is easy to beat.

### 4.2 How many positions does it actually know?

```
Positions in the Q-table: 2,255
```

There are 5,478 legal positions, so **3,223 are missing** (the brief's 3,303 was for a table of 2,175). `analyze.py` splits them up:

| Missing positions | Count | Why |
|---|---:|---|
| Game already over | 958 | Nothing to decide, so a terminal board is never a key |
| O to move | 2,097 | The agent only ever decides as X. Boards where O is about to move are never its states |
| X to move, never visited | **168** | Real decisions the agent never saw |

So the agent has visited 2,255 of the 2,423 positions where X has to choose (93%). The interesting part is the **168 it never saw**. 145 of them have 6 pieces on the board: X has moved three times, O twice, and nobody has won yet. Against a random opponent, a game only lasts that long if O blocked X's threats, and blocked them more than once. A random O does that rarely. **Those positions only happen when O plays well.** They are exactly the positions a competent human creates on purpose.

"In the table" also doesn't mean "learned well". A position that shows up in 1 game out of 500 gets very few updates. Its values may still be close to 0, so the agent's choice there is close to a coin flip. Eight rows in the table were never updated at all (still all zeros). The positions on good-play lines are the rarely visited ones, so they are also the least trained.

### 4.3 Explain the gap

**99.6% against random and losing (or at best drawing) against a person are both correct measurements, of two different things.** The 99.6% measures how well the agent punishes a *random* opponent's blunders. A random O leaves a winning square open most of the time, and the agent has learned to take it. It has never had to deal with an opponent who blocks every threat and sets traps of its own. A person makes positions the training opponent almost never made, and a person can also simply go first, which the agent never practised at all. Against a perfect opponent its win rate is **0%**, even on its best side, because it draws every game. Neither number is wrong. Each one only tells you about the opponent it was measured against. An evaluation is only as good as how closely the test opponent matches the opponent you actually care about.

**The common failure: the model was trained and tested on the same narrow distribution, then used on a different one.** It is the same failure as the model that confused shirts with coats, and the classifier that worked on my own desk and nowhere else. The desk classifier learned my lighting, background and camera. Its test accuracy was high because the test photos came from the same desk. On another desk the inputs were from a different distribution, and accuracy dropped. The shirt/coat model only learned features that separate its training images, and it fails wherever the two classes overlap. The tic-tac-toe agent learned "how to beat a random player". The random player was both its training data and its exam. A high score on a test that looks like training shows the model fits that distribution. It doesn't show the model learned the task. To find out, you have to test on the inputs it will really face: a strong opponent, a different desk, harder images.

---

## Part 5: How I used AI

See [`ai_use.md`](ai_use.md).
