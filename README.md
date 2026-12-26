# Cascade

A web implementation of **Cascade**, a two-player board game created by the University of Melbourne for their COMP30024 Artificial Intelligence course, plus a self-learning AI opponent. The AI is a Numba-compiled alpha-beta search whose evaluation is a small NNUE-style neural network trained from self-play.

---

## Cascade rules summarised

- **Board:** 8x8, with cells addressed as `(row, col)`. Red always moves first.
- **Placement phase:** players alternate placing four stacks of height 3 each (8 turns total). You may not place next to an enemy stack.
- **Play phase:** each turn you do one of three things.
  - **MOVE** a stack into an adjacent empty cell, or merge it into an adjacent friendly stack.
  - **EAT** an adjacent enemy stack whose height is less than or equal to yours.
  - **CASCADE** a stack of height `h >= 2` in one direction. The stack is removed and spreads into single tokens over the next `h` cells. Any stack in the way is pushed ahead, and can be pushed of the board.
- **Goal**: To eliminate all opposing team's tokens.

> *A more in-depth look at the rules including examples of moves is included in `how_to_play.pdf`, a game specification provided by the University of Melbourne.*

---

## Running and playing the game

To start the interface, run `uvicorn server:app --reload` in the terminal and open <http://localhost:8000>.

In this web implementation, you can either play vs the AI or play vs a friend via link sharing.

### Playing vs a friend

For testing this mode on one device (one tab for each player), simply copy the corresponding link given to you when selecting this mode into a separate tab. For playing versus another device on the same network, instead start the interface with `uvicorn server:app --host X.X.X.X --port 8000`, where X.X.X.X is the IP address of the device. To retrieve this address, run the following commands depending on the operating system of the device:
- Linux: `hostname -I `
- macOS: `ipconfig getifaddr en0`
- Windows: `ipconfig`, then the IPv4 address

Once both players have entered the game (displayed by a white outline around the colour indicator in the top left), play can begin. If one player leaves the game, this will be displayed via the white outline disappearing, and an option to exit the game appearing.

---

## Project layout

| File                 | Role                                                                                                                                                                                   |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `engine.py`          | Reference implementation of the rules in plain Python (`CascadeBoard`): placement, move, eat, cascade, end conditions, move history and snapshots. Used by the web server.             |
| `ai.py`              | The AI. A flat-array re-implementation of the rules for speed, plus Zobrist hashing, a transposition table, alpha-beta search, evaluation functions and the placement-phase heuristic. |
| `server.py`          | FastAPI backend: game rooms, state polling, move validation through `engine.py`, AI turns in a thread pool, draw, resign and rematch logic.                                            |
| `index.html`         | Single-page frontend: lobby, board, move history, evaluation bar, game-over dialogs.                                                                                                   |
| `referee.py`         | Parallel self-play data generation, written to `cascade_dataset.csv`.                                                                                                                  |
| `process_data.py`    | Converts the CSV into 1M-row `int8` `.npy` chunks in `dataset_chunks/`.                                                                                                                |
| `nn_trainer.py`      | Trains the network on the chunks with PyTorch.                                                                                                                                         |
| `extract_weights.py` | Exports the trained PyTorch weights to a NumPy `.npz` that `ai.py` loads.                                                                                                              |

---

## Training pipeline

Labels are the final game result: `+1` for a Blue win, `-1` for a Red win and `0` for a draw. Every position from a game gets that game's label. Draws are kept in the training data. The general training pipeline went as follows:

```bash
# 1. Generate self-play games (appends to cascade_dataset.csv)
python referee.py

# 2. Convert the CSV to binary chunks in dataset_chunks/
python process_data.py

# 3. Train. Writes NNUEs/cascade_nnue_<ARCH>_<GEN>.pth
python nn_trainer.py

# 4. Export the weights to weights/nnue_weights_<ARCH>_<GEN>.npz
python extract_weights.py

# 5. Compare generations by having them play a number of games against each other
```

Configuration lives in module-level constants:

| Setting                                   | Where                                          | Meaning                                                                                  |
|-------------------------------------------|------------------------------------------------|------------------------------------------------------------------------------------------|
| `GAME_COUNT`, `SEARCH_DEPTH`, `EVAL_MODE` | `referee.py`                                   | How many games, the search depth intended for self-play, and which evaluator plays them. |
| `ARCH`, `GEN`                             | `ai.py`, `nn_trainer.py`, `extract_weights.py` | Which weights file to load, train or export.                                             |
| `epochs`                                  | `nn_trainer.py`                                | Number of passes over the data for training. Defaults to 1.                              |

`ARCH` was a setting used to test different board representations for the AI. Variations of the currently used 'dense board architecture' are unused in the current implementation.

---

## How the AI works

**Board representation**

Since cascade has different pieces and piece interaction mechanics than well-researched games like chess, board representation was the main open-ended design decision. In the end, a simple flat `int8` array of 64 squares (`index = row * 8 + col`) was used. The sign gives the colour (positive is Blue, negative is Red) and the magnitude is the stack height. Other options for the representation were tested, including a sparse dictionary architecture which was abandoned early due to the significant overhead of creating and deleting keys, and a hexadecimal version (hexadecimal in order to store the height of each
occupied square) of the commonly used bitboard which performed significantly worse in
speed tests to the nparray likely due to the efficiency differences of creating test boards
for the search algorithms (arrays use a C-level ‘.copy()’ function as opposed to the
bitboard’s python-level math).

**Search** (`ai.py`)
- Alpha-beta minimax compiled with Numba.
- Iterative deepening, with a minimum depth of 5 and a minimum thinking time of 0.5 s (`MIN_DEPTH`, `MIN_TIME`) for timely but reasonable live play.
- Zobrist hashing, updated incrementally as moves are applied.
- A transposition table (about 1M entries) with exact, lower-bound and upper-bound flags.
- Repetition, stalemate, elimination and turn-limit detection inside the search.
- Move generation orders EAT first, then CASCADE, then MOVE to efficiently prune volatile moves first.

**Evaluation modes**
- **Material** (`eval_mode = 0`): the signed sum of all stack heights, plus tiny noise to break ties for variation in self-play. This is generation 0 and the baseline.
- **NNUE-style network** (`eval_mode = 1`): a small MLP, `64 -> 256 -> 128 -> 32 -> 1`, with ReLU activations and a `tanh` output. The score is scaled by 900 to sit below the win score of 999. Used in the server.

**Root move randomisation.** For self-play only, the root move is sampled from a temperature softmax over the root move scores. This adds diversity to the training games. The scores are normalised first so one temperature works for both evaluators. `referee.py` uses temperature 1.0 for the first 20 plies and plays greedily after that. The server use temperature 0.

**Placement phase.** Placement is not searched. The AI uses a hand-written priority list: central squares first, then expanding outwards, preferring squares adjacent to its own stacks. This is simply what I observed to be the best general play-style in my own play and development of the AI.

---

## Features tested but not in current implementation

- **Boot-strapped generations**: The training pipeline was developed to allow for future generations to learn off of self-play from previous generations, however, after the first generation of the nnue was developed, bootstrapping was not observed to improve the strength of the engine, in fact in all variations tested it decreased the strength. This is presumed to be because I couldn't provide future generations with enough data to improve, since the nnue architecture took far more computing power (and hence run-time for data generation) than the baseline heuristic evaluator.
- **A sparse board architecture**: Instead of the raw board, a set of binary features was also tested as a chess engine style board representation. A single shared EmbeddingBag feature transformer feeds two accumulators, one Blue-relative and one Red-relative. The Red one is mirrored 180 degrees (sq |-> 63 - sq), so one weight means "a friendly stack of height N here" for either colour. The dense board architecture seemed to beat out this representation in testing, despite allowing for a proper efficiently-updatable evaluation.
- **Quiescence search**: A search technique that cuts down general search depth in favour for exploring volatile positions until they are resolved. The tradeoff in this case was not observed to make the engine stronger.