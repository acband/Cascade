import numpy as np
import csv
from ai import get_best_move, is_game_over, compute_initial_hash, is_place_legal, referee_execute_move
from numba import njit

SEARCH_DEPTH = 4

@njit
def execute_random_placement(board: np.ndarray):
    """
    Randomly places 4 stacks of height 3 for each player to start the game.
    """
    for turn in range(8):
        # Alternate players: Blue (1) on even turns, Red (-1) on odd turns
        current_player = -1 if turn % 2 == 0 else 1

        # Pre-allocate an array to hold all valid squares
        valid_squares = np.zeros(64, dtype=np.int8)
        valid_count = 0

        # Scan the board for legal placements
        for sq in range(64):
            if is_place_legal(board, sq, current_player):
                valid_squares[valid_count] = sq
                valid_count += 1

        # Pick a random square from the valid options
        # np.random.randint works perfectly inside Numba @njit
        chosen_idx = np.random.randint(0, valid_count)
        chosen_sq = valid_squares[chosen_idx]

        # Place the stack using your existing function
        board[chosen_sq] = np.int8(3 * current_player)


def generate_self_play_game():
    board = np.zeros(64, dtype=np.int8)
    execute_random_placement(board)

    current_player = -1
    turn_count = 0

    hash_history = np.zeros(400, dtype=np.uint64)
    history_length = 0

    # No bitmasks needed! Just assign it straight to the array.
    hash_history[history_length] = compute_initial_hash(board, True)
    history_length += 1

    game_states = []

    while True:
        game_states.append(board.copy())

        # We no longer pass current_hash in as an argument
        best_move = get_best_move(
            board, SEARCH_DEPTH, current_player,
            hash_history, history_length, turn_count
        )

        board = board.copy()

        # Let Numba handle all the hash logic internally
        history_length = referee_execute_move(board, best_move, hash_history, history_length)
        turn_count += 1

        outcome = is_game_over(
            board, current_player,
            hash_history, history_length, turn_count
        )

        if outcome:
            return game_states, outcome

        current_player *= -1


def build_dataset(num_games, output_file="cascade_dataset.csv"):
    with open(output_file, mode='a', newline='') as file:
        writer = csv.writer(file)

        for i in range(num_games):
            print(f"Generating Game {i + 1}/{num_games}...")

            states, outcome = generate_self_play_game()

            # 1 = Blue won, -1 = Red won, 0 = Draw
            label = 0
            if outcome == 1:
                label = 1
            elif outcome == -1:
                label = -1

            # Write every turn of the game as a new row in the CSV
            for state in states:
                # Flatten the 64-element array and append the label at the end
                row = state.tolist()
                row.append(label)
                writer.writerow(row)


# Run this overnight to generate your first batch of training data!
if __name__ == "__main__":
    build_dataset(num_games=10)