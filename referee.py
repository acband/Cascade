import numpy as np
import csv
import concurrent.futures
import multiprocessing
from ai import get_best_move, is_game_over, compute_initial_hash, is_place_legal, referee_execute_move
from numba import njit

SEARCH_DEPTH = 5
GAME_COUNT = 200_000
EVAL_MODE = 0

@njit
def get_temperature(turn_count, random_move_cutoff=20, high_temp=1.0):
    return high_temp if turn_count < random_move_cutoff else 0.0

@njit
def execute_random_placement(board: np.ndarray):
    for turn in range(8):
        current_player = -1 if turn % 2 == 0 else 1
        valid_squares = np.zeros(64, dtype=np.int8)
        valid_count = 0
        for sq in range(64):
            if is_place_legal(board, sq, current_player):
                valid_squares[valid_count] = sq
                valid_count += 1
        chosen_idx = np.random.randint(0, valid_count)
        chosen_sq = valid_squares[chosen_idx]
        board[chosen_sq] = np.int8(3 * current_player)

def generate_self_play_game():
    board = np.zeros(64, dtype=np.int8)
    execute_random_placement(board)

    current_player = -1
    turn_count = 0
    hash_history = np.zeros(400, dtype=np.uint64)
    history_length = 0

    hash_history[history_length] = compute_initial_hash(board, True)
    history_length += 1
    game_states = []

    while True:
        game_states.append(board.copy())

        temp = get_temperature(turn_count)
        best_move = get_best_move(
            board, SEARCH_DEPTH, current_player,
            hash_history, history_length, turn_count, eval_mode=EVAL_MODE, temperature=temp
        )[0]

        board = board.copy()
        history_length = referee_execute_move(board, best_move, hash_history, history_length)
        turn_count += 1

        outcome = is_game_over(
            board, current_player,
            hash_history, history_length, turn_count
        )

        if outcome:
            return game_states, outcome
        current_player *= -1


def build_dataset_parallel(num_games, output_file="cascade_dataset.csv"):
    # Dynamically detect how many CPU cores you have available
    num_cores = multiprocessing.cpu_count()
    print(f"Engine starting on {num_cores} parallel CPU cores at Depth {SEARCH_DEPTH}...")

    # We open the file in the MAIN process.
    # This ensures multiple cores don't try to write to the file simultaneously and corrupt it.
    with open(output_file, mode='a', newline='') as file:
        writer = csv.writer(file)

        # Launch the multiprocessing pool
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
            # Submit all games to the worker queue
            futures = [executor.submit(generate_self_play_game) for _ in range(num_games)]

            completed = 0
            # as_completed yields futures the exact second they finish executing
            for future in concurrent.futures.as_completed(futures):
                states, outcome = future.result()
                completed += 1
                if completed % 100 == 0:
                    print(f"Game {completed}/{num_games} completed.")

                # Translate outcome to CSV label
                label = 0
                if outcome == 1:
                    label = 1
                elif outcome == -1:
                    label = -1

                # Write the game to the CSV
                for state in states:
                    row = state.tolist()
                    row.append(label)
                    writer.writerow(row)

if __name__ == "__main__":
    build_dataset_parallel(num_games=GAME_COUNT)