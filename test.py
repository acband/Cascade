import csv
import numpy as np
from ai import nn_evaluate, nn_evaluate_old, generate_legal_moves, is_game_over
from termcolor import colored

def analyze_dataset_outcomes(file_path="cascade_dataset.csv"):
    total_rows = 0
    draws = 0
    red_wins = 0
    blue_wins = 0
    invalid_rows = 0

    try:
        with open(file_path, mode='r') as file:
            reader = csv.reader(file)
            for row in reader:
                # progress
                if total_rows and total_rows % 1_000_000 == 0:
                    print(f'done {total_rows}')

                # Skip empty lines if any exist
                if not row:
                    continue
                elif len(row) != 65:
                    invalid_rows += 1
                    continue

                total_rows += 1
                outcome = int(row[-1])
                if outcome == 0:
                    draws += 1
                elif outcome == -1:
                    red_wins += 1
                elif outcome == 1:
                    blue_wins += 1

        if total_rows == 0:
            print("The CSV is empty.")
            return

        draw_pct = (draws / total_rows) * 100
        red_pct = (red_wins / total_rows) * 100
        blue_pct = (blue_wins / total_rows) * 100

        print(f"--- Dataset Analysis: {file_path} ---")
        print(f"Total Rows (Positions): {total_rows}")
        print(f"Invalid Rows: {invalid_rows}")
        print(f"Draws:      {draws} ({draw_pct:.2f}%)")
        print(f"Red Wins:   {red_wins} ({red_pct:.2f}%)")
        print(f"Blue Wins:  {blue_wins} ({blue_pct:.2f}%)")

    except FileNotFoundError:
        print(f"Error: Could not find '{file_path}'. Make sure the script is in the same folder.")

def placement_arrangement(board: np.ndarray) -> bool:
    red_mat = 0
    blue_mat = 0
    for v in board:
        if v == 0:
            continue
        elif v < 0:
            red_mat -= v
        elif v > 0:
            blue_mat += v
    return red_mat == 12 and blue_mat == 12


data = np.load("dataset_chunks/chunk_0000.npy")
boards = data[:, :64].astype(np.int8)
labels = data[:, 64]
last_board_placement = True
game_lengths = []
length = 0
max_length_count = 0
min_length = 301
min_length_games = []
total_games = 0
first = boards[0]
for i in range(len(boards)):
    b = boards[i]
    if np.array_equal(first, b):
        print(i)
    if placement_arrangement(b):
        if not last_board_placement:
            game_lengths.append(length)
            if length == 300:
                max_length_count += 1
            if length < min_length:
                min_length = length
                min_length_games = boards[i-length:i+1]
            total_games += 1
            length = 0
        last_board_placement = True
    else:
        last_board_placement = False
    length += 1
print(f'min length: {min_length}')
print(f'300-turn games: {max_length_count} / {total_games} ({round(100*max_length_count/total_games, 2)}%)')
print('min length game:')
for b in min_length_games:
    for i in range(0,8):
        for j in range(0,8):
            v = b[i*8 + j]
            if j != 7: f_v = b[i*8 + j + 1]
            if f_v < 0:
                if v == 0:
                    print(v, end=' ')
                elif v < 0:
                    print(colored(v, 'red'), end=' ')
                else:
                    print(colored(v, 'blue'), end=' ')
            else:
                if v == 0:
                    print(v, end='  ')
                elif v < 0:
                    print(colored(v, 'red'), end='  ')
                else:
                    print(colored(v, 'blue'), end='  ')
        print('')
    print('')