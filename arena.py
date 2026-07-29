import numpy as np
from referee import execute_random_placement
from ai import (get_best_move, is_game_over, compute_initial_hash,
                referee_execute_move)

EVAL_MATERIAL = 0
EVAL_NNUE = 1
EVAL_OLD_NNUE = -1
SEARCH_DEPTH = 5

def play_arena_game(blue_eval_mode, red_eval_mode):
    """
    Plays a single game where Blue and Red can use different heuristics.
    Returns 1 if Blue wins, -1 if Red wins, 0 for a draw.
    """
    board = np.zeros(64, dtype=np.int8)
    execute_random_placement(board)

    current_player = -1
    turn_count = 0

    hash_history = np.zeros(400, dtype=np.uint64)
    history_length = 0
    hash_history[history_length] = compute_initial_hash(board, True)
    history_length += 1

    while True:
        # Determine which eval mode the current player uses
        current_eval_mode = blue_eval_mode if current_player == 1 else red_eval_mode

        best_move = get_best_move(
            board, SEARCH_DEPTH, current_player,
            hash_history, history_length, turn_count, current_eval_mode
        )

        board = board.copy()
        history_length = referee_execute_move(board, best_move, hash_history, history_length)
        turn_count += 1

        outcome = is_game_over(
            board, current_player,
            hash_history, history_length, turn_count
        )

        if outcome is not None and outcome != 0:
            # Game is definitively over (Win or Draw)
            # Note: You may need to adapt this slightly depending on exactly
            # what your is_game_over function returns for 'ongoing'
            return outcome

        current_player *= -1


def run_matchmaking(num_games=100):
    print(f"--- Starting Arena Matchmaking ({num_games} Games) ---")
    print(f"Depth: {SEARCH_DEPTH}")
    print("Matchup: NNUE (Gen 2) vs Material (Gen 1)\n")

    nnue_wins = 0
    material_wins = 0
    draws = 0

    half_games = num_games // 2

    # Phase 1: NNUE plays as Blue (1), Material plays as Red (-1)
    print("Phase 1: New is Blue, Old is Red")
    for i in range(half_games):
        outcome = play_arena_game(blue_eval_mode=EVAL_NNUE, red_eval_mode=EVAL_MATERIAL)
        if outcome == 1:
            nnue_wins += 1
        elif outcome == -1:
            material_wins += 1
        else:
            draws += 1
        print(f"Game {i + 1}/{half_games} | New Wins: {nnue_wins} | OLd Wins: {material_wins} | Draws: {draws}")

    # Phase 2: Material plays as Blue (1), NNUE plays as Red (-1)
    print("\nPhase 2: Old is Blue, New is Red")
    for i in range(half_games, num_games):
        outcome = play_arena_game(blue_eval_mode=EVAL_MATERIAL, red_eval_mode=EVAL_NNUE)
        if outcome == 1:
            material_wins += 1
        elif outcome == -1:
            nnue_wins += 1
        else:
            draws += 1
        print(f"Game {i + 1}/{num_games} | New Wins: {nnue_wins} | Old Wins: {material_wins} | Draws: {draws}")

    print("\n--- Final Arena Results ---")
    print(f"NNUE (Gen 1) Wins: {nnue_wins}")
    print(f"Material (Gen 0) Wins: {material_wins}")
    print(f"Draws: {draws}")

    win_rate = (nnue_wins / num_games) * 100
    print(f"New Win Rate (including draws): {win_rate:.2f}%")


if __name__ == "__main__":
    run_matchmaking(num_games=100)