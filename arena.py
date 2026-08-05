import numpy as np
from referee import execute_random_placement
from ai import (get_best_move, is_game_over, compute_initial_hash,
                referee_execute_move, tt_keys)
from ai import GEN, ARCH, OLD_GEN, OLD_ARCH

EVAL_MATERIAL = 0
EVAL_NNUE = 1
EVAL_OLD_NNUE = -1

SEARCH_DEPTH = 3
EVAL_OLD = EVAL_OLD_NNUE
EVAL_NEW = EVAL_NNUE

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
        tt_keys.fill(0)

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
    NEW = f'{ARCH}_{GEN}'
    OLD = f'{OLD_ARCH}_{OLD_GEN}'
    print(f"Match between {NEW} vs {OLD}")

    new_wins = 0
    old_wins = 0
    draws = 0

    half_games = num_games // 2

    print(f"Phase 1: {NEW} is Blue, {OLD} is Red")
    for i in range(half_games):
        outcome = play_arena_game(blue_eval_mode=EVAL_NEW, red_eval_mode=EVAL_OLD)
        if outcome == 1:
            new_wins += 1
        elif outcome == -1:
            old_wins += 1
        else:
            draws += 1
        print(f"Game {i + 1}/{half_games} | New Wins: {new_wins} | Old Wins: {old_wins} | Draws: {draws}")

    print(f"\nPhase 2: {OLD} is Blue, {NEW} is Red")
    for i in range(half_games, num_games):
        outcome = play_arena_game(blue_eval_mode=EVAL_OLD, red_eval_mode=EVAL_NEW)
        if outcome == 1:
            old_wins += 1
        elif outcome == -1:
            new_wins += 1
        else:
            draws += 1
        print(f"Game {i + 1}/{num_games} | New Wins: {new_wins} | Old Wins: {old_wins} | Draws: {draws}")

    print("\n--- Final Arena Results ---")
    print(f"New Wins: {new_wins}")
    print(f"Old Wins: {old_wins}")
    print(f"Draws: {draws}")

    win_rate = (new_wins / num_games) * 100
    print(f"New Win Rate (including draws): {win_rate:.2f}%")


if __name__ == "__main__":
    run_matchmaking(num_games=100)