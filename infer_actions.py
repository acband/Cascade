import csv
import numpy as np
from ai import generate_legal_moves, execute_action

# Action constants matching ai.py
ACTION_MOVE = 1
ACTION_EAT = 2
ACTION_CASCADE = 3

def get_drc_name(drc):
    if drc == -8: return "Up"
    if drc == 8: return "Down"
    if drc == -1: return "Left"
    if drc == 1: return "Right"
    return str(drc)


def get_action_name(act):
    if act == ACTION_MOVE: return "MOVE"
    if act == ACTION_EAT: return "EAT"
    if act == ACTION_CASCADE: return "CASCADE"
    return "UNKNOWN"


def infer_actions(filename="cascade_dataset.csv"):
    try:
        with open(filename, mode='r') as file:
            reader = csv.reader(file)
            rows = [row for row in reader if row]

        if len(rows) < 2:
            print("Not enough turns in CSV to infer actions.")
            return

        print("--- Game Move History ---")

        # Loop through each pair of consecutive turns
        for i in range(len(rows) - 1):
            board_current = np.array([int(x) for x in rows[i][:64]], dtype=np.int8)
            board_next = np.array([int(x) for x in rows[i + 1][:64]], dtype=np.int8)

            # The referee script starts the CSV post-placement.
            # Row 0 is Red's turn, Row 1 is Blue's, etc.
            current_player = -1 if i % 2 == 0 else 1
            player_name = "RED" if current_player == -1 else "BLUE"

            # Generate all legal moves for the current player
            legal_moves = np.zeros((128, 3), dtype=np.int8)
            num_moves = generate_legal_moves(board_current, current_player, legal_moves)

            match_found = False

            for m_idx in range(num_moves):
                test_board = board_current.copy()
                move_tuple = legal_moves[m_idx]

                # Execute the move. We pass a dummy hash (0) because
                # we only care about comparing the physical board arrays.
                execute_action(test_board, move_tuple, np.uint64(0))

                # If the resulting board matches Turn N+1, we found the move!
                if np.array_equal(test_board, board_next):
                    src = move_tuple[0]
                    drc = move_tuple[1]
                    action = move_tuple[2]

                    r, c = src // 8, src % 8
                    action_str = get_action_name(action)
                    drc_str = get_drc_name(drc)

                    print(f"Turn {i + 1} [{player_name}]: {action_str} ({r}, {c}) {drc_str}")
                    match_found = True
                    break

            if not match_found:
                print(f"Turn {i + 1} [{player_name}]: ERROR - Could not deduce move.")

    except FileNotFoundError:
        print(f"Error: Could not find '{filename}'. Check the file name.")


if __name__ == "__main__":
    infer_actions()