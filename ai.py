import numpy as np
from numba import njit, uint64, int8

# just for reference
DIRECTIONS = {'left': -1,
              'right': 1,
              'up': -8,
              'down': 8}

N_LOWER = 0
N_UPPER = 63
BOARD_N = 8
INIT_STACK = 3

ACTION_PLACE = 0
ACTION_MOVE = 1
ACTION_EAT = 2
ACTION_CASCADE = 3

WIN_RED = -1
WIN_BLUE = 1
DRAW = 2

INIT_SCORE = 10000
WIN_SCORE = 999

BOARD = np.zeros(64, dtype=np.int8)

rng = np.random.default_rng(seed=30024)
ZOBRIST_TABLE = rng.integers(0, 2**64 - 1, size=(64, 25), dtype=np.uint64)
ZOBRIST_TABLE[:, 12] = np.uint64(0)
ZOBRIST_TURN = rng.integers(0, 2**64 - 1, size=(1,), dtype=np.uint64)

# ----------------------------------------
# Helpers
# ----------------------------------------

@njit
def is_step_valid(src: int, drc: int) -> bool:
    if drc == -1 and src % BOARD_N == 0:
        return False
    if drc == 1 and src % BOARD_N == 7:
        return False
    if src + drc < N_LOWER:
        return False
    if src + drc > N_UPPER:
        return False
    return True

# ----------------------------------------
# Hash Functions
# ----------------------------------------

@njit
def compute_initial_hash(board: np.ndarray, col: bool) -> uint64:
    """ Calculates the Zobrist hash of a board. """
    h = np.uint64(0)
    for sq in range(64):
        val = board[sq]
        if val != 0:
            # map piece value (-12 to 12) to an array index (0 to 24)
            i = val + 12
            h ^= ZOBRIST_TABLE[sq, i]
    if col > 0:
        h ^= ZOBRIST_TURN[0]
    return h

@njit
def update_hash_piece(current_hash: uint64, sq: int, old_val: int, new_val: int) -> uint64:
    """ Incrementally updates the hash when a piece moves or changes height. """
    h = current_hash
    # out with the old
    if old_val != 0:
        old_idx = old_val + 12
        h ^= ZOBRIST_TABLE[sq, old_idx]
    # in with the new
    if new_val != 0:
        new_idx = new_val + 12
        h ^= ZOBRIST_TABLE[sq, new_idx]
    return h

@njit
def toggle_hash_turn(current_hash: uint64) -> uint64:
    """ XORs the turn state. Should be called at the end of every turn. """
    return current_hash ^ ZOBRIST_TURN[0]

# ----------------------------------------
# Legality checkers
# ----------------------------------------

@njit
def is_place_legal(board: np.ndarray, dest: int, col: int) -> bool:
    if board[dest] != 0:
        return False
    if dest % BOARD_N != 0 and board[dest-1] * col < 0:
        return False
    if dest % BOARD_N != 7 and board[dest+1] * col < 0:
        return False
    if dest >= BOARD_N and board[dest-8] * col < 0:
        return False
    if dest <= 55 and board[dest+8] * col < 0:
        return False
    return True

@njit
def is_move_legal(board: np.ndarray, src: int, drc: int) -> bool:
    if not is_step_valid(src, drc):
        return False
    if board[src] * board[src+drc] < 0:
        return False
    return True

@njit
def is_eat_legal(board: np.ndarray, src: int, drc: int) -> bool:
    if not is_step_valid(src, drc):
        return False
    if board[src] * board[src + drc] >= 0:
        return False
    if abs(board[src]) < abs(board[src + drc]):
        return False
    return True

@njit
def is_cascade_legal(board: np.ndarray, src: int, drc: int) -> bool:
    if abs(board[src]) < 2:
        return False
    return is_step_valid(src, drc)

# ----------------------------------------
# Action execution
# ----------------------------------------

@njit
def place(board: np.ndarray, dest: int, col: int, h: uint64) -> uint64:
    init_stack_c = INIT_STACK * col
    board[dest] = init_stack_c
    return update_hash_piece(h, dest, 0, init_stack_c)

@njit
def move(board: np.ndarray, src: int, drc: int, h: uint64) -> uint64:
    dest = src + drc
    src_height = board[src]
    dest_height = board[dest]
    new_dest_height = dest_height + src_height

    h = update_hash_piece(h, src, src_height, 0)
    board[src] = 0

    h = update_hash_piece(h, dest, dest_height, new_dest_height)
    board[dest] = new_dest_height
    return h

@njit
def eat(board: np.ndarray, src: int, drc: int, h: uint64) -> uint64:
    dest = src + drc
    src_height = board[src]
    dest_height = board[dest]

    h = update_hash_piece(h, src, src_height, 0)
    board[src] = np.int8(0)

    h = update_hash_piece(h, dest, dest_height, 0)
    h = update_hash_piece(h, dest, 0, src_height)
    board[dest] = board[src]
    return h

@njit
def cascade(board: np.ndarray, src: int, drc: int, h: uint64) -> uint64:
    height = board[src]
    col = np.int8(1 if height > 0 else -1)

    h = update_hash_piece(h, src, height, 0)
    board[src] = np.int8(0)

    curr = src
    for _ in range(abs(height)):
        # pushed token off edge of board
        if not is_step_valid(curr, drc):
            break
        curr += drc
        # pushing logic
        if board[curr] != 0:
            end = curr
            while is_step_valid(end, drc) and board[end + drc] != 0:
                end += drc
            p = end
            while True:
                next_p = p + drc
                p_height = board[p]
                h = update_hash_piece(h, p, p_height, 0)
                if is_step_valid(p, drc):
                    h = update_hash_piece(h, next_p, 0, p_height)
                    board[next_p] = p_height
                board[p] = np.int8(0)
                if p == curr:
                    break
                p -= drc
        h = update_hash_piece(h, curr, 0, col)
        board[curr] = col
    return h

# ----------------------------------------
# Minimax helper functions
# ----------------------------------------

@njit
def generate_legal_moves(board: np.ndarray, col: int, move_list: np.ndarray) -> int:
    """
    Scans the board and fills move_list with legal moves.
    current_player: -1 for Red, 1 for Blue.
    move_list: A pre-allocated array of 3-tuples (representing the action).
    Returns: The total number of valid moves found.
    """
    count = 0
    directions = (-8, 8, -1, 1)
    for sq in range(64):
        if board[sq] * col > 0:
            for drc in directions:
                if is_eat_legal(board, sq, drc):
                    move_list[count, 0] = sq
                    move_list[count, 1] = drc
                    move_list[count, 2] = ACTION_EAT
                    count += 1
    for sq in range(64):
        if board[sq] * col > 0:
            for drc in directions:
                if is_cascade_legal(board, sq, drc):
                    move_list[count, 0] = sq
                    move_list[count, 1] = drc
                    move_list[count, 2] = ACTION_CASCADE
                    count += 1
    for sq in range(64):
        if board[sq] * col > 0:
            for drc in directions:
                if is_move_legal(board, sq, drc):
                    move_list[count, 0] = sq
                    move_list[count, 1] = drc
                    move_list[count, 2] = ACTION_MOVE
                    count += 1
    return count

@njit
def is_game_over(board: np.ndarray, current_player: int,
                 hash_history: np.ndarray, history_length: int,
                 turn_count: int) -> int:
    # elimination check
    red_tokens = False
    blue_tokens = False
    for sq in range(64):
        v = board[sq]
        if v < 0:
            red_tokens = True
        elif v > 0:
            blue_tokens = True
        if red_tokens and blue_tokens:
            break
    if red_tokens and not blue_tokens:
        return WIN_RED
    elif blue_tokens and not red_tokens:
        return WIN_BLUE

    # threefold repetition check
    h = hash_history[history_length - 1]
    repetition_count = 0
    for i in range(history_length):
        if hash_history[i] == h:
            repetition_count += 1
    if repetition_count >= 3:
        return DRAW

    # stalemate check
    legal_moves = np.zeros((128, 3), dtype=np.int8)
    num_moves = generate_legal_moves(board, current_player, legal_moves)
    if num_moves == 0:
        return DRAW

    # 300 turn limit
    if turn_count >= 300:
        if red_tokens > blue_tokens:
            return WIN_RED
        elif blue_tokens > red_tokens:
            return WIN_BLUE
        else:
            return DRAW

    # game ongoing
    return 0

@njit
def trivial_evaluate(board: np.ndarray) -> int:
    score = 0
    for sq in range(64):
        score += board[sq]
    noise = np.random.rand() * 0.1
    return score + noise


@njit
def execute_action(board: np.ndarray, move_tuple: np.ndarray, current_hash: np.uint64):
    src = move_tuple[0]
    drc = move_tuple[1]
    action = move_tuple[2]

    if action == ACTION_MOVE:
        return move(board, src, drc, current_hash)
    elif action == ACTION_EAT:
        return eat(board, src, drc, current_hash)
    elif action == ACTION_CASCADE:
        return cascade(board, src, drc, current_hash)
    return current_hash

# ----------------------------------------
# Minimax algorithm and best move retriever
# ----------------------------------------

@njit
def minimax(board: np.ndarray, depth: int, alpha: float, beta: float,
               current_player: int, hash_history: np.ndarray, history_length: int,
               turn_count: int, h: np.uint64) -> float:
    # terminal node check
    outcome = is_game_over(board, current_player, hash_history, history_length, turn_count)
    if outcome:
        if outcome == WIN_BLUE:
            return WIN_SCORE + depth
        elif outcome == WIN_RED:
            return -WIN_SCORE - depth
        else:
            return 0
    # depth limit check
    if depth == 0:
        return trivial_evaluate(board)

    # move generation
    legal_moves = np.zeros((128, 3), dtype=np.int8)
    num_moves = generate_legal_moves(board, current_player, legal_moves)

    # search tree
    if current_player == 1:
        max_eval = -INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            eval_score = minimax(next_board, depth - 1, alpha, beta, -1,
                                    hash_history, history_length + 1, turn_count + 1, next_hash)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            eval_score = minimax(next_board, depth - 1, alpha, beta, 1,
                                    hash_history, history_length + 1, turn_count + 1, next_hash)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval

@njit
def get_best_move(board: np.ndarray, depth: int, current_player: int,
                  hash_history: np.ndarray, history_length: int,
                  turn_count: int) -> np.ndarray:
    """ root call for the minimax search. """
    # move generation
    h = hash_history[history_length - 1]
    legal_moves = np.zeros((128, 3), dtype=np.int8)
    num_moves = generate_legal_moves(board, current_player, legal_moves)
    best_move_idx = 0

    # search
    if current_player == 1:
        best_score = -INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            score = minimax(next_board, depth - 1, -INIT_SCORE, INIT_SCORE, -1,
                               hash_history, history_length + 1, turn_count + 1, next_hash)
            if score > best_score:
                best_score = score
                best_move_idx = i
    else:
        best_score = INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            score = minimax(next_board, depth - 1, -INIT_SCORE, INIT_SCORE, 1,
                               hash_history, history_length + 1, turn_count + 1, next_hash)
            if score < best_score:
                best_score = score
                best_move_idx = i
    return legal_moves[best_move_idx].copy()

# ----------------------------------------
# Referee helpers
# ----------------------------------------

@njit
def referee_execute_move(board: np.ndarray, move_tuple: np.ndarray,
                         hash_history: np.ndarray, history_length: int) -> int:
    """ Helper to completely hide the 64-bit hash from pure Python. """
    h = hash_history[history_length - 1]
    h = execute_action(board, move_tuple, h)
    h ^= ZOBRIST_TURN[0]
    hash_history[history_length] = h
    return history_length + 1