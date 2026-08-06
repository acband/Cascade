import numpy as np
from numba import njit, uint64, int8
from time import time
from random import choice

# current and baseline nnue generation (UPDATE FOR FUTURE ITERATIONS)
GEN = 1
ARCH = 'dense'

# grid constants
N_LOWER = 0
N_UPPER = 63
BOARD_N = 8
INIT_STACK = 3

# action flags
ACTION_PLACE = 0
ACTION_MOVE = 1
ACTION_EAT = 2
ACTION_CASCADE = 3

# result flags
WIN_RED = -1
WIN_BLUE = 1
DRAW = 2

# alpha beta constants
INIT_SCORE = 10000
WIN_SCORE = 999

# hash values
rng = np.random.default_rng(seed=30024)
ZOBRIST_TABLE = rng.integers(0, 2**64 - 1, size=(64, 25), dtype=np.uint64)
ZOBRIST_TABLE[:, 12] = np.uint64(0)
ZOBRIST_TURN = rng.integers(0, 2**64 - 1, size=(1,), dtype=np.uint64)

# nnue weights
_nnue_data = np.load(f"weights/nnue_weights_{ARCH}_{GEN}.npz")
W1 = _nnue_data['w1'].astype(np.float32)
B1 = _nnue_data['b1'].astype(np.float32)
W2 = _nnue_data['w2'].astype(np.float32)
B2 = _nnue_data['b2'].astype(np.float32)
W3 = _nnue_data['w3'].astype(np.float32)
B3 = _nnue_data['b3'].astype(np.float32)
W4 = _nnue_data['w4'].astype(np.float32)
B4 = _nnue_data['b4'].astype(np.float32)

# transposition table flags and arrays
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2
TT_SIZE = 1048576
tt_keys = np.zeros(TT_SIZE, dtype=np.uint64)
tt_depths = np.zeros(TT_SIZE, dtype=np.int8)
tt_flags = np.zeros(TT_SIZE, dtype=np.int8)
tt_scores = np.zeros(TT_SIZE, dtype=np.float32)
tt_best_moves = np.zeros((TT_SIZE, 3), dtype=np.int8)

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
    board[dest] = src_height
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
        red_count = 0
        blue_count = 0
        for sq in range(64):
            val = board[sq]
            if val < 0:
                red_count += abs(val)
            elif val > 0:
                blue_count += val
        if red_count > blue_count:
            return WIN_RED
        elif blue_count > red_count:
            return WIN_BLUE
        else:
            return DRAW

    # game ongoing
    return 0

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

@njit
def sample_from_probs(probs: np.ndarray) -> int:
    r = np.random.random()
    cumulative = 0.0
    for i in range(len(probs)):
        cumulative += probs[i]
        if r <= cumulative:
            return i
    return len(probs) - 1

@njit
def temperature_select(move_scores: np.ndarray, current_player: int,
                        temperature: float, best_move_idx: int) -> int:
    if temperature <= 0.0:
        return best_move_idx   # greedy — unchanged behavior

    # orient scores so higher = better regardless of side to move
    perspective = move_scores if current_player == 1 else -move_scores

    # normalize scale before dividing by temperature — nn eval (~±900) and
    # material eval (~±24) need very different raw temperatures otherwise
    score_range = np.max(perspective) - np.min(perspective)
    if score_range < 1e-6:
        score_range = 1.0
    scaled = (perspective - np.max(perspective)) / score_range / temperature

    exp_scores = np.exp(scaled)
    probs = exp_scores / np.sum(exp_scores)
    return sample_from_probs(probs)

# ----------------------------------------
# Heuristic functions
# ----------------------------------------

@njit
def trivial_evaluate(board: np.ndarray) -> int:
    score = 0
    for sq in range(64):
        score += board[sq]
    noise = np.random.rand() * 0.1
    return score + noise

@njit
def nn_evaluate(board: np.ndarray) -> int:
    x = board.astype(np.float32)
    x = np.dot(W1, x) + B1
    x = np.maximum(np.float32(0.0), x)
    x = np.dot(W2, x) + B2
    x = np.maximum(np.float32(0.0), x)
    x = np.dot(W3, x) + B3
    x = np.maximum(np.float32(0.0), x)
    x = np.dot(W4, x) + B4
    out_val = np.tanh(x[0])
    return int(out_val * 900)

# ----------------------------------------
# Minimax algorithm and best move retriever
# ----------------------------------------

@njit
def minimax(board: np.ndarray, depth: int, alpha: float, beta: float,
            current_player: int, hash_history: np.ndarray, history_length: int,
            turn_count: int, h: np.uint64, eval_mode: int,
            tt_keys: np.ndarray, tt_depths: np.ndarray, tt_flags: np.ndarray,
            tt_scores: np.ndarray, tt_best_moves: np.ndarray) -> float:
    # terminal node check
    outcome = is_game_over(board, current_player, hash_history, history_length, turn_count)
    if outcome:
        if outcome == WIN_BLUE:
            return WIN_SCORE + depth
        elif outcome == WIN_RED:
            return -WIN_SCORE - depth
        else:
            # 3-fold draws (change values to 999, -999 if these want to be penalised)
            if current_player == 1:
                return 0.0
            else:
                return 0.0

    # TT read check
    original_alpha = alpha
    original_beta = beta
    tt_idx = h % TT_SIZE
    if tt_keys[tt_idx] == h and tt_depths[tt_idx] >= depth:
        score = tt_scores[tt_idx]
        flag = tt_flags[tt_idx]
        if flag == EXACT:
            return score
        elif flag == LOWERBOUND:
            alpha = max(alpha, score)
        elif flag == UPPERBOUND:
            beta = min(beta, score)
        if alpha >= beta:
            return score

    # depth limit check
    if depth == 0:
        if eval_mode == 0:
            return float(trivial_evaluate(board))
        else:
            return float(nn_evaluate(board))

    # move generation
    legal_moves = np.zeros((128, 3), dtype=np.int8)
    num_moves = generate_legal_moves(board, current_player, legal_moves)
    best_move_found = np.zeros(3, dtype=np.int8)

    # search tree
    if current_player == 1:
        max_eval = -INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            eval_score = minimax(next_board, depth - 1, alpha, beta, -1,
                                 hash_history, history_length + 1, turn_count + 1,
                                 next_hash, eval_mode,
                                 tt_keys, tt_depths, tt_flags, tt_scores, tt_best_moves)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move_found = legal_moves[i].copy()
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        # TT write
        tt_keys[tt_idx] = h
        tt_depths[tt_idx] = depth
        tt_scores[tt_idx] = max_eval
        tt_best_moves[tt_idx] = best_move_found
        if max_eval <= original_alpha:
            tt_flags[tt_idx] = UPPERBOUND
        elif max_eval >= original_beta:
            tt_flags[tt_idx] = LOWERBOUND
        else:
            tt_flags[tt_idx] = EXACT
        return max_eval
    else:
        min_eval = INIT_SCORE
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            eval_score = minimax(next_board, depth - 1, alpha, beta, 1,
                                 hash_history, history_length + 1, turn_count + 1,
                                 next_hash, eval_mode,
                                 tt_keys, tt_depths, tt_flags, tt_scores, tt_best_moves)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move_found = legal_moves[i].copy()
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        tt_keys[tt_idx] = h
        tt_depths[tt_idx] = depth
        tt_scores[tt_idx] = min_eval
        tt_best_moves[tt_idx] = best_move_found
        if min_eval <= original_alpha:
            tt_flags[tt_idx] = UPPERBOUND
        elif min_eval >= original_beta:
            tt_flags[tt_idx] = LOWERBOUND
        else:
            tt_flags[tt_idx] = EXACT
        return min_eval

@njit
def _get_best_move(board: np.ndarray, depth: int, current_player: int,
                   hash_history: np.ndarray, history_length: int,
                   turn_count: int, eval_mode: int,
                   tt_keys: np.ndarray, tt_depths: np.ndarray, tt_flags: np.ndarray,
                   tt_scores: np.ndarray, tt_best_moves: np.ndarray,
                   temperature: float) -> tuple[np.ndarray, float]:
    h = hash_history[history_length - 1]
    legal_moves = np.zeros((128, 3), dtype=np.int8)
    num_moves = generate_legal_moves(board, current_player, legal_moves)
    move_scores = np.zeros(num_moves, dtype=np.float32)
    best_move_idx = 0

    alpha = float(-INIT_SCORE)
    beta = float(INIT_SCORE)

    if current_player == 1:
        best_score = float(-INIT_SCORE)
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            score = minimax(next_board, depth - 1, alpha, beta, -1,
                            hash_history, history_length + 1, turn_count + 1,
                            next_hash, eval_mode,
                            tt_keys, tt_depths, tt_flags, tt_scores, tt_best_moves)
            move_scores[i] = score
            if score > best_score:
                best_score = score
                best_move_idx = i
            alpha = max(alpha, best_score)
    else:
        best_score = float(INIT_SCORE)
        for i in range(num_moves):
            next_board = board.copy()
            next_hash = execute_action(next_board, legal_moves[i], h)
            next_hash = toggle_hash_turn(next_hash)
            hash_history[history_length] = next_hash
            score = minimax(next_board, depth - 1, alpha, beta, 1,
                            hash_history, history_length + 1, turn_count + 1,
                            next_hash, eval_mode,
                            tt_keys, tt_depths, tt_flags, tt_scores, tt_best_moves)
            move_scores[i] = score
            if score < best_score:
                best_score = score
                best_move_idx = i
            beta = min(beta, best_score)

    tt_idx = h % TT_SIZE
    tt_keys[tt_idx] = h
    tt_depths[tt_idx] = depth
    tt_scores[tt_idx] = best_score
    tt_flags[tt_idx] = EXACT
    chosen_idx = temperature_select(move_scores, current_player, temperature, best_move_idx)
    tt_best_moves[tt_idx] = legal_moves[chosen_idx].copy()

    return legal_moves[chosen_idx].copy(), best_score

# iterative deepening wrapper
MIN_DEPTH = 5
MIN_TIME = 0.5
def get_best_move(board: np.ndarray, depth: int, current_player: int,
                  hash_history: np.ndarray, history_length: int,
                  turn_count: int, eval_mode: int, temperature=0.0) -> tuple[np.ndarray, float]:
    st = time()
    cur_depth = 1
    best_move = None
    best_eval = 0.0

    # iterative deepening loop
    while True:
        best_move, best_eval = _get_best_move(
        board, cur_depth, current_player, hash_history, history_length, turn_count, eval_mode,
        tt_keys, tt_depths, tt_flags, tt_scores, tt_best_moves, temperature)
        elapsed = time() - st
        if cur_depth >= MIN_DEPTH and elapsed >= MIN_TIME:
            break
        cur_depth += 1

    return best_move, best_eval


# ----------------------------------------
# Deterministic placement phase
# ----------------------------------------

S_TIER = [27, 28, 35, 36]
A_TIER = [19, 20, 26, 34, 29, 37, 43, 44]
B_TIER = [18, 21, 42, 45]
DIAG_STEPS = [-9, -7, 7, 9]
CARD_STEPS = [-8, -1, 1, 8]

# determines if a placement is desirable based on adjacency with friendly stacks
def is_good_placement(board: np.ndarray, dest: int, col: int) -> bool:
    if not is_place_legal(board, dest, col): return False
    for step in DIAG_STEPS + CARD_STEPS:
        if not (0 < dest + step < 64):
            continue
        if board[dest + step] * col > 0:
            return True
    return False

# returns optimal placement phase action based on adjacency rules
def placement_phase(board: np.ndarray, col: int) -> int:
    good_placements = []
    if not any(board):
        # optimal first move
        good_placements = S_TIER
    if np.count_nonzero(board == 0) == 63:
        # first move as second player
        for i in S_TIER:
            if is_place_legal(board, i, col):
                good_placements.append(i)
    else:
        # every other placement action, go down desirability list
        # guaranteed to return something in the 4x4 grid
        for i in S_TIER:
            if is_good_placement(board, i, col):
                good_placements.append(i)
        if not good_placements:
            for i in A_TIER:
                if is_good_placement(board, i, col):
                    good_placements.append(i)
        if not good_placements:
            for i in B_TIER:
                if is_good_placement(board, i, col):
                    good_placements.append(i)
        if not good_placements:
            for i in range(0,64):
                if is_good_placement(board, i, col):
                    good_placements.append(i)
    return choice(good_placements)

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