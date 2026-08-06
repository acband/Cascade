import uuid
import time
import numpy as np
from fastapi import FastAPI, HTTPException, Response, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict
from engine import CascadeBoard, ActionType, Player
import asyncio
from starlette.concurrency import run_in_threadpool

# --- AI IMPORTS ---
EVAL_MODE = 1
try:
    from ai import get_best_move, compute_initial_hash, placement_phase, place, nn_evaluate
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    print("WARNING: ai.py not found.")

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

active_games: Dict[str, Optional[CascadeBoard]] = {}
player_activity: Dict[str, Dict[str, float]] = {}
rematch_votes: Dict[str, set] = {}
draw_offers: Dict[str, Dict[str, float]] = {}
player_abandoned: Dict[str, set] = {}


class MoveRequest(BaseModel):
    game_id: str
    player_color: str
    action_type: str
    start_r: int
    start_c: int
    target_r: Optional[int] = None
    target_c: Optional[int] = None
    dir_r: Optional[int] = None
    dir_c: Optional[int] = None
    is_ai: Optional[bool] = False  # Added to track AI games

def delete_game_data(game_id: str):
    active_games.pop(game_id, None)
    player_activity.pop(game_id, None)
    rematch_votes.pop(game_id, None)
    player_abandoned.pop(game_id, None)
    if 'draw_offers' in globals():
        draw_offers.pop(game_id, None)

@app.on_event("startup")
def startup_event():
    """Warms up the Numba compiler so the first player doesn't experience lag."""
    if not AI_AVAILABLE:
        return

    # trigger the JIT compilation
    dummy_board = np.zeros(64, dtype=np.int8)
    dummy_history = np.zeros(400, dtype=np.uint64)
    dummy_history[0] = compute_initial_hash(dummy_board, True)
    get_best_move(
        board=dummy_board, depth=1, current_player=1,
        hash_history=dummy_history, history_length=1,
        turn_count=0, eval_mode=1
    )

def update_ai_state(game: CascadeBoard):
    """Synchronizes the Python CascadeBoard to the AI's required Numpy arrays."""
    if getattr(game, 'np_board', None) is None:
        game.np_board = np.zeros(64, dtype=np.int8)
        game.np_hash_history = np.zeros(400, dtype=np.uint64)
        game.np_history_length = 0
        game.ai_is_thinking = False

    # 1. Rebuild the flat np_board from the Python grid
    game.np_board.fill(0)
    for (r, c), stack in game.grid.items():
        val = stack.height if stack.color == Player.BLUE else -stack.height
        game.np_board[r * 8 + c] = val

    # 2. Compute the current Zobrist hash
    is_red = (game.current_turn == Player.RED)
    new_hash = compute_initial_hash(game.np_board, is_red)

    # 3. Append to history strictly if it's a new turn (avoids duplication)
    if game.np_history_length == 0 or game.np_hash_history[game.np_history_length - 1] != new_hash:
        game.np_hash_history[game.np_history_length] = new_hash
        game.np_history_length += 1


def execute_ai_turn(game_id: str):
    """Runs the AI search in a background task and applies the result."""
    game = active_games.get(game_id)
    if not game or game.check_game_over()[1]:
        if game:
            game.ai_is_thinking = False
        return

    current_player = -1 if game.current_turn == Player.RED else 1

    try:
        update_ai_state(game)

        # --- AI PLACEMENT PHASE ---
        if game.is_placement_phase:
            coord = placement_phase(game.np_board, current_player)
            r = coord // 8
            c = coord % 8
            game.attempt_action(ActionType.PLACE, (r,c))

            # If the AI just dropped the 8th piece, init the numpy arrays for the Play Phase
            if not game.is_placement_phase:
                update_ai_state(game)

        # --- AI PLAY PHASE ---
        else:
            # Execute JIT Engine Search
            best_move, best_score = get_best_move(
                board=game.np_board,
                depth=5,
                current_player=current_player,
                hash_history=game.np_hash_history,
                history_length=game.np_history_length,
                turn_count=game.play_phase_turns,
                eval_mode=EVAL_MODE
            )
            if not hasattr(game, 'eval_history'):
                game.eval_history = {0: 0.0}
            game.eval_history[len(game.move_history)] = float(best_score) / 100.0

            # Translate Numba `[src, drc, action]` array back to Python coordinates
            src, drc, action = best_move
            r, c = int(src // 8), int(src % 8)
            start_coord = (r, c)
            if drc == -8:
                dr, dc = -1, 0
            elif drc == 8:
                dr, dc = 1, 0
            elif drc == -1:
                dr, dc = 0, -1
            elif drc == 1:
                dr, dc = 0, 1
            else:
                dr, dc = 0, 0

            # Execute on the server Python board
            if action == 1 or action == 2:
                target_coord = (r + dr, c + dc)
                act_type = ActionType.MOVE if action == 1 else ActionType.EAT
                game.attempt_action(act_type, start_coord, target_coord)
            elif action == 3:
                direction = (dr, dc)
                game.attempt_action(ActionType.CASCADE, start_coord, direction=direction)

            if not hasattr(game, 'eval_history'):
                game.eval_history = {0: 0.0}
            else:
                game.eval_history[len(game.move_history)] = float(best_score) / 100.0

            # Sync AI's resulting board state to the numpy arrays
            update_ai_state(game)

    except Exception as e:
        import traceback
        print(f"FATAL AI ERROR: {e}", flush=True)
        traceback.print_exc()
    finally:
        game.ai_is_thinking = False


async def trigger_ai_delayed(game_id: str):
    """Locks the game state, yields for 0.1s, then runs the AI."""
    game = active_games.get(game_id)
    if not game or game.check_game_over()[1]:
        return

    # 1. LOCK THE AI IMMEDIATELY BEFORE SLEEPING
    # This completely eliminates the race condition and stops double-queueing.
    if getattr(game, 'ai_is_thinking', False):
        return
    game.ai_is_thinking = True

    try:
        # 2. Yield so the human's move renders on the frontend
        await asyncio.sleep(0.1)
        # 3. Run the heavy AI math in the background
        await run_in_threadpool(execute_ai_turn, game_id)
    except Exception as e:
        print(f"Error in delayed AI trigger: {e}", flush=True)
        game.ai_is_thinking = False

# --- STANDARD ROUTES ---

@app.get("/")
def serve_index():
    return FileResponse("index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.post("/api/create")
def create_game():
    game_id = str(uuid.uuid4())[:6].upper()
    active_games[game_id] = None
    return {
        "game_id": game_id,
        "red_link": f"/?game={game_id}&player=RED",
        "blue_link": f"/?game={game_id}&player=BLUE"
    }


@app.get("/api/state/{game_id}")
def get_state(game_id: str, player: Optional[str] = None, move: Optional[str] = None):
    if game_id not in active_games:
        raise HTTPException(status_code=404, detail="Game not found")

    if active_games[game_id] is None:
        active_games[game_id] = CascadeBoard()

    current_time = time.time()
    if player in ["RED", "BLUE"]:
        if game_id not in player_activity:
            player_activity[game_id] = {}
        player_activity[game_id][player] = current_time

    game = active_games[game_id]

    opp_color = "BLUE" if player == "RED" else "RED"
    abandoned = player_abandoned.get(game_id, set())
    last_seen = player_activity.get(game_id, {}).get(opp_color, 0.0)

    if opp_color in abandoned or (last_seen > 0 and current_time - last_seen > 10.0):
        opponent_status = "LEFT"
    elif last_seen == 0.0:
        opponent_status = "WAITING"
    else:
        opponent_status = "PRESENT"

    votes = rematch_votes.get(game_id, set())
    voted_rematch = player in votes
    target_board = game.get_ui_state()

    if move is not None:
        move_idx = int(move)
        if 0 <= move_idx < len(game.state_snapshots):
            target_board = game.state_snapshots[move_idx]

    draw_info = draw_offers.get(game_id)
    if draw_info and current_time - draw_info["time"] <= 15.0:
        draw_offered_by = draw_info["player"]
        draw_time_remaining = 15.0 - (current_time - draw_info["time"])
    else:
        draw_offered_by = None
        draw_time_remaining = 0

    # calculate eval score
    eval_score = getattr(game, 'last_eval_score', 0.0)

    response_data = {
        "turn": game.current_turn.value,
        "phase": "PLACEMENT" if game.is_placement_phase else "PLAY",
        "board": target_board,
        "history": game.move_history,
        "opponent_status": opponent_status,
        "voted_rematch": voted_rematch,
        "draw_offered_by": draw_offered_by,
        "draw_time_remaining": draw_time_remaining,
        "is_ai_mode": getattr(game, 'is_ai', False),
        "eval_history": getattr(game, 'eval_history', {0: 0.0})
    }

    winner, end_method = game.check_game_over()
    if end_method and not voted_rematch:
        response_data["game_result"] = winner.value if winner else None
        response_data["end_method"] = end_method

    return response_data


@app.post("/api/action")
def take_action(req: MoveRequest, background_tasks: BackgroundTasks):
    if req.game_id not in active_games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = active_games[req.game_id]
    if game is None:
        raise HTTPException(status_code=400, detail="Game has not started yet")

    if req.player_color != game.current_turn.name:
        raise HTTPException(status_code=403, detail="Not your turn")

    try:
        action = ActionType(req.action_type)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Action Type")

    start_coord = (req.start_r, req.start_c)
    target_coord = (req.target_r, req.target_c) if req.target_r is not None else None
    direction = (req.dir_r, req.dir_c) if req.dir_r is not None else None

    success = game.attempt_action(action, start_coord, target_coord, direction)
    if not success:
        raise HTTPException(status_code=400, detail="Illegal move attempted.")

    # AI ROUTING: If playing against AI, trigger its turn in the background immediately
    if req.is_ai and not game.check_game_over()[1]:
        background_tasks.add_task(trigger_ai_delayed, req.game_id)

    return {"message": "Action successful"}


@app.post("/api/ai_ping/{game_id}")
def ai_ping(game_id: str, ai_color: str, background_tasks: BackgroundTasks):
    """Fallback endpoint for when the AI is assigned to go first (Plays as Red)."""
    if not AI_AVAILABLE or game_id not in active_games:
        return {"status": "ignored"}

    game = active_games[game_id]
    if game.current_turn.name == ai_color and not game.check_game_over()[1]:
        background_tasks.add_task(trigger_ai_delayed, game_id)

    return {"status": "ok"}


@app.post("/api/rematch/{game_id}")
def request_rematch(game_id: str, player: str, ai: Optional[bool] = False):
    if game_id not in active_games:
        raise HTTPException(status_code=404, detail='Game not found')

    if game_id not in rematch_votes:
        rematch_votes[game_id] = set()
    rematch_votes[game_id].add(player)

    # If playing against the AI, the AI instantly agrees to rematches
    if ai:
        rematch_votes[game_id].add("AI")

    if len(rematch_votes[game_id]) == 2:
        active_games[game_id] = CascadeBoard()
        rematch_votes[game_id].clear()

    return {"message": "Rematch recorded"}


@app.post("/api/leave/{game_id}")
def leave_game(game_id: str, player: str, ai: Optional[bool] = False):
    if game_id not in player_abandoned:
        player_abandoned[game_id] = set()
    player_abandoned[game_id].add(player)

    if len(player_abandoned[game_id]) == 2 or ai:
        delete_game_data(game_id)
    return {"message": "Left"}


@app.post("/api/resign/{game_id}")
def resign_game(game_id: str, player: str):
    if game_id in active_games:
        active_games[game_id].resigned_by = Player.RED if player == "RED" else Player.BLUE
    return {"message": "Resigned"}


@app.post("/api/draw/{game_id}")
def offer_draw(game_id: str, player: str):
    if game_id not in active_games:
        raise HTTPException(status_code=404, detail='Game not found')

    game = active_games[game_id]
    current_time = time.time()

    if game_id in draw_offers:
        offer = draw_offers[game_id]
        if offer["player"] != player and (current_time - offer["time"] <= 15.0):
            game.agreed_draw = True
            del draw_offers[game_id]
            return {"message": "Draw accepted"}

    draw_offers[game_id] = {"player": player, "time": current_time}
    return {"message": "Draw offered"}