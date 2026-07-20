import uuid
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict
from engine import CascadeBoard, ActionType, Player
import time

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

active_games: Dict[str, CascadeBoard] = {}
player_activity: Dict[str, Dict[str, float]] = {}
rematch_votes: Dict[str, set] = {}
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

@app.get("/")
def serve_index():
    """Serves the main HTML file when visiting the base URL."""
    return FileResponse("index.html")

@app.post("/api/create")
def create_game():
    """Generates a new game room and returns the join codes."""
    game_id = str(uuid.uuid4())[:6].upper()  # Creates a short, 6-character code
    active_games[game_id] = CascadeBoard()

    return {
        "game_id": game_id,
        "red_link": f"/?game={game_id}&player=RED",
        "blue_link": f"/?game={game_id}&player=BLUE"
    }


@app.get("/api/state/{game_id}")
def get_state(game_id: str, player: Optional[str] = None):
    if game_id not in active_games:
        raise HTTPException(status_code=404, detail="Game not found")

    current_time = time.time()
    if player in ["RED", "BLUE"]:
        if game_id not in player_activity:
            player_activity[game_id] = {}
        player_activity[game_id][player] = current_time

    game = active_games[game_id]

    # 1. Determine Opponent Status
    opp_color = "BLUE" if player == "RED" else "RED"
    abandoned = player_abandoned.get(game_id, set())
    last_seen = player_activity.get(game_id, {}).get(opp_color, 0.0)

    if opp_color in abandoned or (last_seen > 0 and current_time - last_seen > 4.0):
        opponent_status = "LEFT"
    elif last_seen == 0.0:
        opponent_status = "WAITING"
    else:
        opponent_status = "PRESENT"

    # 2. Check Rematch Votes
    votes = rematch_votes.get(game_id, set())
    voted_rematch = player in votes

    response_data = {
        "turn": game.current_turn.value,
        "phase": "PLACEMENT" if game.is_placement_phase else "PLAY",
        "board": game.get_ui_state(),
        "history": game.move_history,
        "opponent_status": opponent_status,
        "voted_rematch": voted_rematch
    }

    # Only send end-game data if they haven't voted for a rematch yet
    winner, end_method = game.check_game_over()
    if end_method and not voted_rematch:
        response_data["game_result"] = winner.value if winner else None
        response_data["end_method"] = end_method

    return response_data

@app.post("/api/rematch/{game_id}")
def request_rematch(game_id: str, player: str):
    if game_id not in active_games:
        raise HTTPException(status_code=404)

    if game_id not in rematch_votes:
        rematch_votes[game_id] = set()

    rematch_votes[game_id].add(player)

    # If both players voted, wipe the board and reset the votes!
    if len(rematch_votes[game_id]) == 2:
        active_games[game_id] = CascadeBoard()
        rematch_votes[game_id].clear()

    return {"message": "Rematch recorded"}

@app.post("/api/leave/{game_id}")
def leave_game(game_id: str, player: str):
    if game_id not in player_abandoned:
        player_abandoned[game_id] = set()
    player_abandoned[game_id].add(player)
    return {"message": "Left"}


@app.post("/api/action")
def take_action(req: MoveRequest):
    if req.game_id not in active_games:
        raise HTTPException(status_code=404, detail="Game not found")
    game = active_games[req.game_id]

    if req.player_color != game.current_turn.name:
        raise HTTPException(status_code=403, detail="Not your turn!")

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

    return {"message": "Action successful"}


@app.post("/api/reset/{game_id}")
def reset_game(game_id: str):
    """Resets only the specific game room requested."""
    if game_id in active_games:
        active_games[game_id] = CascadeBoard()
        return {"message": "Game reset successful"}
    raise HTTPException(status_code=404, detail="Game not found")