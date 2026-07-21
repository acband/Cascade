import uuid
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict
from engine import CascadeBoard, ActionType, Player
import time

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

def delete_game_data(game_id: str):
    """Securely wipes all traces of a game from server memory."""
    active_games.pop(game_id, None)
    player_activity.pop(game_id, None)
    rematch_votes.pop(game_id, None)
    player_abandoned.pop(game_id, None)
    if 'draw_offers' in globals():
        draw_offers.pop(game_id, None)

@app.get("/")
def serve_index():
    """Serves the main HTML file when visiting the base URL."""
    return FileResponse("index.html")

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)

@app.post("/api/create")
def create_game():
    """Generates a new game room and returns the join codes."""
    game_id = str(uuid.uuid4())[:6].upper()  # Creates a short, 6-character code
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

    # lazy initialisation
    if active_games[game_id] is None:
        active_games[game_id] = CascadeBoard()

    current_time = time.time()
    if player in ["RED", "BLUE"]:
        if game_id not in player_activity:
            player_activity[game_id] = {}
        player_activity[game_id][player] = current_time

    game = active_games[game_id]

    # Determine Opponent Status
    opp_color = "BLUE" if player == "RED" else "RED"
    abandoned = player_abandoned.get(game_id, set())
    last_seen = player_activity.get(game_id, {}).get(opp_color, 0.0)

    # render opponent dc'd after 10 seconds of no server pinging
    if opp_color in abandoned or (last_seen > 0 and current_time - last_seen > 10.0):
        opponent_status = "LEFT"
    elif last_seen == 0.0:
        opponent_status = "WAITING"
    else:
        opponent_status = "PRESENT"

    # Check Rematch Votes
    votes = rematch_votes.get(game_id, set())
    voted_rematch = player in votes

    # Default to the current board
    target_board = game.get_ui_state()

    # Time Travel Override
    if move is not None:
        move_idx = int(move)
        # Ensure the requested move actually exists in our snapshots
        if 0 <= move_idx < len(game.state_snapshots):
            target_board = game.state_snapshots[move_idx]

    draw_info = draw_offers.get(game_id)
    if draw_info and current_time - draw_info["time"] <= 15.0:
        draw_offered_by = draw_info["player"]
        draw_time_remaining = 15.0 - (current_time - draw_info["time"])
    else:
        draw_offered_by = None
        draw_time_remaining = 0

    # Send the target variables instead of the live game variables
    response_data = {
        "turn": game.current_turn.value,
        "phase": "PLACEMENT" if game.is_placement_phase else "PLAY",
        "board": target_board,
        "history": game.move_history,
        "opponent_status": opponent_status,
        "voted_rematch": voted_rematch,
        "draw_offered_by": draw_offered_by,
        "draw_time_remaining": draw_time_remaining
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
        raise HTTPException(status_code=404, detail='Game not found')

    if game_id not in rematch_votes:
        rematch_votes[game_id] = set()

    rematch_votes[game_id].add(player)

    # If both players voted, wipe the board and reset the votes!
    if len(rematch_votes[game_id]) == 2:
        active_games[game_id] = CascadeBoard()
        rematch_votes[game_id].clear()

    return {"message": "Rematch recorded"}


@app.post("/api/leave/{game_id}")
def leave_game(game_id: str, player: str, ai: Optional[bool] = False):
    if game_id not in player_abandoned:
        player_abandoned[game_id] = set()
    player_abandoned[game_id].add(player)

    # GARBAGE COLLECTION: Delete if both human players left
    if len(player_abandoned[game_id]) == 2 and not ai:
        delete_game_data(game_id)

    return {"message": "Left"}


@app.post("/api/action")
def take_action(req: MoveRequest):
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

    return {"message": "Action successful"}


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

    # Check if there's an active offer from the OPPONENT
    if game_id in draw_offers:
        offer = draw_offers[game_id]
        if offer["player"] != player and (current_time - offer["time"] <= 15.0):
            # Opponent offered within the last 15s, lock in the draw!
            game.agreed_draw = True
            del draw_offers[game_id]
            return {"message": "Draw accepted"}

    # Otherwise, register THIS player's offer to start the clock
    draw_offers[game_id] = {"player": player, "time": current_time}
    return {"message": "Draw offered"}


@app.post("/api/reset/{game_id}")
def reset_game(game_id: str):
    """Resets only the specific game room requested."""
    if game_id in active_games:
        active_games[game_id] = CascadeBoard()
        return {"message": "Game reset successful"}
    raise HTTPException(status_code=404, detail="Game not found")