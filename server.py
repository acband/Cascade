from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from engine import CascadeBoard, ActionType
from fastapi.staticfiles import StaticFiles

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
game = CascadeBoard()

# --- Data Models for Incoming JSON Requests ---

class MoveRequest(BaseModel):
    action_type: str
    start_r: int
    start_c: int
    target_r: Optional[int] = None
    target_c: Optional[int] = None
    dir_r: Optional[int] = None
    dir_c: Optional[int] = None


# --- API Endpoints ---

@app.get("/")
def serve_ui():
    """Serves the visual game board to the browser."""
    # This tells FastAPI to send your HTML file when you load the page
    return FileResponse("index.html")

@app.get("/api/state")
def get_state():
    """Returns the current board layout, whose turn it is, and game-over status."""
    game_over = game.check_game_over()
    return {
        "turn": game.current_turn.value,
        "phase": "PLACEMENT" if game.is_placement_phase else "PLAY",
        "board": game.get_ui_state(),
        "game_result": game_over[0],
        "end_method": game_over[1],
        "history": game.move_history
    }


@app.post("/api/action")
def take_action(req: MoveRequest):
    """Receives clicks from the UI and attempts to apply them to the engine."""
    try:
        action = ActionType(req.action_type)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Action Type")

    start_coord = (req.start_r, req.start_c)
    target_coord = (req.target_r, req.target_c) if req.target_r is not None else None
    direction = (req.dir_r, req.dir_c) if req.dir_r is not None else None

    # Pass the parsed data to the engine
    success = game.attempt_action(action, start_coord, target_coord, direction)

    if not success:
        raise HTTPException(status_code=400, detail="Illegal move attempted.")

    return {"message": "Action successful", "new_state": get_state()}


@app.post("/api/reset")
def reset_game():
    """Resets the board for a new game."""
    global game
    game = CascadeBoard()
    return {"message": "Game reset", "new_state": get_state()}