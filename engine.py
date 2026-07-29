# python -m uvicorn server:app --reload
# python3 -m uvicorn server:app --reload
# uvicorn server:app --host 0.0.0.0 --port 8000

from enum import Enum
from typing import Dict, Tuple, List, Optional

ADJ_DIRECTIONS = [(-1,0),(1,0),(0,-1),(0,1)]

# helper to add coordinates element-wise
def add_coords(c1: Tuple[int, int], c2: Tuple[int, int]) -> Tuple[int, int]:
    return c1[0] + c2[0], c1[1] + c2[1]
# helper to determine if a coordinate is out of bounds
def out_of_bounds(c: Tuple[int, int]) -> bool:
    return not (0 <= c[0] < 8 and 0 <= c[1] < 8)

class Player(Enum):
    RED = "RED"
    BLUE = "BLUE"


class ActionType(Enum):
    PLACE = "PLACE"
    MOVE = "MOVE"
    EAT = "EAT"
    CASCADE = "CASCADE"


class Stack:
    def __init__(self, color: Player, height: int):
        self.color = color
        self.height = height

    def to_dict(self):
        """Serializes the stack for the web UI."""
        return {"color": self.color.value, "height": self.height}


def generate_notation(action_type: ActionType, start: Tuple[int, int], target: Optional[Tuple[int, int]],
                       direction: Optional[Tuple[int, int]]) -> str:
    action_char = action_type.value[0].upper()
    y, z = start
    if action_type == ActionType.PLACE:
        return f"{action_char}{y}{z}"

    if direction:
        dr, dc = direction
    elif target:
        dr = target[0] - y
        dc = target[1] - z
    else:
        return f"{action_char}{y}{z}"

    dir_char = ''
    if dr < 0:
        dir_char = 'u'
    elif dr > 0:
        dir_char = 'd'
    elif dc < 0:
        dir_char = 'l'
    elif dc > 0:
        dir_char = 'r'

    return f"{action_char}{y}{z}{dir_char}"


class CascadeBoard:
    def __init__(self):
        # Maps (row, col) tuples to Stack objects
        self.grid: Dict[Tuple[int, int], Stack] = {}
        self.current_turn = Player.RED
        self.placement_turns_taken = 0
        self.play_phase_turns = 0
        self.is_placement_phase = True
        self.state_history: Dict[Tuple[str, frozenset], int] = {}
        self.move_history: List[str] = []
        self.state_snapshots: List[Dict] = [self.get_ui_state()]
        self.resigned_by: Optional[Player] = None
        self.agreed_draw: bool = False

    def get_ui_state(self) -> Dict:
        """Returns a JSON-serializable dictionary of the board for FastAPI."""
        return {
            f"{r},{c}": stack.to_dict()
            for (r, c), stack in self.grid.items()
        }

    def attempt_action(self, action_type: ActionType, start: Tuple[int, int], target: Tuple[int, int] = None,
                       direction: Tuple[int, int] = None) -> bool:
        """
        The main router for all moves.
        Returns True if the action was legal and executed, False otherwise.
        """
        success = False
        if self.is_placement_phase:
            if action_type != ActionType.PLACE:
                return False
            else:
                success = self._execute_place(start)

        # Play Phase Logic
        if action_type == ActionType.MOVE:
            success = self._execute_move(start, target)
        elif action_type == ActionType.EAT:
            success = self._execute_eat(start, target)
        elif action_type == ActionType.CASCADE:
            success = self._execute_cascade(start, direction)

        if success:
            self.move_history.append(generate_notation(action_type, start, target, direction))
            self.state_snapshots.append(self.get_ui_state())
            return success
        else:
            return False

    def _execute_place(self, coord: Tuple[int, int]) -> bool:
        """Handles the initial 8 placements of height 3."""
        # adjacency occupation logic
        if coord in self.grid:
            return False
        for step in ADJ_DIRECTIONS:
            adj_coord = add_coords(coord, step)
            if adj_coord in self.grid and self.grid[adj_coord].color != self.current_turn:
                return False

        self.grid[coord] = Stack(self.current_turn, 3)
        self.placement_turns_taken += 1

        if self.placement_turns_taken >= 8:
            self.is_placement_phase = False

        self._toggle_turn()
        return True

    def _execute_move(self, start: Tuple[int, int], target: Tuple[int, int]) -> bool:
        """Handles relocating to an empty cell or merging with a friendly stack."""
        if start not in self.grid or self.grid[start].color != self.current_turn:
            return False
        # Distance check (must be adjacent)
        if abs(start[0] - target[0]) + abs(start[1] - target[1]) != 1:
            return False

        moving_stack = self.grid[start]
        if target not in self.grid:
            # Relocate
            self.grid[target] = moving_stack
            del self.grid[start]
        elif self.grid[target].color == self.current_turn:
            # Merge
            self.grid[target].height += moving_stack.height
            del self.grid[start]
        else:
            return False  # Cannot MOVE onto an enemy, must EAT

        self._toggle_turn()
        return True

    def _execute_eat(self, start: Tuple[int, int], target: Tuple[int, int]) -> bool:
        """Handles capturing an adjacent enemy stack."""
        if start not in self.grid or target not in self.grid:
            return False

        attacker = self.grid[start]
        defender = self.grid[target]
        if attacker.color != self.current_turn or defender.color == self.current_turn:
            return False
        if attacker.height < defender.height:
            return False  # Attacker must be >= height

        # Execute capture
        self.grid[target] = attacker
        del self.grid[start]

        self._toggle_turn()
        return True

    def _execute_cascade(self, start: Tuple[int, int], direction: Tuple[int, int]) -> bool:
        """
        Handles the cascading and pushing mechanics.
        direction is a tuple like (-1, 0) for UP.
        """
        if start not in self.grid or self.grid[start].color != self.current_turn:
            return False
        stack = self.grid[start]
        # only allow height >= 2 to cascade
        if stack.height < 2:
            return False
        # do not allow cascade off edge of board
        if out_of_bounds(add_coords(start, direction)):
            print(add_coords(start, direction))
            return False

        # Execute cascade
        del self.grid[start]
        cascade_length = stack.height
        empty_spaces = 0
        pushed = []
        destination = add_coords(start, direction)
        # first scan for pushed stacks
        while empty_spaces < cascade_length and not out_of_bounds(destination):
            if destination not in self.grid:
                empty_spaces += 1
            else:
                pushed.append(self.grid[destination])
            destination = add_coords(destination, direction)
        # put cascaded tokens down
        destination = add_coords(start, direction)
        while cascade_length > 0 and not out_of_bounds(destination):
            self.grid[destination] = Stack(self.current_turn, 1)
            cascade_length -= 1
            destination = add_coords(destination, direction)
        # put pushed stacks back
        while pushed and not out_of_bounds(destination):
            self.grid[destination] = pushed.pop(0)
            destination = add_coords(destination, direction)

        self._toggle_turn()
        return True

    def check_game_over(self) -> tuple[Player, str] | tuple[None, str] | tuple[None, None]:
        """
        Returns 'RED', 'BLUE' or None along with the method of game end or None if game is ongoing.
        Checks conditions strictly in order of precedence.
        """
        # 0. draw vote / resign
        if self.resigned_by:
            winner = Player.BLUE if self.resigned_by == Player.RED else Player.RED
            return winner, "resignation"
        if self.agreed_draw:
            return None, "draw vote"

        if self.is_placement_phase:
            return None, None
        red_tokens = sum(s.height for s in self.grid.values() if s.color == Player.RED)
        blue_tokens = sum(s.height for s in self.grid.values() if s.color == Player.BLUE)

        # 1. Elimination
        if red_tokens == 0:
            return Player.BLUE, "elimination"
        if blue_tokens == 0:
            return Player.RED, "elimination"

        # 2. Threefold Repetition
        board_snapshot = frozenset(
            (r, c, stack.color.value, stack.height)
            for (r, c), stack in self.grid.items()
        )
        current_state = (self.current_turn.value, board_snapshot)
        if self.state_history.get(current_state, 0) >= 3:
            return None, "three-fold repetition"

        # 3. Stalemate
        if not self._has_legal_moves():
            return None, "stalemate"

        # 4. Turn Limit (300 play-phase turns)
        if self.play_phase_turns >= 300:
            if red_tokens > blue_tokens:
                return Player.RED, "300 turn-limit"
            elif blue_tokens > red_tokens:
                return Player.BLUE, "300 turn-limit"
            else:
                return None, "300 turn-limit"

        return None, None

    def _has_legal_moves(self) -> bool:
        """
        Fast stalemate check. A player only stalemates if all their stacks are
        height 1, and every adjacent space is blocked by an enemy of height >= 2.
        """
        friendly_coords = [
            coord for coord, stack in self.grid.items()
            if stack.color == self.current_turn
        ]

        for coord in friendly_coords:
            if self.grid[coord].height >= 2:
                return True

        for coord in friendly_coords:
            for direction in ADJ_DIRECTIONS:
                adj_coord = add_coords(coord, direction)
                if out_of_bounds(adj_coord):
                    continue
                if adj_coord not in self.grid:
                    return True
                adj_stack = self.grid[adj_coord]
                if adj_stack.color == self.current_turn:
                    return True
                if adj_stack.height == 1:
                    return True
        return False

    def _toggle_turn(self):
        self.current_turn = Player.BLUE if self.current_turn == Player.RED else Player.RED
        if not self.is_placement_phase:
            self.play_phase_turns += 1

            board_snapshot = frozenset(
                (r, c, stack.color.value, stack.height)
                for (r, c), stack in self.grid.items()
            )
            state_key = (self.current_turn.value, board_snapshot)
            self.state_history[state_key] = self.state_history.get(state_key, 0) + 1