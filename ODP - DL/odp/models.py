from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# --- Enums ---

class CellState(Enum):
    EMPTY = "EMPTY"
    FILLED = "FILLED"
    RESERVED = "RESERVED"


class FillStrategy(Enum):
    LEFT_TO_RIGHT = "LEFT_TO_RIGHT"
    BOTTOM_TO_TOP = "BOTTOM_TO_TOP"
    FAR_TO_NEAR = "FAR_TO_NEAR"   # bottom-right first, working back toward entry corridors


# --- Core types ---

CellID = tuple[int, int]   # (row, col) in the grid


@dataclass
class Grid:
    rows: int
    cols: int
    cell_size_m: float
    origin_lat: float
    origin_lon: float
    cells: list[list[CellID]] = field(default_factory=list)
    entry_points: list[CellID] = field(default_factory=list)


@dataclass
class InferenceResult:
    label: str              # "EMPTY" or "FILLED"
    confidence: float
    needs_recapture: bool


@dataclass
class TrainResult:
    best_val_accuracy: float
    train_loss_history: list[float]
    val_loss_history: list[float]
    val_accuracy_history: list[float]
    checkpoint_path: str


@dataclass
class EvalResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    report_path: str


@dataclass
class MetricsSnapshot:
    packing_efficiency: float   # FILLED / total, as percentage
    elapsed_seconds: float
    collision_avoidances: int
    reassignments: int


@dataclass
class TruckState:
    truck_id: str
    current_cell: Optional[CellID]
    assigned_cell: Optional[CellID]
    status: str   # "ENTERING" | "MOVING" | "DUMPING" | "EXITING" | "WAITING" | "IDLE" | "OFFSITE"
    trail: list[CellID] = field(default_factory=list)
    phase: str = "OFFSITE"  # "ENTERING" | "ONSITE" | "DUMPING" | "EXITING" | "OFFSITE"


# --- Custom exceptions ---

class OutOfBoundsError(Exception):
    pass


class ModelNotFoundError(Exception):
    pass


class DatasetNotFoundError(Exception):
    pass
