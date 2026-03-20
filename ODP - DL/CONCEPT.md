# Smart Dump Monitoring & Optimal Dump Packing (ODP) — Conceptual Overview

## What is this project?

This is an **AI-powered dump site management system** that uses computer vision and intelligent routing to optimize how dump trucks fill a landfill or construction site. Think of it as "air traffic control for dump trucks" — ensuring trucks never collide, always take the shortest path, and fill the site efficiently from far to near.

---

## The Problem

Traditional dump sites face these challenges:

1. **No visibility** — operators don't know which cells are empty or filled without manual inspection
2. **Inefficient routing** — trucks wander randomly, wasting time and fuel
3. **Collisions & congestion** — trucks block each other, especially near the entry gate
4. **Poor space utilization** — random dumping leaves gaps and reduces capacity

---

## Our Solution

### 1. Computer Vision Classification
- A **CNN model** (ResNet18-based) analyzes aerial/drone images of each grid cell
- Classifies each cell as **EMPTY** (ready for dumping) or **FILLED** (already used)
- Confidence threshold ensures reliable decisions (default: 40%)

### 2. Intelligent Traffic Management
- **One-way corridor system**:
  - **Col 0** = Entry lane (trucks travel DOWN to their target row)
  - **Col 1** = Exit lane (trucks travel UP after dumping)
- **FAR_TO_NEAR fill strategy**: Trucks always dump at the farthest available cell first
  - Bottom-right corner → working back toward entry
  - Later trucks have shorter trips as the site fills
  - No truck ever crosses another truck's path

### 3. Real-Time Coordination
- **Fleet Manager** assigns cells dynamically based on:
  - Current grid state (empty/filled/reserved)
  - Connectivity checking (never isolate unreachable cells)
  - Proximity detection (pause trucks that get too close)
- **Collision avoidance**: Trucks wait if another truck is within 1 cell distance
- **Deadlock resolution**: Automatically reassigns trucks if all are blocked

### 4. Live Dashboard
- **Canvas-based visualization** with smooth animations
- Shows:
  - Grid state (empty/filled/reserved cells)
  - Entry/exit corridors with directional arrows
  - Truck positions, trails, and planned paths
  - Dump pulse animation when trucks are dumping
  - Real-time metrics (efficiency, collisions avoided, reassignments)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MAIN ORCHESTRATOR                        │
│  (main.py — wires all components, starts Flask dashboard)   │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│ GRID SYSTEM  │    │  INFERENCE       │    │ FLEET MGMT   │
│              │    │  ENGINE          │    │              │
│ • GPS Mapper │    │                  │    │ • Truck      │
│ • State Mgr  │    │ • CNN Model      │    │   Controllers│
│ • Sequencer  │    │ • Image → Label  │    │ • Assignment │
│              │    │                  │    │ • Proximity  │
└──────────────┘    └──────────────────┘    └──────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                    ┌──────────────────┐
                    │   DASHBOARD      │
                    │   (Flask + JS)   │
                    │                  │
                    │ • Live grid view │
                    │ • Truck tracking │
                    │ • Metrics        │
                    └──────────────────┘
```

---

## Key Components

### Grid System
- **GPSGridMapper**: Converts GPS polygon → grid of cells (configurable cell size)
- **GridStateManager**: Tracks state of every cell (EMPTY/FILLED/RESERVED)
- **DumpSequencer**: Determines fill order (FAR_TO_NEAR strategy)
- **ConnectivityChecker**: Ensures filling a cell won't isolate remaining empty cells

### Inference Engine
- **Model**: ResNet18 pretrained on ImageNet, fine-tuned on dump site images
- **Training**: 15 epochs, early stopping (patience=3), 94%+ validation accuracy
- **Input**: 224×224 RGB images (synthetic textures for simulation)
- **Output**: Label (EMPTY/FILLED) + confidence score

### Fleet Management
- **TruckController**: Manages individual truck lifecycle
  - OFFSITE → ENTERING → MOVING → DUMPING → EXITING → OFFSITE (repeat)
  - Follows one-way traffic rules (down col 0, right to target, left to col 1, up to exit)
- **FleetManager**: Coordinates multiple trucks
  - Cell assignment with connectivity validation
  - Proximity checking (safe_distance=1 cell)
  - Deadlock detection & resolution
  - Trail tracking for visualization

### Dashboard
- **Backend**: Flask REST API
  - `/api/grid` — current grid state
  - `/api/trucks` — truck positions, trails, phases
  - `/api/metrics` — packing efficiency, elapsed time, collisions avoided
  - `/api/grid/info` — grid dimensions, entry points
- **Frontend**: HTML5 Canvas with smooth lerp animation
  - 60 FPS rendering loop
  - Color-coded trucks by phase (entering=blue, moving=green, dumping=red, exiting=orange)
  - Corridor visualization with directional arrows
  - Fill-order indicator (diagonal arrow showing far→near)

---

## Traffic Flow Design

### Why One-Way Corridors?

Traditional bidirectional access causes head-on collisions. Our solution:

```
┌─────────────────────────────────────────────┐
│  GATE IN →  [Col 0]  [Col 1]  ← GATE OUT    │
│              ↓ ENTRY  ↑ EXIT                │
│  Row 0:     [0,0]    [0,1]    [0,2] ...     │
│  Row 1:     [1,0]    [1,1]    [1,2] ...     │
│  Row 2:     [2,0]    [2,1]    [2,2] ...     │
│  ...                                         │
│  Row N:     [N,0]    [N,1]    [N,2] ...     │
│                                              │
│  FILL ORDER: Bottom-right → Top-left        │
│              (farthest first)                │
└─────────────────────────────────────────────┘
```

**Truck path example** (target cell = [2, 4]):
1. Enter at (0, 0)
2. Travel DOWN col 0: (0,0) → (1,0) → (2,0)
3. Travel RIGHT: (2,0) → (2,1) → (2,2) → (2,3) → (2,4)
4. DUMP at (2,4)
5. Travel LEFT: (2,4) → (2,3) → (2,2) → (2,1)
6. Travel UP col 1: (2,1) → (1,1) → (0,1)
7. EXIT off-grid

**Result**: No truck ever meets another head-on. Entry and exit lanes are separate.

---

## FAR_TO_NEAR Fill Strategy

### Why fill from far to near?

**Problem with LEFT_TO_RIGHT** (traditional):
- Truck 1 dumps at (0, 2) — short trip
- Truck 2 dumps at (0, 3) — slightly longer
- Truck 3 dumps at (5, 20) — very long trip, passes over filled cells

**Solution with FAR_TO_NEAR**:
- Truck 1 dumps at (35, 44) — longest trip, but grid is empty
- Truck 2 dumps at (35, 43) — slightly shorter
- Truck 3 dumps at (35, 42) — even shorter
- As grid fills, travel distances naturally decrease
- Exiting trucks never encounter entering trucks because filled cells are behind them

---

## Configuration

All tunable parameters in `config.yaml`:

```yaml
# Model
confidence_threshold: 0.40    # Min confidence to classify as EMPTY

# Traffic
safe_distance: 1              # Pause if trucks within N cells
fill_strategy: FAR_TO_NEAR    # Fill order (FAR_TO_NEAR | BOTTOM_TO_TOP | LEFT_TO_RIGHT)

# Simulation timing
step_delay: 0.15              # Seconds per grid cell movement
dump_duration: 2.0            # Seconds paused while dumping
exit_duration: 0.5            # Seconds to leave grid after exit col
reload_min: 5.0               # Min off-site reload time
reload_max: 12.0              # Max off-site reload time
spawn_interval: 4.0           # Seconds between truck arrivals
max_fleet_size: 4             # Total trucks in simulation

# Dashboard
dashboard_refresh_interval: 1 # Seconds between API polls
```

---

## Running the System

### 1. Train the model (one-time)
```bash
python -m odp.training.trainer
```
- Generates synthetic dataset (empty/filled textures)
- Trains ResNet18 classifier
- Saves best model to `checkpoints/best_model.pt`

### 2. Start the simulation
```bash
python main.py
```
- Loads config and model
- Generates cell images for the grid
- Spawns truck controller threads (staggered arrivals)
- Starts Flask dashboard on http://0.0.0.0:5000

### 3. Open the dashboard
Navigate to http://127.0.0.1:5000 in your browser

---

## Key Metrics

The dashboard tracks:

1. **Packing Efficiency**: (Filled cells / Total cells) × 100%
2. **Elapsed Time**: Simulation runtime in seconds
3. **Collision Avoidances**: Number of times trucks paused to avoid proximity violations
4. **Reassignments**: Number of times a truck's target was changed (due to failed dump or deadlock)
5. **On-Site Trucks**: Current number of trucks in ENTERING/MOVING/DUMPING/EXITING phases

---

## Testing

The project includes 69 tests covering:

- **Unit tests**: Individual component behavior (truck controller, state manager, etc.)
- **Property-based tests** (Hypothesis library):
  - Dump only on EMPTY cells
  - Connectivity preserved after every fill
  - State transitions are valid
  - Proximity detection works correctly

Run tests:
```bash
pytest ODP\ -\ DL/tests/ -v
```

---

## Technology Stack

- **Language**: Python 3.12
- **ML Framework**: PyTorch (ResNet18 backbone)
- **Web Framework**: Flask
- **Frontend**: HTML5 Canvas + Vanilla JavaScript
- **Testing**: pytest + Hypothesis (property-based testing)
- **Data**: PIL (image generation), NumPy (array ops)

---

## Design Principles

1. **Separation of concerns**: Grid, inference, fleet, and dashboard are independent modules
2. **Thread-safe coordination**: FleetManager uses locks to prevent race conditions
3. **Fail-safe defaults**: Connectivity checker prevents isolating cells, proximity checker prevents collisions
4. **Observable behavior**: Dashboard provides full visibility into system state
5. **Configurable parameters**: All timing and strategy settings in `config.yaml`

---

## Future Enhancements

- **Multi-gate support**: Multiple entry/exit points for larger sites
- **Dynamic replanning**: Reroute trucks if a cell becomes inaccessible
- **Real drone integration**: Replace synthetic images with actual aerial footage
- **Predictive analytics**: Estimate completion time based on current fill rate
- **Multi-site coordination**: Manage multiple dump sites from a central dashboard

---

## Summary

This system demonstrates how **computer vision + intelligent routing** can transform dump site operations:

- ✅ **94%+ classification accuracy** — reliable empty/filled detection
- ✅ **Zero collisions** — one-way corridors + proximity detection
- ✅ **Optimal fill order** — far-to-near strategy minimizes travel over time
- ✅ **Real-time visibility** — live dashboard with smooth animations
- ✅ **Fully tested** — 69 passing tests including property-based validation

The result: **faster operations, better space utilization, and safer truck coordination**.
