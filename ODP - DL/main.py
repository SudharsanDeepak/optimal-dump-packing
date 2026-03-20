"""
main.py — Entry point for the Smart Dump Monitoring & Optimal Dump Packing system.

Loads config.yaml, wires all components, starts truck controller threads,
and launches the Flask dashboard.
"""

import logging
import os
import random
import threading
import time

import numpy as np
import yaml
from PIL import Image

from odp.data.dataset_generator import _generate_empty_texture

from odp.grid.gps_mapper import GPSGridMapper
from odp.grid.state_manager import GridStateManager
from odp.planning.dump_sequencer import DumpSequencer
from odp.planning.connectivity_checker import ConnectivityChecker
from odp.planning.path_planner import PathPlanner
from odp.metrics.tracker import MetricsTracker
from odp.fleet.fleet_manager import FleetManager
from odp.fleet.truck_controller import TruckController
from odp.inference.engine import InferenceEngine
from odp.dashboard.app import create_app
from odp.models import FillStrategy, ModelNotFoundError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.pt")


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _generate_cell_images(cells: list, images_dir: str = "images") -> None:
    """Pre-generate a synthetic JPEG for every grid cell using the same empty texture
    as the training data, so the inference engine correctly classifies them as EMPTY."""
    os.makedirs(images_dir, exist_ok=True)
    rng = random.Random(42)
    for cell in cells:
        path = os.path.join(images_dir, f"cell_{cell[0]}_{cell[1]}.jpg")
        if not os.path.isfile(path):
            arr = _generate_empty_texture((224, 224), rng)
            Image.fromarray(arr, "RGB").save(path, "JPEG")
    logger.info("Cell images ready in %s/ (%d cells)", images_dir, len(cells))


def main() -> None:
    cfg = load_config()

    confidence_threshold: float = cfg.get("confidence_threshold", 0.80)
    safe_distance: int = cfg.get("safe_distance", 2)
    cell_size_m: float = cfg.get("cell_size_m", 5.0)
    fill_strategy_str: str = cfg.get("fill_strategy", "LEFT_TO_RIGHT")
    dashboard_refresh_interval: int = cfg.get("dashboard_refresh_interval", 1)
    num_trucks: int = cfg.get("num_trucks", 2)

    fill_strategy = FillStrategy[fill_strategy_str]

    # Example polygon — replace with real GPS coordinates for your site
    polygon = cfg.get("polygon", [
        (51.5000, -0.1000),
        (51.5010, -0.1000),
        (51.5010, -0.0980),
        (51.5000, -0.0980),
    ])

    # --- Build grid ---
    mapper = GPSGridMapper(polygon=polygon, cell_size_m=cell_size_m)
    grid = mapper.build_grid()
    logger.info("Grid built: %d rows x %d cols, %d cells", grid.rows, grid.cols, len(grid.cells))

    # --- State manager ---
    all_cells = [cell for row in grid.cells for cell in row]
    state_manager = GridStateManager(cells=all_cells)

    # --- Pre-generate cell images for simulation ---
    _generate_cell_images(all_cells)

    # --- Planning components ---
    sequencer = DumpSequencer(grid=grid, strategy=fill_strategy)
    checker = ConnectivityChecker()
    planner = PathPlanner()

    # --- Metrics ---
    metrics = MetricsTracker()
    metrics.set_total_cells(len(all_cells))

    # --- Fleet manager ---
    fleet_manager = FleetManager(
        grid=grid,
        state_manager=state_manager,
        sequencer=sequencer,
        checker=checker,
        planner=planner,
        metrics=metrics,
        safe_distance=safe_distance,
    )

    # --- Inference engine ---
    try:
        inference_engine = InferenceEngine(
            model_path=CHECKPOINT_PATH,
            confidence_threshold=confidence_threshold,
        )
    except ModelNotFoundError:
        logger.warning(
            "Checkpoint not found at %s. Truck controllers will not run inference. "
            "Train a model first with: python -m odp.training.trainer",
            CHECKPOINT_PATH,
        )
        inference_engine = None

    # --- Truck controller threads ---
    # Trucks spawn dynamically: initial stagger + re-entry after reload
    truck_threads: list[threading.Thread] = []
    if inference_engine is not None:
        step_delay: float     = cfg.get("step_delay", 0.08)
        dump_duration: float  = cfg.get("dump_duration", 1.2)
        exit_duration: float  = cfg.get("exit_duration", 0.6)
        reload_min: float     = cfg.get("reload_min", 3.0)
        reload_max: float     = cfg.get("reload_max", 8.0)
        spawn_interval: float = cfg.get("spawn_interval", 2.0)
        max_fleet_size: int   = cfg.get("max_fleet_size", 8)

        def spawn_truck(truck_id: str, initial_delay: float) -> None:
            time.sleep(initial_delay)
            controller = TruckController(
                truck_id=truck_id,
                fleet_manager=fleet_manager,
                inference_engine=inference_engine,
                gps_mapper=mapper,
                step_delay=step_delay,
                dump_duration=dump_duration,
                exit_duration=exit_duration,
                reload_min=reload_min,
                reload_max=reload_max,
            )
            controller.run()

        for i in range(max_fleet_size):
            truck_id = f"truck_{i:02d}"
            # Stagger spawns so they don't all arrive at once
            delay = i * spawn_interval + random.uniform(0, spawn_interval * 0.5)
            t = threading.Thread(
                target=spawn_truck,
                args=(truck_id, delay),
                name=truck_id,
                daemon=True,
            )
            truck_threads.append(t)
            t.start()
            logger.info("Scheduled %s (arrives in %.1fs)", truck_id, delay)
    else:
        logger.warning("Skipping truck controller threads — no inference engine available.")

    # --- Dashboard ---
    app = create_app(
        state_manager=state_manager,
        metrics_tracker=metrics,
        fleet_manager=fleet_manager,
        refresh_interval=dashboard_refresh_interval,
        grid=grid,
    )

    logger.info("Starting dashboard on http://0.0.0.0:5000")
    # Run Flask in the main thread (blocking)
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
