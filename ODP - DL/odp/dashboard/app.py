"""Flask dashboard app for Smart Dump Monitoring.

Feature: smart-dump-monitoring
"""

from flask import Flask, jsonify, render_template, Response
from odp.grid.state_manager import GridStateManager
from odp.metrics.tracker import MetricsTracker
from odp.fleet.fleet_manager import FleetManager


def create_app(
    state_manager: GridStateManager,
    metrics_tracker: MetricsTracker,
    fleet_manager: FleetManager,
    refresh_interval: int = 1,
    grid=None,
) -> Flask:
    app = Flask(__name__, template_folder="templates")
    app.config["REFRESH_INTERVAL"] = refresh_interval

    @app.route("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.route("/")
    def index():
        return render_template("index.html", refresh_interval=refresh_interval)

    @app.route("/api/grid/info")
    def api_grid_info():
        """Return grid dimensions and entry points for visualisation."""
        info = {
            "rows": grid.rows if grid else 0,
            "cols": grid.cols if grid else 0,
            "entry_points": [list(ep) for ep in (grid.entry_points if grid else [])],
        }
        return jsonify(info)

    @app.route("/api/grid")
    def api_grid():
        snapshot = state_manager.snapshot()
        return jsonify({f"{r},{c}": s.value for (r, c), s in snapshot.items()})

    @app.route("/api/metrics")
    def api_metrics():
        snap = metrics_tracker.get_snapshot()
        return jsonify({
            "packing_efficiency": snap.packing_efficiency,
            "elapsed_seconds": snap.elapsed_seconds,
            "collision_avoidances": snap.collision_avoidances,
            "reassignments": snap.reassignments,
        })

    @app.route("/api/trucks")
    def api_trucks():
        trucks = fleet_manager.get_truck_states()
        return jsonify([
            {
                "truck_id": t.truck_id,
                "current_cell": list(t.current_cell) if t.current_cell else None,
                "assigned_cell": list(t.assigned_cell) if t.assigned_cell else None,
                "status": t.status,
                "phase": t.phase,
                "trail": [list(c) for c in t.trail],
            }
            for t in trucks
        ])

    return app
