"""Rotas principais do módulo de clustering (/clustering, /teoria, /teoria/<algo>)."""

from __future__ import annotations

from flask import Blueprint, abort, render_template

from core.models import ALGORITHMS

main_bp = Blueprint(
    "clustering",
    __name__,
    static_folder="../static",
    static_url_path="/clustering-static",
)


@main_bp.route("/clustering")
def index():
    """Página inicial e metodologia da análise de clustering."""
    return render_template("clustering/index.html", active_page="clustering_index")


@main_bp.route("/teoria")
def teoria_index():
    """Índice comparativo de teoria dos 5 algoritmos de clustering."""
    return render_template(
        "teoria/index.html",
        algorithms=ALGORITHMS,
        active_page="clustering_teoria",
    )


@main_bp.route("/teoria/<algo>")
def teoria(algo: str):
    """Página teórica de cada algoritmo (kmeans, hierarchical, dbscan, gmm, spectral)."""
    if algo not in ALGORITHMS:
        abort(404)
    return render_template(
        f"teoria/{algo}.html",
        algo=algo,
        algo_name=ALGORITHMS[algo],
        active_page="clustering_teoria",
    )
