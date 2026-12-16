"""
Inicialização da aplicação web Flask — Análise Estatística e Clustering NBA (Boston Celtics & New Orleans Pelicans).
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, render_template
from jinja2 import ChoiceLoader, FileSystemLoader

from app.data_loader import PROCESSED_PATH, STUDY_VARIABLES, TEAMS, build_clean_dataframe


def create_app() -> Flask:
    """Application Factory do sistema Flask."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "ufape-lab-cd-celtics-pelicans-2026"

    root_templates = Path(__file__).resolve().parent.parent / "templates"
    app.jinja_loader = ChoiceLoader(
        [app.jinja_loader, FileSystemLoader(str(root_templates))]
    )

    if not PROCESSED_PATH.exists():
        build_clean_dataframe(save=True)

    from app.routes import main_bp, parte1_bp, parte2_bp, parte3_bp, parte4_bp
    from routes.analysis import analysis_bp
    from routes.main import main_bp as clustering_bp
    from routes.main import teoria as clustering_teoria
    from routes.main import teoria_index as clustering_teoria_index
    from routes.fs_main import fs_main_bp
    from routes.fs_analysis import fs_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(parte1_bp)
    app.register_blueprint(parte2_bp)
    app.register_blueprint(parte3_bp)
    app.register_blueprint(parte4_bp)
    app.register_blueprint(clustering_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(fs_main_bp)
    app.register_blueprint(fs_bp)

    app.add_url_rule(
        "/teoria", endpoint="main.teoria_index", view_func=clustering_teoria_index
    )
    app.add_url_rule(
        "/teoria/<algo>", endpoint="main.teoria", view_func=clustering_teoria
    )

    @app.errorhandler(404)
    def handle_404(_error):
        return (
            render_template(
                "erro.html",
                status_code=404,
                message="A página solicitada não foi encontrada.",
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_500(_error):
        return (
            render_template(
                "erro.html",
                status_code=500,
                message="Ocorreu um erro interno ao processar a solicitação.",
            ),
            500,
        )

    @app.context_processor
    def inject_globals():
        return {
            "STUDY_VARIABLES": STUDY_VARIABLES,
            "TEAMS": TEAMS,
        }

    @app.template_filter("num2")
    def format_num2(value):
        try:
            return f"{float(value):.2f}".replace(".", ",")
        except (ValueError, TypeError):
            return str(value)

    @app.template_filter("num4")
    def format_num4(value):
        try:
            return f"{float(value):.4f}".replace(".", ",")
        except (ValueError, TypeError):
            return str(value)

    return app
