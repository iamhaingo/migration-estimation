"""Local displacement-estimation pipeline: retrains from git_version/data/ without Drive or Earth Engine.

Mirrors notebook.ipynb sections 1–22; each module's docstring names its sections.
Environment: pyproject.toml + uv.lock in git_version/ (`uv sync`).
"""
import warnings

import matplotlib
matplotlib.use("Agg")   # figures are written to files
import optuna

# Silence Optuna's per-trial logs and library warnings so the notebook output stays readable
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# Lets the notebook do `from idp_local import *`
from . import config, core, inputs, splits, models, attribution, figures, idu_feed, cases, nepal, peru, idu_eval, pipeline, bundle
from .config import *  # noqa: F401,F403
from .core import *  # noqa: F401,F403
from .inputs import *  # noqa: F401,F403
from .splits import *  # noqa: F401,F403
from .models import *  # noqa: F401,F403
from .attribution import *  # noqa: F401,F403
from .figures import *  # noqa: F401,F403
from .idu_feed import *  # noqa: F401,F403
from .cases import *  # noqa: F401,F403
from .nepal import *  # noqa: F401,F403
from .peru import *  # noqa: F401,F403
from .idu_eval import *  # noqa: F401,F403
from .pipeline import *  # noqa: F401,F403
from .bundle import *  # noqa: F401,F403

__all__ = [*config.__all__, *core.__all__, *inputs.__all__, *splits.__all__, *models.__all__, *attribution.__all__, *figures.__all__, *idu_feed.__all__, *cases.__all__, *nepal.__all__, *peru.__all__, *idu_eval.__all__, *pipeline.__all__, *bundle.__all__]
