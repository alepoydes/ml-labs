from importlib import import_module

from coursekit.common import CourseError

MODULES = {
    "neura": "neura",
    "blindjack": "blindjack",
    "line_following": "line_following_task",
    "visual_queries": "visual_queries",
    "synthetic_trading": "synthetic_trading",
}

API_VERSIONS = {
    "neura": (2,),
    "blindjack": (1, 2),
    "line_following": (1, 2),
    "visual_queries": (3,),
    "synthetic_trading": (2,),
}


def require_lab(lab: str, api: int | None = None) -> None:
    if (
        not isinstance(lab, str)
        or lab not in MODULES
        or api is not None
        and (type(api) is not int or api not in API_VERSIONS[lab])
    ):
        raise CourseError(f"Unsupported lab/API: {lab}/{api}; update the course files.")


def get_lab(lab: str):
    require_lab(lab)
    return import_module(f"coursekit.labs.{MODULES[lab]}")
