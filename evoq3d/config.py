from pathlib import Path


def resolve_config_path(path):
    """Accept the two former bundled filenames, never replace a user's config."""
    config = Path(path)
    aliases = {"BQNet_res.yaml": "EvoQ3D_res.yaml", "BQNet_gres.yaml": "EvoQ3D_gres.yaml"}
    if (not config.exists() and config.name in aliases
            and config.parent.resolve() == Path(__file__).resolve().parents[1] / "configs"):
        return str(config.with_name(aliases[config.name]))
    return str(config)
