__all__ = ["EvoQ3D"]


def __getattr__(name):
    if name == "EvoQ3D":
        from .evoq3d import EvoQ3D
        return EvoQ3D
    raise AttributeError(name)
