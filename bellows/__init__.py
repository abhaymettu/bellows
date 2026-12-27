"""Keep the control client usable without loading Torch or a model."""

__all__ = ["Runtime", "pack"]


def __getattr__(name):
    if name == "Runtime":
        from .runtime import Runtime

        return Runtime
    if name == "pack":
        from .artifact import pack

        return pack
    raise AttributeError(name)
