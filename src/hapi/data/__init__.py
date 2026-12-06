"""Access to the global parameter datasets the model can be initialised from.

Downloading only: nothing here reads a raster into the model. `figshare` fetches the Beck et
al. (2016) parameter sets into `HAPI_DATA_DIR`; the readers that then consume them live in
`hapi.inputs`.

Every public class is re-exported, so `from hapi.data import ParameterManager` works
alongside `from hapi.data.figshare import ParameterManager`.
"""

from __future__ import annotations

from hapi.data.figshare import (
    FigshareAPIClient,
    FileManager,
    Parameter,
    ParameterManager,
)

__all__ = [
    "FigshareAPIClient",
    "FileManager",
    "Parameter",
    "ParameterManager",
]
