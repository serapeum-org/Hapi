"""What the rest of the package is built on, and what it imports nothing to provide.

Nothing here imports from any other `hapi` subpackage, which is the property that makes it
the bottom of the layering: the simulation calendar, the declarative run configuration, and
the warning-silencing helpers.

Every public class is re-exported, so `from hapi.core import RunConfig` works alongside
`from hapi.core.config import RunConfig`.
"""

from __future__ import annotations

from hapi.core.config import (
    CatchmentConfig,
    ConceptualModelConfig,
    FlowNetworkConfig,
    GaugesConfig,
    MeteoConfig,
    OutputsConfig,
    ParametersConfig,
    RunConfig,
)
from hapi.core.period import SimulationPeriod
from hapi.core.silence import InstabilityWarning, SilencePandasWarning

__all__ = [
    "CatchmentConfig",
    "ConceptualModelConfig",
    "FlowNetworkConfig",
    "GaugesConfig",
    "InstabilityWarning",
    "MeteoConfig",
    "OutputsConfig",
    "ParametersConfig",
    "RunConfig",
    "SilencePandasWarning",
    "SimulationPeriod",
]
