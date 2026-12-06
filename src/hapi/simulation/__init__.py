"""The vocabulary a run is stated in, shared by the builder and the engine.

`validated` holds the model that passed validation -- `DistributedRun`, `LumpedRun` -- which
is what an engine entry point actually consumes. `results` holds what one produced.
`protocols` states structurally what a run requires, so the engine never has to import the
builder to say it.

These sit below both `hapi.model` and `hapi.engine` for that reason: put them in the engine
and the builder would have to reach upwards for its own output type.

Every public class is re-exported, so `from hapi.simulation import SimulationResults` works
alongside `from hapi.simulation.results import SimulationResults`.
"""

from __future__ import annotations

from hapi.simulation.protocols import (
    CatchmentLike,
    SpatialDistribution,
    SupportsQsim,
)
from hapi.simulation.results import RoutingKind, SimulationResults
from hapi.simulation.validated import DistributedRun, LumpedRun

__all__ = [
    "CatchmentLike",
    "DistributedRun",
    "LumpedRun",
    "RoutingKind",
    "SimulationResults",
    "SpatialDistribution",
    "SupportsQsim",
]
