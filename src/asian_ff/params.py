"""
Parameter specifications and validation for the Asian option solver (Milestone 7).

Defines frozen dataclasses for continuous model parameters and numerical grid
settings with strict domain validation (finite values, positivity, non-negativity,
integer counts, and proper time ordering 0 < t_min < t_h < T).
"""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class ModelParams:
    """Continuous market and contract parameters under risk-neutral measure.

    Attributes:
        r: Risk-free interest rate (non-negative, r >= 0). Default: 0.05.
        sigma: Spot price volatility (strictly positive, sigma > 0). Default: 0.30.
        T: Maturity time in years (strictly positive, T > 0). Default: 1.0.
    """

    r: float = 0.05
    sigma: float = 0.30
    T: float = 1.0

    def __post_init__(self) -> None:
        # Validate types and finite values
        for name, val in [("r", self.r), ("sigma", self.sigma), ("T", self.T)]:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"Parameter '{name}' must be a float or int, got {type(val).__name__}")
            if not math.isfinite(val):
                raise ValueError(f"Parameter '{name}' must be finite, got {val}")

        if self.r < 0.0:
            raise ValueError(f"Risk-free rate 'r' must be non-negative (r >= 0), got {self.r}")
        if self.sigma <= 0.0:
            raise ValueError(f"Volatility 'sigma' must be strictly positive (sigma > 0), got {self.sigma}")
        if self.T <= 0.0:
            raise ValueError(f"Maturity 'T' must be strictly positive (T > 0), got {self.T}")


@dataclass(frozen=True)
class GridParams:
    """Numerical discretization grid settings.

    Attributes:
        t_h: Handover calendar time between penalty and front-fixing stages.
             Default: 0.9 (matching 0.9 * T for default T = 1.0).
        t_min: Cutoff calendar time near zero singularity.
               Default: 0.001 (matching 0.001 * T for default T = 1.0).
        N: Number of front-fixing spatial intervals on [0, 1]. Default: 200.
        M: Number of front-fixing time intervals. Default: 200.
        dxi: Uniform spatial step for penalty grid. Default: 0.005.
        xi_max: Upper boundary for penalty spatial grid. Default: 6.0.
        M_p: Number of penalty stage time intervals. Default: 400.
    """

    t_h: float = 0.9
    t_min: float = 0.001
    N: int = 200
    M: int = 200
    dxi: float = 0.005
    xi_max: float = 6.0
    M_p: int = 400

    def __post_init__(self) -> None:
        # Validate float fields
        float_fields = [
            ("t_h", self.t_h),
            ("t_min", self.t_min),
            ("dxi", self.dxi),
            ("xi_max", self.xi_max),
        ]
        for name, val in float_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"Parameter '{name}' must be a float or int, got {type(val).__name__}")
            if not math.isfinite(val):
                raise ValueError(f"Parameter '{name}' must be finite, got {val}")

        # Validate integer fields
        int_fields = [("N", self.N), ("M", self.M), ("M_p", self.M_p)]
        for name, val in int_fields:
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"Interval count '{name}' must be an integer, got {type(val).__name__}")
            if val <= 0:
                raise ValueError(f"Interval count '{name}' must be strictly positive, got {val}")

        if self.dxi <= 0.0:
            raise ValueError(f"Spatial step 'dxi' must be strictly positive, got {self.dxi}")
        if self.xi_max <= 0.0:
            raise ValueError(f"Upper bound 'xi_max' must be strictly positive, got {self.xi_max}")
        if self.t_min <= 0.0:
            raise ValueError(f"Cutoff time 't_min' must be strictly positive, got {self.t_min}")
        if self.t_h <= self.t_min:
            raise ValueError(
                f"Handover time 't_h' must be strictly greater than 't_min': got t_h={self.t_h}, t_min={self.t_min}"
            )

        # Check integer compatibility of dxi and xi_max accounting for floating-point precision
        n_xi = round(self.xi_max / self.dxi)
        if not math.isclose(n_xi * self.dxi, self.xi_max, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"Incompatible grid parameters: xi_max={self.xi_max} is not an integer multiple of dxi={self.dxi}."
            )

        # Ensure xi = 1 is exactly on the penalty grid
        n_1 = round(1.0 / self.dxi)
        if not math.isclose(n_1 * self.dxi, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"Incompatible grid parameter: dxi={self.dxi} does not divide 1.0 (xi = 1 would not be a grid node)."
            )

        if self.xi_max < 1.0:
            raise ValueError(
                f"Upper bound xi_max={self.xi_max} must be >= 1.0 so that xi = 1 is inside the grid domain."
            )

    @classmethod
    def default_for_T(
        cls,
        T: float,
        N: int = 200,
        M: int = 200,
        dxi: float = 0.005,
        xi_max: float = 6.0,
        M_p: int = 400,
    ) -> "GridParams":
        """Construct default grid parameters scaled to a given maturity T."""
        if isinstance(T, bool) or not isinstance(T, (int, float)) or not math.isfinite(T) or T <= 0.0:
            raise ValueError(f"Maturity T must be a finite positive number, got {T}")
        return cls(
            t_h=0.9 * T,
            t_min=0.001 * T,
            N=N,
            M=M,
            dxi=dxi,
            xi_max=xi_max,
            M_p=M_p,
        )


def validate_params(model: ModelParams, grid: GridParams) -> None:
    """Validate joint consistency between model and grid parameters.

    Specifically verifies the fundamental time ordering:
        0 < t_min < t_h < T.
    """
    if not isinstance(model, ModelParams):
        raise TypeError(f"Expected ModelParams instance, got {type(model).__name__}")
    if not isinstance(grid, GridParams):
        raise TypeError(f"Expected GridParams instance, got {type(grid).__name__}")

    if grid.t_h >= model.T:
        raise ValueError(
            f"Handover time 't_h' must be strictly less than maturity 'T': got t_h={grid.t_h}, T={model.T}"
        )
    if not (0.0 < grid.t_min < grid.t_h < model.T):
        raise ValueError(
            f"Ordering violation: expected 0 < t_min < t_h < T, "
            f"got 0 < {grid.t_min} < {grid.t_h} < {model.T}"
        )


@dataclass(frozen=True)
class AsianParams:
    """Unified container combining model and grid parameters."""

    model: ModelParams = field(default_factory=ModelParams)
    grid: GridParams = field(default_factory=GridParams)

    def __post_init__(self) -> None:
        validate_params(self.model, self.grid)

    @classmethod
    def create_default(
        cls,
        r: float = 0.05,
        sigma: float = 0.30,
        T: float = 1.0,
        N: int = 200,
        M: int = 200,
        dxi: float = 0.005,
        xi_max: float = 6.0,
        M_p: int = 400,
    ) -> "AsianParams":
        """Create a default AsianParams instance, scaling t_h and t_min with T."""
        model = ModelParams(r=r, sigma=sigma, T=T)
        grid = GridParams.default_for_T(
            T=T,
            N=N,
            M=M,
            dxi=dxi,
            xi_max=xi_max,
            M_p=M_p,
        )
        return cls(model=model, grid=grid)
