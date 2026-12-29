"""
Option specifications and boundary conditions for Asian options (Milestone 7).

Provides PutSpec and CallSpec with:
  - Reduced payoffs for scalars and NumPy arrays.
  - Coordinate mappings between physical similarity ratio xi = A/S and computational
    front-fixed coordinate x in [0, 1].
  - Value matching w(1, t) and smooth-pasting target w_x(1, t) at the free boundary.
  - Necessary boundary bounds for B(t).
  - Referenced expiry boundary limits xi*(T-).

Special Handling for the Call Endpoint at x = 0:
  The reciprocal mapping for the call relates x = B_c / xi.  At the computational
  endpoint x = 0, the physical coordinate is the limiting far-field endpoint xi -> infinity.
  The mapping explicitly maps x = 0 <-> xi = infinity without triggering division-by-zero
  warnings, and helper methods ensure x = 0 is isolated from finite-coordinate operations.
"""

from abc import ABC, abstractmethod
import math
from typing import Union
import numpy as np


def _validate_scalar(
    name: str,
    val: Union[int, float],
    min_val: float = 0.0,
    strictly_positive: bool = True,
    max_val: Union[float, None] = None,
) -> float:
    """Validate that a scalar parameter is a finite real number satisfying domain bounds."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating)):
        raise TypeError(f"Parameter '{name}' must be a float or int, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
    if strictly_positive and fval <= min_val:
        raise ValueError(f"Parameter '{name}' must be strictly greater than {min_val}, got {val}")
    if not strictly_positive and fval < min_val:
        raise ValueError(f"Parameter '{name}' must be greater than or equal to {min_val}, got {val}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"Parameter '{name}' must be less than or equal to {max_val}, got {val}")
    return fval


class OptionSpec(ABC):
    """Abstract base class for Asian option specifications."""

    @property
    @abstractmethod
    def option_type(self) -> str:
        """String identifier ('put' or 'call')."""
        pass

    @abstractmethod
    def payoff(self, xi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Compute the reduced intrinsic payoff g(xi)."""
        pass

    @abstractmethod
    def xi_to_x(self, xi: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Map physical similarity coordinate xi to computational coordinate x."""
        pass

    @abstractmethod
    def x_to_xi(self, x: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Map computational coordinate x to physical similarity coordinate xi."""
        pass

    @abstractmethod
    def value_matching(self, B: float) -> float:
        """Compute value-matching condition at x = 1: u(B, t) = g(B)."""
        pass

    @abstractmethod
    def smooth_pasting_target(self, B: float) -> float:
        """Compute smooth-pasting spatial derivative target at x = 1."""
        pass

    @abstractmethod
    def necessary_bound(self, t: float, r: float) -> float:
        """Return the necessary boundary bound at calendar time t with rate r."""
        pass

    @abstractmethod
    def expiry_limit(self, T: float, r: float) -> float:
        """Return the referenced limiting boundary value xi*(T-) as t -> T-."""
        pass


class PutSpec(OptionSpec):
    """American floating-strike Asian put option specification.

    Payoff:
        g(xi) = (xi - 1)^+

    Front-fixing transformation (Landau scaling):
        x = xi / B_p(t),  xi = x * B_p(t),  x in [0, 1].

    Boundary conditions at x = 1:
        Value matching:       w(1, t) = B_p(t) - 1
        Smooth-pasting target: w_x(1, t) = B_p(t)

    Analytical bounds:
        Necessary lower bound: B_p(t) >= max(1, 1 / (1 + r*t)) = 1.0
        Expiry boundary limit:  xi_p*(T-) = 1.0 (Bokes & Sevcovic 2011)
    """

    @property
    def option_type(self) -> str:
        return "put"

    def payoff(self, xi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Reduced put payoff g(xi) = max(xi - 1, 0)."""
        if isinstance(xi, np.ndarray):
            if np.any(xi < 0.0):
                raise ValueError("Physical coordinate xi must be non-negative.")
            return np.maximum(xi - 1.0, 0.0)
        if isinstance(xi, (int, float, np.floating)):
            if xi < 0.0:
                raise ValueError(f"Physical coordinate xi must be non-negative, got {xi}")
            return float(max(float(xi) - 1.0, 0.0))
        raise TypeError(f"Expected float or numpy.ndarray, got {type(xi).__name__}")

    def xi_to_x(self, xi: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Physical to computational map: x = xi / B_p."""
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)
        if isinstance(xi, np.ndarray):
            if np.any(np.isnan(xi)):
                raise ValueError("Physical coordinate xi contains NaN.")
            if np.any(xi < 0.0):
                raise ValueError("Physical coordinate xi must be non-negative.")
            return xi / B_val
        if isinstance(xi, (int, float, np.floating)):
            if isinstance(xi, bool):
                raise TypeError("Physical coordinate xi cannot be boolean.")
            fxi = float(xi)
            if math.isnan(fxi) or fxi < 0.0:
                raise ValueError(f"Physical coordinate xi must be non-negative and non-NaN, got {xi}")
            return fxi / B_val
        raise TypeError(f"Expected float or numpy.ndarray, got {type(xi).__name__}")

    def x_to_xi(self, x: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Computational to physical map: xi = x * B_p."""
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)
        if isinstance(x, np.ndarray):
            if np.any(np.isnan(x)):
                raise ValueError("Computational coordinate x contains NaN.")
            if np.any(x < 0.0):
                raise ValueError("Computational coordinate x must be non-negative.")
            return x * B_val
        if isinstance(x, (int, float, np.floating)):
            if isinstance(x, bool):
                raise TypeError("Computational coordinate x cannot be boolean.")
            fx = float(x)
            if math.isnan(fx) or fx < 0.0:
                raise ValueError(f"Computational coordinate x must be non-negative and non-NaN, got {x}")
            return fx * B_val
        raise TypeError(f"Expected float or numpy.ndarray, got {type(x).__name__}")

    def value_matching(self, B: float) -> float:
        """Put value matching at x = 1: w(1, t) = B_p - 1."""
        B_val = _validate_scalar("B", B, min_val=1.0, strictly_positive=False)
        return B_val - 1.0

    def smooth_pasting_target(self, B: float) -> float:
        """Put smooth pasting target at x = 1: w_x(1, t) = B_p."""
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)
        return B_val

    def necessary_bound(self, t: float, r: float) -> float:
        """Necessary lower bound: B_p(t) >= 1.0."""
        _validate_scalar("t", t, min_val=0.0, strictly_positive=True)
        _validate_scalar("r", r, min_val=0.0, strictly_positive=False)
        return 1.0

    def expiry_limit(self, T: float, r: float) -> float:
        """Referenced expiry limit as t -> T-: xi_p*(T-) = 1.0."""
        _validate_scalar("T", T, min_val=0.0, strictly_positive=True)
        _validate_scalar("r", r, min_val=0.0, strictly_positive=False)
        return 1.0


class CallSpec(OptionSpec):
    """American floating-strike Asian call option specification.

    Payoff:
        g(xi) = (1 - xi)^+

    Front-fixing transformation (Reciprocal scaling):
        x = B_c(t) / xi,  xi = B_c(t) / x,  x in (0, 1].
        Limiting endpoint: x = 0 <==> xi -> infinity.

    Boundary conditions at x = 1:
        Value matching:       v(1, t) = 1 - B_c(t)
        Smooth-pasting target: v_x(1, t) = B_c(t)

    Analytical bounds:
        Necessary upper bound: B_c(t) <= 1 / (1 + r*t)
        Expiry boundary limit:  xi_c*(T-) = 1 / (1 + r*T) (Bokes & Sevcovic 2011)
    """

    @property
    def option_type(self) -> str:
        return "call"

    def payoff(self, xi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Reduced call payoff g(xi) = max(1 - xi, 0)."""
        if isinstance(xi, np.ndarray):
            if np.any(xi < 0.0):
                raise ValueError("Physical coordinate xi must be non-negative.")
            return np.maximum(1.0 - xi, 0.0)
        if isinstance(xi, (int, float, np.floating)):
            if xi < 0.0:
                raise ValueError(f"Physical coordinate xi must be non-negative, got {xi}")
            return float(max(1.0 - float(xi), 0.0))
        raise TypeError(f"Expected float or numpy.ndarray, got {type(xi).__name__}")

    def xi_to_x(self, xi: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Physical to computational map: x = B_c / xi.

        Explicitly handles limiting endpoint xi = infinity -> x = 0 without warnings.
        """
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)

        if isinstance(xi, (int, float, np.floating)):
            if isinstance(xi, bool):
                raise TypeError("Physical coordinate xi cannot be boolean.")
            val = float(xi)
            if math.isnan(val) or val < 0.0:
                raise ValueError(f"Physical coordinate xi must be non-negative and non-NaN, got {xi}")
            if math.isinf(val):
                return 0.0
            if val == 0.0:
                return float("inf")
            return float(B_val / val)

        if isinstance(xi, np.ndarray):
            if np.any(np.isnan(xi)):
                raise ValueError("Physical coordinate xi contains NaN.")
            if np.any(xi < 0.0):
                raise ValueError("Physical coordinate xi must be non-negative.")
            # Avoid divide-by-zero or divide-by-inf warnings by masking
            is_inf = np.isposinf(xi)
            is_zero = xi == 0.0
            safe_denom = np.where(is_inf | is_zero, 1.0, xi)
            result = B_val / safe_denom
            result = np.where(is_inf, 0.0, result)
            result = np.where(is_zero, np.inf, result)
            return result

        raise TypeError(f"Expected float or numpy.ndarray, got {type(xi).__name__}")

    def x_to_xi(self, x: Union[float, np.ndarray], B: float) -> Union[float, np.ndarray]:
        """Computational to physical map: xi = B_c / x.

        Explicitly handles limiting endpoint x = 0 -> xi = infinity without warnings.
        """
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)

        if isinstance(x, (int, float, np.floating)):
            if isinstance(x, bool):
                raise TypeError("Computational coordinate x cannot be boolean.")
            val = float(x)
            if math.isnan(val) or val < 0.0:
                raise ValueError(f"Computational coordinate x must be non-negative and non-NaN, got {x}")
            if val == 0.0:
                return float("inf")
            if math.isinf(val):
                return 0.0
            return float(B_val / val)

        if isinstance(x, np.ndarray):
            if np.any(np.isnan(x)):
                raise ValueError("Computational coordinate x contains NaN.")
            if np.any(x < 0.0):
                raise ValueError("Computational coordinate x must be non-negative.")
            is_zero = x == 0.0
            is_inf = np.isposinf(x)
            safe_denom = np.where(is_zero | is_inf, 1.0, x)
            result = B_val / safe_denom
            result = np.where(is_zero, np.inf, result)
            result = np.where(is_inf, 0.0, result)
            return result

        raise TypeError(f"Expected float or numpy.ndarray, got {type(x).__name__}")

    @staticmethod
    def finite_nodes(x_grid: np.ndarray) -> np.ndarray:
        """Extract finite positive computational nodes (x > 0).

        Validates that the input computational grid contains non-negative numbers,
        has no NaNs or inappropriate infinities, and removes the legitimate x = 0 endpoint.
        """
        if not isinstance(x_grid, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(x_grid).__name__}")
        if np.any(np.isnan(x_grid)):
            raise ValueError("Computational grid contains NaN values.")
        if np.any(np.isneginf(x_grid)) or np.any(x_grid < 0.0):
            raise ValueError("Computational grid contains negative values.")
        if np.any(np.isposinf(x_grid)):
            raise ValueError("Computational grid contains positive infinity; computational nodes x must be finite.")
        return x_grid[x_grid > 0.0]

    def value_matching(self, B: float) -> float:
        """Call value matching at x = 1: v(1, t) = 1 - B_c."""
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True, max_val=1.0)
        return 1.0 - B_val

    def smooth_pasting_target(self, B: float) -> float:
        """Call smooth pasting target at x = 1: v_x(1, t) = B_c."""
        B_val = _validate_scalar("B", B, min_val=0.0, strictly_positive=True)
        return B_val

    def necessary_bound(self, t: float, r: float) -> float:
        """Necessary upper bound: B_c(t) <= 1 / (1 + r*t)."""
        t_val = _validate_scalar("t", t, min_val=0.0, strictly_positive=True)
        r_val = _validate_scalar("r", r, min_val=0.0, strictly_positive=False)
        return 1.0 / (1.0 + r_val * t_val)

    def expiry_limit(self, T: float, r: float) -> float:
        """Referenced expiry limit as t -> T-: xi_c*(T-) = 1 / (1 + r*T)."""
        T_val = _validate_scalar("T", T, min_val=0.0, strictly_positive=True)
        r_val = _validate_scalar("r", r, min_val=0.0, strictly_positive=False)
        return 1.0 / (1.0 + r_val * T_val)
