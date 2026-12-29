"""
Cross-check utilities for full-horizon penalty vs. front-fixing comparisons (Milestone 14).

Provides:
  1. Reconstruction of front-fixing solutions on physical coordinates xi in [0, xi_max],
     inserting the exact physical payoff in the early-exercise region.
  2. Profile comparison metrics (max absolute error, mean error, root-mean-square error).
  3. Dynamic matching-calendar-time extraction and difference analysis.
  4. Post-hoc exercise-boundary estimation on penalty profiles where usable.
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .boundary_estimation import (
    BoundaryEstimationResult,
    estimate_exercise_boundary,
)
from .options import OptionSpec
from .penalty import PenaltyStageResult


def reconstruct_frontfix_profile(
    profile_frontfix: np.ndarray,
    B: float,
    x_grid: np.ndarray,
    xi_target: np.ndarray,
    option_type: str,
) -> np.ndarray:
    """Reconstruct physical front-fixing profile u(xi, t) on arbitrary xi_target.

    In the continuation region, interpolates the front-fixing coordinate solution:
      - Put:  w(x, t) on x = xi / B in [0, 1] for xi in [0, B]
      - Call: v(x, t) on x = B / xi in (0, 1] for xi in [B, infinity)
    In the early-exercise region, imposes the exact theoretical obstacle payoff:
      - Put:  u(xi, t) = xi - 1.0 for xi > B
      - Call: u(xi, t) = 1.0 - xi for xi <= B

    Args:
        profile_frontfix: Computed front-fixing profile on x_grid of length N + 1.
        B: Free boundary location at this time level.
        x_grid: Uniform front-fixing spatial grid on [0, 1].
        xi_target: Physical coordinates array at which to evaluate u.
        option_type: 'put' or 'call'.

    Returns:
        1D NumPy array of reconstructed solution u(xi) on xi_target.
    """
    xi_arr = np.asarray(xi_target, dtype=np.float64)
    u_recon = np.zeros_like(xi_arr, dtype=np.float64)
    opt = option_type.lower()

    if opt == "put":
        # Put continuation region: xi in [0, B] <-> x in [0, 1]
        # Exercise region: xi > B <-> exact payoff xi - 1
        x_eval = xi_arr / B
        # Interpolate front-fixing continuation solution
        u_recon = np.interp(x_eval, x_grid, profile_frontfix)
        # Apply exact payoff in exercise region
        exercise_mask = (xi_arr > B)
        u_recon[exercise_mask] = xi_arr[exercise_mask] - 1.0

    elif opt == "call":
        # Call exercise region: xi <= B <-> exact payoff 1 - xi
        # Continuation region: xi > B <-> x = B / xi in (0, 1]
        exercise_mask = (xi_arr <= B)
        continuation_mask = ~exercise_mask

        u_recon[exercise_mask] = 1.0 - xi_arr[exercise_mask]

        if np.any(continuation_mask):
            xi_cont = xi_arr[continuation_mask]
            x_eval = B / xi_cont
            u_recon[continuation_mask] = np.interp(x_eval, x_grid, profile_frontfix)

    else:
        raise ValueError(f"Unknown option_type: {option_type}")

    return u_recon


def compare_profiles_at_time(
    u_reconstructed: np.ndarray,
    u_penalty: np.ndarray,
) -> Dict[str, float]:
    """Compute difference statistics between reconstructed front-fixing profile and penalty profile.

    Args:
        u_reconstructed: Reconstructed physical profile from front-fixing.
        u_penalty: Penalty profile on the same spatial points.

    Returns:
        Dictionary with max_abs_diff, mean_abs_diff, rms_diff, and max_rel_diff.
    """
    diff = np.abs(u_reconstructed - u_penalty)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    rms_diff = float(np.sqrt(np.mean(diff ** 2)))

    # Relative to scale max(1.0, ||u_pen||_inf)
    scale = max(1.0, float(np.max(np.abs(u_penalty))))
    max_rel = float(max_diff / scale)

    return {
        "max_abs_difference": max_diff,
        "mean_abs_difference": mean_diff,
        "rms_difference": rms_diff,
        "max_rel_difference": max_rel,
    }


def select_snapshot_times(
    shared_times: np.ndarray,
    target_times: List[float],
    t_min: Optional[float] = None,
    endpoint_tolerance: float = 1e-10,
    max_target_tolerance: float = 0.05,
) -> Dict[float, int]:
    """Select the index of the nearest computed calendar time for each target time.

    For the terminal endpoint target (target == t_min, or the minimum target when t_min is provided),
    strictly requires matching the exact actual reached endpoint within endpoint_tolerance.
    For any target that is outside the range of shared_times or further than max_target_tolerance,
    raises ValueError indicating the target is unavailable.

    Args:
        shared_times: 1D array of computed calendar times (strictly decreasing).
        target_times: List of requested target times (e.g. [0.90, 0.75, 0.50, 0.25, 0.10, 0.01, 0.001]).
        t_min: Required terminal endpoint time (e.g. 0.001). If None, inferred as min(target_times).
        endpoint_tolerance: Maximum allowed discrepancy for exact endpoint match (default: 1e-10).
        max_target_tolerance: Maximum allowed distance for interior snapshot matching (default: 0.05).

    Returns:
        Dictionary mapping target_time -> index in shared_times.

    Raises:
        ValueError: If shared_times is empty or if an endpoint/target cannot be matched.
    """
    times = np.asarray(shared_times, dtype=np.float64)
    if len(times) == 0:
        raise ValueError("shared_times array is empty.")

    t_earliest = float(times[0])
    t_latest = float(times[-1])
    if t_min is None:
        target_endpoint = min(target_times)
    else:
        target_endpoint = float(t_min)

    selected: Dict[float, int] = {}

    for target in target_times:
        t_tgt = float(target)

        # If this is the terminal endpoint, strictly enforce exact match to the reached endpoint
        if math.isclose(t_tgt, target_endpoint, abs_tol=1e-8):
            actual_endpoint = float(times[-1])
            endpoint_err = abs(actual_endpoint - target_endpoint)
            if endpoint_err > endpoint_tolerance:
                raise ValueError(
                    f"Terminal endpoint {target_endpoint:.8f} was not reached: "
                    f"last computed time is {actual_endpoint:.8f} (discrepancy = {endpoint_err:.3e} > {endpoint_tolerance:.3e})."
                )
            selected[t_tgt] = len(times) - 1
            continue

        # Check if target is outside computed interval
        if t_tgt > t_earliest + 1e-6 or t_tgt < t_latest - 1e-6:
            raise ValueError(
                f"Requested target time {t_tgt:.6f} is unavailable in computed times "
                f"spanning [{t_latest:.6f}, {t_earliest:.6f}]."
            )

        best_idx = int(np.argmin(np.abs(times - t_tgt)))
        actual_t = float(times[best_idx])
        diff = abs(actual_t - t_tgt)
        if diff > max_target_tolerance:
            raise ValueError(
                f"Requested target time {t_tgt:.6f} has no computed neighbor within {max_target_tolerance} "
                f"(nearest computed is {actual_t:.6f}, diff = {diff:.3e})."
            )
        selected[t_tgt] = best_idx

    return selected


def find_shared_time_nodes(
    trajectories: List[np.ndarray],
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Find calendar times that are present in ALL trajectories within tolerance.

    Args:
        trajectories: List of 1D arrays of computed calendar times.
        tolerance: Maximum allowed absolute time discrepancy (default: 1e-10).

    Returns:
        1D array of shared calendar times, sorted descending.
    """
    if not trajectories:
        raise ValueError("trajectories list cannot be empty.")

    base = np.asarray(trajectories[0], dtype=np.float64)
    shared: List[float] = []
    for t_val in base:
        in_all = True
        for other in trajectories[1:]:
            closest = float(other[np.argmin(np.abs(other - t_val))])
            if abs(closest - t_val) > tolerance:
                in_all = False
                break
        if in_all:
            shared.append(float(t_val))

    return np.array(shared, dtype=np.float64)


def select_multi_trajectory_snapshots(
    trajectory_times: Dict[str, np.ndarray],
    nominal_grid: np.ndarray,
    target_times: List[float],
    t_min: float = 0.001,
    time_match_tolerance: float = 1e-10,
    max_target_tolerance: float = 0.05,
) -> List[Dict[str, Any]]:
    """Select snapshot times strictly from the shared nominal grid and match exact indices across trajectories.

    Ensures that:
      1. Snapshot times are selected strictly from the shared nominal grid.
      2. Adaptive-only sub-steps present in only a subset of trajectories are NEVER selected.
      3. Every trajectory contains the selected actual time within time_match_tolerance (1e-10).
      4. For target t_min, strictly matches the terminal reached endpoint.

    Args:
        trajectory_times: Dict mapping trajectory_name -> 1D array of time nodes.
        nominal_grid: Shared nominal time grid (e.g. build_front_fixing_time_grid).
        target_times: List of requested target times (e.g. [0.90, 0.75, 0.50, 0.25, 0.10, 0.01, 0.001]).
        t_min: Terminal endpoint time (default: 0.001).
        time_match_tolerance: Maximum allowed time mismatch across trajectories (default: 1e-10).
        max_target_tolerance: Maximum allowed distance from nominal node to target (default: 0.05).

    Returns:
        List of dicts, each containing:
          - 'requested_target': target float
          - 'actual_time': selected nominal time float
          - 'indices': dict mapping trajectory_name -> exact index in that trajectory's array
    """
    if not trajectory_times:
        raise ValueError("trajectory_times dict cannot be empty.")
    nom = np.asarray(nominal_grid, dtype=np.float64)
    if len(nom) == 0:
        raise ValueError("nominal_grid cannot be empty.")

    selected_snapshots: List[Dict[str, Any]] = []

    for tgt in target_times:
        t_tgt = float(tgt)
        if math.isclose(t_tgt, t_min, abs_tol=1e-8):
            act_t = float(nom[-1])
            if abs(act_t - t_min) > time_match_tolerance:
                raise ValueError(
                    f"Terminal endpoint {t_min:.8f} was not reached on nominal grid: "
                    f"last node is {act_t:.8f} (diff = {abs(act_t - t_min):.3e} > {time_match_tolerance:.3e})."
                )
        else:
            best_nom_idx = int(np.argmin(np.abs(nom - t_tgt)))
            act_t = float(nom[best_nom_idx])
            diff = abs(act_t - t_tgt)
            if diff > max_target_tolerance:
                raise ValueError(
                    f"Requested target time {t_tgt:.6f} has no nominal neighbor within {max_target_tolerance} "
                    f"(nearest nominal is {act_t:.6f}, diff = {diff:.3e})."
                )

        # Match exact index in every trajectory
        matched_indices: Dict[str, int] = {}
        for name, t_arr in trajectory_times.items():
            arr = np.asarray(t_arr, dtype=np.float64)
            closest_idx = int(np.argmin(np.abs(arr - act_t)))
            err = abs(arr[closest_idx] - act_t)
            if err > time_match_tolerance:
                raise RuntimeError(
                    f"Trajectory '{name}' does not contain shared nominal time {act_t:.10f} "
                    f"(nearest computed is {arr[closest_idx]:.10f}, diff = {err:.3e} > {time_match_tolerance:.3e})."
                )
            if math.isclose(t_tgt, t_min, abs_tol=1e-8) and closest_idx != len(arr) - 1:
                raise RuntimeError(
                    f"Trajectory '{name}' matched endpoint at index {closest_idx} != terminal {len(arr) - 1}."
                )
            matched_indices[name] = closest_idx

        selected_snapshots.append({
            "requested_target": t_tgt,
            "actual_time": act_t,
            "indices": matched_indices,
        })

    return selected_snapshots


def compare_profiles_on_interval(
    u1: np.ndarray,
    u2: np.ndarray,
    xi_grid: np.ndarray,
    xi_interval: Tuple[float, float],
) -> Dict[str, float]:
    """Compute difference statistics on a specified common spatial sub-interval.

    Args:
        u1: First profile on xi_grid.
        u2: Second profile on xi_grid.
        xi_grid: Spatial coordinates array.
        xi_interval: (xi_min, xi_max) bounds for the evaluation interval.

    Returns:
        Dictionary with max_abs_difference, mean_abs_difference, rms_difference,
        max_diff_location, and number of evaluated nodes.
    """
    mask = (xi_grid >= xi_interval[0] - 1e-12) & (xi_grid <= xi_interval[1] + 1e-12)
    if not np.any(mask):
        raise ValueError(f"No grid points found in interval {xi_interval}.")

    sub_diff = np.abs(u1[mask] - u2[mask])
    max_idx = int(np.argmax(sub_diff))
    sub_xi = xi_grid[mask]

    return {
        "max_abs_difference": float(np.max(sub_diff)),
        "mean_abs_difference": float(np.mean(sub_diff)),
        "rms_difference": float(np.sqrt(np.mean(sub_diff ** 2))),
        "max_diff_location": float(sub_xi[max_idx]),
        "nodes_count": int(np.sum(mask)),
    }


def estimate_boundary_from_profile(
    profile: np.ndarray,
    xi_grid: np.ndarray,
    t_val: float,
    spec: OptionSpec,
    r: float,
    sigma: float,
    max_violation: float = 1e-8,
    resolution_threshold: float = 100.0,
) -> BoundaryEstimationResult:
    """Extract early-exercise boundary from a penalty profile using Milestone 10 estimators.

    Wraps estimate_exercise_boundary by providing a compatible duck-typed stage result.
    If extraction fails or fails usability screens, b_res.is_usable will be False and
    the reason will be visible.

    Args:
        profile: Solution vector on xi_grid at time t_val.
        xi_grid: Uniform penalty spatial grid on [0, xi_max].
        t_val: Calendar time at which boundary is estimated.
        spec: OptionSpec (PutSpec or CallSpec).
        r: Risk-free rate.
        sigma: Volatility.
        max_violation: Measured penalty obstacle violation at this or nearby step.
        resolution_threshold: Minimum resolution ratio required for usability.

    Returns:
        BoundaryEstimationResult with E1, E2, E3 estimates and usability status.
    """
    class _DuckPenaltyStageResult:
        def __init__(self, p: np.ndarray, g: np.ndarray, viol: float, t: float, opt_type: str, rho_val: float):
            self.handover_profile = p
            self.spatial_grid = g
            self.max_violation = viol
            self.handover_time = t
            self.option_type = opt_type
            self.settings = {"rho": float(rho_val)}
            self.raw_residuals_per_step = [0.0]
            self.normalized_residuals_per_step = [0.0]

    duck = _DuckPenaltyStageResult(profile, xi_grid, max_violation, t_val, spec.option_type, 1e9)
    return estimate_exercise_boundary(
        spec=spec,
        stage_result=duck,  # type: ignore
        r=r,
        sigma=sigma,
        t_h=t_val,
        resolution_threshold=resolution_threshold,
    )
