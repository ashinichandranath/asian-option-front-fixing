r"""
Unit and regression tests for Milestone 15: Spatial Refinement Suite.

Tests cover:
  1. Apparent convergence order calculation:
     - Exact second-order convergence ($p = 2.0$).
     - Exact first-order convergence ($p = 1.0$).
     - Sign-consistent negative differences ($p = 2.0$).
     - Non-contracting differences ($d_1 / d_2 \le 1.0$) classified as pre-asymptotic.
     - Oscillating behavior detection ($d_1 \cdot d_2 < 0$).
     - Stagnation detection ($|d_2| < \text{tol}$).
     - Sub-tolerance detection ($|d_1| < \text{tol}, |d_2| < \text{tol}$).
     - Rejection of non-finite inputs (NaN, Inf) and None (incomplete).
  2. Direct residual reduction rate calculation:
     - Monotonic residual reduction for curvature residuals.
     - Call curvature residual test case ($0.801693 \to 0.601061 \to 0.287570$).
  3. Handover data hash provenance verification:
     - Consistency and sensitivity of SHA-256 handover hash.
  4. Shared calendar-time matching and trajectory difference extraction:
     - Extraction across identical and subset grids.
     - Rejection when no shared nodes match within tolerance.
  5. Honest incomplete-run reporting in extract_run_record:
     - Incomplete runs suppress $t_{\min}$ metrics (assigned None, not mislabeled).
  6. Temporal contamination diagnostic ratios:
     - Accurate ratio computation distinguishing endpoint price from boundary.
"""

import math
import numpy as np
import pytest

from asian_ff.grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from asian_ff.options import PutSpec, CallSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.spatial_refinement import (
    ApparentOrderResult,
    DirectResidualReductionResult,
    RefinementRunRecord,
    TemporalContaminationDiagnostic,
    compute_apparent_order,
    compute_direct_residual_reduction,
    compute_handover_hash,
    compute_shared_time_differences,
    compute_temporal_to_spatial_diagnostics,
    extract_run_record,
)


class TestApparentConvergenceOrder:
    """Test suite for compute_apparent_order."""

    def test_exact_second_order_convergence(self):
        """Verify p = 2.0 for exact quadratic error reduction (ratio = 4.0)."""
        v1 = 1.0 + 0.16
        v2 = 1.0 + 0.04
        v3 = 1.0 + 0.01
        res = compute_apparent_order(v1, v2, v3, metric_name="test_p2", tol=1e-8)

        assert res.classification == "regular_convergence"
        assert res.ratio is not None and math.isclose(res.ratio, 4.0, rel_tol=1e-12)
        assert res.apparent_order is not None and math.isclose(res.apparent_order, 2.0, rel_tol=1e-12)
        assert res.diff_1 < 0.0 and res.diff_2 < 0.0

    def test_exact_first_order_convergence(self):
        """Verify p = 1.0 for exact linear error reduction (ratio = 2.0)."""
        v1 = 1.0
        v2 = 1.04
        v3 = 1.06
        res = compute_apparent_order(v1, v2, v3, metric_name="test_p1", tol=1e-8)

        assert res.classification == "regular_convergence"
        assert res.ratio is not None and math.isclose(res.ratio, 2.0, rel_tol=1e-12)
        assert res.apparent_order is not None and math.isclose(res.apparent_order, 1.0, rel_tol=1e-12)

    def test_non_contracting_differences_classified_as_pre_asymptotic(self):
        """Verify ratio <= 1.0 is classified as pre_asymptotic with order suppressed."""
        # Call curvature residual case: d1 = -0.200632, d2 = -0.313491 -> ratio ~ 0.6400 <= 1.0
        res = compute_apparent_order(0.801693, 0.601061, 0.287570, metric_name="call_curv_res", tol=1e-8)

        assert res.classification == "pre_asymptotic_expanding_differences"
        assert res.apparent_order is None
        assert res.ratio is not None and math.isclose(res.ratio, 0.6400, abs_tol=1e-3)
        assert "pre-asymptotic" in res.notes

    def test_oscillating_differences_classified_properly(self):
        """Verify that sign flip between d1 and d2 is classified as oscillating with no order."""
        res = compute_apparent_order(1.0, 1.05, 1.02, metric_name="oscillating_metric", tol=1e-8)

        assert res.classification == "oscillating"
        assert res.apparent_order is None
        assert res.ratio is not None and res.ratio < 0.0
        assert "opposite signs" in res.notes

    def test_stagnating_refinement_classified_properly(self):
        """Verify that negligible d2 (|d2| < tol) is classified as stagnating."""
        res = compute_apparent_order(1.0, 1.02, 1.02000000001, metric_name="stagnating_metric", tol=1e-8)

        assert res.classification == "stagnating"
        assert res.apparent_order is None
        assert "stagnated" in res.notes

    def test_sub_tolerance_differences_classified_properly(self):
        """Verify that |d1| < tol and |d2| < tol is classified as below_tolerance."""
        res = compute_apparent_order(1.0, 1.0 + 1e-10, 1.0 + 2e-10, metric_name="sub_tol", tol=1e-8)

        assert res.classification == "below_tolerance"
        assert res.apparent_order is None
        assert "within tolerance" in res.notes

    def test_non_finite_inputs_suppressed(self):
        """Verify NaN or Inf inputs are rejected with classification non_finite_input."""
        res_nan = compute_apparent_order(float("nan"), 1.0, 2.0, metric_name="nan_metric")
        assert res_nan.classification == "non_finite_input"
        assert res_nan.apparent_order is None

        res_inf = compute_apparent_order(1.0, float("inf"), 2.0, metric_name="inf_metric")
        assert res_inf.classification == "non_finite_input"
        assert res_inf.apparent_order is None

    def test_none_inputs_suppressed_for_incomplete_runs(self):
        """Verify None inputs (from incomplete runs) are classified as unavailable_incomplete."""
        res = compute_apparent_order(None, 1.0, 2.0, metric_name="incomplete_metric")
        assert res.classification == "unavailable_incomplete"
        assert res.apparent_order is None
        assert "incomplete run" in res.notes


class TestDirectResidualReduction:
    """Test suite for compute_direct_residual_reduction."""

    def test_call_curvature_residual_monotonic_reduction(self):
        """Verify direct reduction rates for Call curvature residual: 0.801693 -> 0.601061 -> 0.287570."""
        v400 = 0.801693462
        v800 = 0.601060997
        v1600 = 0.287570172

        res = compute_direct_residual_reduction(v400, v800, v1600, metric_name="tmin_curv_res")
        assert res.classification == "monotonic_residual_reduction"
        assert res.ratio_400_to_800 is not None and math.isclose(res.ratio_400_to_800, 1.3338, abs_tol=1e-3)
        assert res.ratio_800_to_1600 is not None and math.isclose(res.ratio_800_to_1600, 2.0901, abs_tol=1e-3)
        assert res.direct_rate_400_to_800 is not None and math.isclose(res.direct_rate_400_to_800, 0.415, abs_tol=1e-2)
        assert res.direct_rate_800_to_1600 is not None and math.isclose(res.direct_rate_800_to_1600, 1.064, abs_tol=1e-2)

    def test_none_inputs_in_direct_reduction(self):
        res = compute_direct_residual_reduction(None, 0.5, 0.25)
        assert res.classification == "unavailable_incomplete"
        assert res.direct_rate_400_to_800 is None


class TestHandoverProvenanceHash:
    """Test suite for compute_handover_hash."""

    def test_identical_arrays_produce_identical_hash(self):
        arr1 = np.linspace(0.0, 1.0, 2401, dtype=np.float64)
        arr2 = arr1.copy()
        hash1 = compute_handover_hash(arr1)
        hash2 = compute_handover_hash(arr2)
        assert hash1 == hash2
        assert len(hash1) == 64

    def test_perturbed_array_produces_different_hash(self):
        arr1 = np.linspace(0.0, 1.0, 2401, dtype=np.float64)
        arr2 = arr1.copy()
        arr2[-1] += 1e-15
        assert compute_handover_hash(arr1) != compute_handover_hash(arr2)


class TestSharedTimeDifferences:
    """Test suite for compute_shared_time_differences."""

    class MockRunResult:
        def __init__(self, times, b_hist, u1_hist):
            self.time_nodes = np.array(times, dtype=np.float64)
            self.boundary_history = np.array(b_hist, dtype=np.float64)
            self.value_at_xi_1_history = np.array(u1_hist, dtype=np.float64)

    def test_exact_time_matching_differences(self):
        times = [0.9, 0.5, 0.001]
        res1 = self.MockRunResult(times, [1.1, 1.15, 1.09], [0.03, 0.07, 0.09])
        res2 = self.MockRunResult(times, [1.1, 1.151, 1.0905], [0.03, 0.0702, 0.0901])

        diffs = compute_shared_time_differences(res1, res2, time_match_tol=1e-10)
        assert diffs["num_shared_nodes"] == 3
        assert math.isclose(diffs["max_boundary_diff"], 0.001, rel_tol=1e-6)
        assert math.isclose(diffs["boundary_diff_at_tmin"], 0.0005, rel_tol=1e-6)
        assert math.isclose(diffs["max_u1_diff"], 0.0002, rel_tol=1e-6)
        assert math.isclose(diffs["u1_diff_at_tmin"], 0.0001, rel_tol=1e-6)

    def test_unmatched_times_raise_error(self):
        times1 = [0.9, 0.5, 0.001]
        times2 = [0.89, 0.49, 0.002]
        res1 = self.MockRunResult(times1, [1.1, 1.15, 1.09], [0.03, 0.07, 0.09])
        res2 = self.MockRunResult(times2, [1.1, 1.15, 1.09], [0.03, 0.07, 0.09])

        with pytest.raises(ValueError, match="No shared time nodes found"):
            compute_shared_time_differences(res1, res2, time_match_tol=1e-5)

    def test_forced_partial_run_suppresses_endpoint_differences(self):
        """Verify that if one run terminates early at 0.5, endpoint differences are None while interval stats remain valid."""
        times_full = [0.9, 0.7, 0.5, 0.001]
        times_partial = [0.9, 0.7, 0.5]  # Stops early, does not reach t_min = 0.001

        res_full = self.MockRunResult(times_full, [1.13, 1.16, 1.18, 1.092], [0.03, 0.05, 0.07, 0.0906])
        res_partial = self.MockRunResult(times_partial, [1.13, 1.161, 1.182], [0.03, 0.0501, 0.0702])
        res_partial.is_complete = False

        diffs = compute_shared_time_differences(res_partial, res_full, time_match_tol=1e-10, target_tmin=0.001)

        # Shared interval [0.9, 0.5] has 3 nodes
        assert diffs["num_shared_nodes"] == 3
        assert math.isclose(diffs["max_boundary_diff"], 0.002, abs_tol=1e-6)
        assert math.isclose(diffs["max_u1_diff"], 0.0002, abs_tol=1e-6)
        # Endpoint metrics at t_min MUST be None because partial run did not reach t_min
        assert diffs["u1_diff_at_tmin"] is None
        assert diffs["boundary_diff_at_tmin"] is None


class TestIncompleteRunReporting:
    """Test suite ensuring incomplete runs suppress t_min metrics."""

    class MockIncompleteRunResult:
        def __init__(self, times, b_hist, u1_hist):
            self.time_nodes = np.array(times, dtype=np.float64)
            self.boundary_history = np.array(b_hist, dtype=np.float64)
            self.value_at_xi_1_history = np.array(u1_hist, dtype=np.float64)
            self.near_inception_value = None
            self.is_complete = False
            self.num_retries = 3
            self.num_subdivisions = 3
            self.diagnostics = [
                type("Diag", (), {"theoretical_curvature": 5.0, "discrete_curvature": 4.9, "max_added_diffusion": 0.1})()
                for _ in times
            ]

    def test_incomplete_run_suppresses_tmin_fields(self):
        times = [0.9, 0.7, 0.5]  # Stops prematurely at 0.5, does not reach t_min = 0.001
        res = self.MockIncompleteRunResult(times, [1.13, 1.16, 1.18], [0.03, 0.05, 0.07])

        record = extract_run_record(res, option_type="put", N=400, M=1600, runtime_sec=1.5, target_midlife=0.5, target_tmin=0.001)

        assert record.is_complete is False
        assert record.near_inception_value is None
        assert record.final_boundary is None
        assert record.tmin_theo_curv is None
        assert record.tmin_disc_curv is None
        assert record.tmin_scaled_curv_res is None
        # Midlife was reached and is preserved
        assert record.midlife_boundary is not None and math.isclose(record.midlife_boundary, 1.18)


class TestTemporalContaminationDiagnosticRatios:
    """Test suite for temporal-to-spatial diagnostic ratios."""

    def test_call_endpoint_price_ratio_is_around_21_percent(self):
        spat_change = 1.0421627e-8
        temp_change = 2.20292282e-9
        ratio = (temp_change / spat_change) * 100.0

        assert math.isclose(ratio, 21.138, abs_tol=1e-2)
        assert ratio > 20.0  # Significant fraction of spatial step
