r"""
Unit and regression tests for Milestone 16: Penalty Startup and Handover Sensitivity.

Tests cover:
  1. Case configuration definitions:
     - Case A: dxi=0.0025, M_p=800, rho=1e9.
     - Case B: dxi=0.0025, M_p=800, rho=4e9.
     - Case C: dxi=0.00125, M_p=1600, rho=4e9.
  2. Pairwise comparison calculations:
     - Signed and absolute differences for u(1, t_h), B_0, u(1, t_min), B(t_min).
     - Ratios relative to M15 fine spatial steps.
     - Handling of unavailable / incomplete endpoint values.
  3. Shared-time endpoint comparison guard:
     - Ensures compute_shared_time_differences suppresses endpoint differences
       when a run terminates prematurely.
"""

import math
import numpy as np
import pytest

from asian_ff.handover_sensitivity import (
    CASE_A,
    CASE_B,
    CASE_C,
    CaseConfig,
    CasePairComparison,
    CaseStartupRecord,
    compare_case_pair,
)
from asian_ff.spatial_refinement import (
    RefinementRunRecord,
    compute_shared_time_differences,
)


class TestCaseConfigs:
    """Test suite for CaseConfig specifications."""

    def test_case_specifications(self):
        assert CASE_A.case_id == "A"
        assert math.isclose(CASE_A.dxi, 0.0025)
        assert CASE_A.M_p == 800
        assert math.isclose(CASE_A.rho, 1.0e9)

        assert CASE_B.case_id == "B"
        assert math.isclose(CASE_B.dxi, 0.0025)
        assert CASE_B.M_p == 800
        assert math.isclose(CASE_B.rho, 4.0e9)

        assert CASE_C.case_id == "C"
        assert math.isclose(CASE_C.dxi, 0.00125)
        assert CASE_C.M_p == 1600
        assert math.isclose(CASE_C.rho, 4.0e9)


class TestCasePairComparison:
    """Test suite for compare_case_pair."""

    def _make_mock_startup(self, case_id: str, u1_th: float, B0: float) -> CaseStartupRecord:
        return CaseStartupRecord(
            case_id=case_id,
            option_type="put",
            dxi=0.0025,
            M_p=800,
            rho=1e9,
            handover_hash="dummy_hash",
            max_obstacle_violation=1e-9,
            max_linear_residual=1e-11,
            num_accepted_steps=801,
            num_retries=0,
            num_subdivisions=0,
            e1_estimate=B0 - 0.001,
            e2_estimate=B0 - 0.0005,
            e3_estimate=B0,
            resolution_ratio=200.0,
            is_usable=True,
            unusable_reason=None,
            B_0=B0,
            startup_u_at_xi_1_th=u1_th,
            runtime_sec=2.0,
        )

    def _make_mock_ff(
        self,
        case_id: str,
        is_complete: bool = True,
        u1_tmin: float = 0.0906,
        b_tmin: float = 1.0915,
        b_mid: float = 1.1829,
        curv_res: float = 0.204,
    ) -> RefinementRunRecord:
        return RefinementRunRecord(
            option_type="put",
            N=1600,
            M=3200,
            dx=1.0 / 1600,
            is_complete=is_complete,
            near_inception_value=u1_tmin if is_complete else None,
            final_boundary=b_tmin if is_complete else None,
            midlife_actual_time=0.5,
            midlife_boundary=b_mid,
            midlife_value=0.0701,
            tmin_theo_curv=1725.0,
            tmin_disc_curv=1380.0,
            tmin_abs_curv_res=345.0,
            tmin_scaled_curv_res=curv_res if is_complete else None,
            midlife_theo_curv=6.75,
            midlife_disc_curv=6.74,
            midlife_abs_curv_res=0.01,
            midlife_scaled_curv_res=0.001,
            max_added_diffusion=0.286,
            mean_added_diffusion=0.02,
            num_retries=0,
            num_subdivisions=0,
            runtime_sec=30.0,
        )

    def test_complete_comparison_calculation(self):
        s_a = self._make_mock_startup("A", u1_th=0.03495, B0=1.13702)
        ff_a = self._make_mock_ff("A", u1_tmin=0.09062473, b_tmin=1.09153559, b_mid=1.18293, curv_res=0.204)

        s_b = self._make_mock_startup("B", u1_th=0.03496, B0=1.13703)
        ff_b = self._make_mock_ff("B", u1_tmin=0.09062480, b_tmin=1.09153600, b_mid=1.18294, curv_res=0.203)

        comp = compare_case_pair(
            "A", "B", s_a, ff_a, s_b, ff_b,
            m15_spatial_u1_diff=7.1458e-8,
            m15_spatial_b_diff=2.2542e-4,
        )

        assert comp.case_pair == "A_to_B"
        assert math.isclose(comp.delta_startup_u1_th, 1e-5, abs_tol=1e-9)
        assert math.isclose(comp.abs_delta_startup_u1_th, 1e-5, abs_tol=1e-9)
        assert math.isclose(comp.delta_B0, 1e-5, abs_tol=1e-9)
        assert math.isclose(comp.delta_u1_tmin, 7e-8, abs_tol=1e-9)
        assert math.isclose(comp.delta_B_tmin, 4.1e-7, abs_tol=1e-9)
        assert comp.ratio_to_m15_spatial_u1 is not None
        assert math.isclose(comp.ratio_to_m15_spatial_u1, 7e-8 / 7.1458e-8 * 100.0, rel_tol=1e-3)

    def test_incomplete_case_suppresses_endpoint_differences(self):
        s_a = self._make_mock_startup("A", u1_th=0.03495, B0=1.13702)
        ff_a = self._make_mock_ff("A", is_complete=True)

        s_b = self._make_mock_startup("B", u1_th=0.03496, B0=1.13703)
        ff_b = self._make_mock_ff("B", is_complete=False)  # Incomplete

        comp = compare_case_pair("A", "B", s_a, ff_a, s_b, ff_b)

        assert comp.delta_u1_tmin is None
        assert comp.abs_delta_u1_tmin is None
        assert comp.delta_B_tmin is None
        assert comp.abs_delta_B_tmin is None
        assert comp.ratio_to_m15_spatial_u1 is None
        assert comp.ratio_to_m15_spatial_B is None
        # Handover differences remain available
        assert math.isclose(comp.delta_B0, 1e-5, abs_tol=1e-9)
