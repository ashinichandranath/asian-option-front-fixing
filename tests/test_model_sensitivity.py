r"""
Unit and regression tests for Milestone 17: Handover-Time, Cutoff, and Model-Parameter Sensitivity.

Tests cover:
  1. OFAT Configuration specifications:
     - Exactly 11 unique configurations per option.
     - Baseline matches Milestone 16 Case C.
     - Handover variations scale M_p in {3200, 1600, 800} to preserve nominal Delta t / T.
     - Maturity variations scale rho = 4e9 / T to preserve dimensionless penalty strength.
  2. Provenance fingerprinting and sensitivity:
     - Hash changes when any model, grid, or option parameter changes.
  3. Normalized-time matching and interpolation:
     - Exact evaluation at tau = t / T without extrapolation beyond available grid bounds.
  4. Full-precision comparison calculations:
     - Preserves subtle differences (e.g. 7.62e-12) without truncation.
  5. Incomplete run guard:
     - Suppresses endpoint differences while retaining valid startup diagnostics.
"""

import math
import numpy as np
import pytest

from asian_ff.model_sensitivity import (
    SCHEMA_VERSION,
    SensitivityCaseConfig,
    SensitivityComparison,
    SensitivityRunRecord,
    compare_sensitivity_against_baseline,
    compute_config_provenance_hash,
    get_sensitivity_configs,
    interpolate_trajectory_at_normalized_time,
    validate_cached_sensitivity_record,
)


class TestSensitivityConfigurations:
    """Test suite for OFAT configuration builder and scaling laws."""

    def test_configuration_count_and_groups(self):
        configs = get_sensitivity_configs()
        assert len(configs) == 11, f"Expected exactly 11 unique OFAT configurations, got {len(configs)}"

        # Check group distribution: 1 baseline + 2 per factor (5 factors * 2 = 10) = 11
        groups = [c.group for c in configs.values()]
        assert groups.count("baseline") == 1
        assert groups.count("handover") == 2
        assert groups.count("cutoff") == 2
        assert groups.count("interest_rate") == 2
        assert groups.count("volatility") == 2
        assert groups.count("maturity") == 2

    def test_baseline_matches_m16_case_c(self):
        configs = get_sensitivity_configs()
        b = configs["baseline"]
        assert b.r == 0.05
        assert b.sigma == 0.30
        assert b.T == 1.0
        assert b.t_h == 0.90
        assert b.t_min == 0.001
        assert math.isclose(b.dxi, 0.00125)
        assert b.xi_max == 6.0
        assert math.isclose(b.rho, 4.0e9)
        assert b.M_p == 1600
        assert b.N_ff == 1600
        assert b.M_ff == 3200

    def test_handover_nominal_time_step_preservation(self):
        configs = get_sensitivity_configs()
        # Nominal Delta t / T = (1.0 - t_h/T) / M_p
        for cid, expected_th, expected_mp in [
            ("th_0.80", 0.80, 3200),
            ("baseline", 0.90, 1600),
            ("th_0.95", 0.95, 800),
        ]:
            c = configs[cid]
            assert math.isclose(c.t_h, expected_th)
            assert c.M_p == expected_mp
            nominal_dt_over_T = (1.0 - c.t_h / c.T) / c.M_p
            assert math.isclose(nominal_dt_over_T, 6.25e-5, rel_tol=1e-12)

    def test_maturity_penalty_scaling_preservation(self):
        configs = get_sensitivity_configs()
        # rho * T = 4e9 dimensionless penalty strength
        for cid, expected_T, expected_rho in [
            ("T_0.5", 0.5, 8.0e9),
            ("baseline", 1.0, 4.0e9),
            ("T_2.0", 2.0, 2.0e9),
        ]:
            c = configs[cid]
            assert math.isclose(c.T, expected_T)
            assert math.isclose(c.rho, expected_rho)
            dimensionless_strength = c.rho * c.T
            assert math.isclose(dimensionless_strength, 4.0e9, rel_tol=1e-12)

            # Check scaled handover and cutoff
            assert math.isclose(c.t_h, 0.90 * expected_T)
            assert math.isclose(c.t_min, 0.001 * expected_T)


class TestProvenanceFingerprint:
    """Test suite for configuration provenance hashing."""

    def test_provenance_determinism_and_sensitivity(self):
        configs = get_sensitivity_configs()
        base = configs["baseline"]

        hash_put = compute_config_provenance_hash(base, "put")
        hash_call = compute_config_provenance_hash(base, "call")

        # Must be deterministic
        assert hash_put == compute_config_provenance_hash(base, "put")
        # Must distinguish option types
        assert hash_put != hash_call

        # Must detect changes in parameters
        var_r = configs["r_0.10"]
        assert compute_config_provenance_hash(var_r, "put") != hash_put

        var_tmin = configs["tmin_0.0005"]
        assert compute_config_provenance_hash(var_tmin, "put") != hash_put


class TestNormalizedTimeInterpolation:
    """Test suite for interpolate_trajectory_at_normalized_time."""

    def test_exact_interpolation_within_bounds(self):
        # Calendar time from 0.90 down to 0.001 with T = 1.0
        t_grid = np.linspace(0.90, 0.001, 1000)
        # Linear trajectory: v(t) = 2.0 * t
        v_grid = 2.0 * t_grid

        # Midlife tau = 0.50 => t = 0.50 => v = 1.0
        v_mid = interpolate_trajectory_at_normalized_time(t_grid, v_grid, T=1.0, tau_target=0.50)
        assert v_mid is not None
        assert math.isclose(v_mid, 1.0, abs_tol=1e-6)

        # Cutoff shared tau = 0.002 => t = 0.002 => v = 0.004
        v_002 = interpolate_trajectory_at_normalized_time(t_grid, v_grid, T=1.0, tau_target=0.002)
        assert v_002 is not None
        assert math.isclose(v_002, 0.004, abs_tol=1e-6)

    def test_scaled_maturity_interpolation(self):
        # T = 2.0, t_grid from 1.80 down to 0.002
        T = 2.0
        t_grid = np.linspace(1.80, 0.002, 1000)
        v_grid = t_grid / T  # exactly tau

        v_mid = interpolate_trajectory_at_normalized_time(t_grid, v_grid, T=T, tau_target=0.50)
        assert v_mid is not None
        assert math.isclose(v_mid, 0.50, abs_tol=1e-6)

    def test_extrapolation_suppression(self):
        # t_grid stops at 0.002. Asking for tau = 0.0005 (t = 0.0005) must return None
        t_grid = np.linspace(0.90, 0.002, 500)
        v_grid = np.ones_like(t_grid)

        v_out = interpolate_trajectory_at_normalized_time(t_grid, v_grid, T=1.0, tau_target=0.0005)
        assert v_out is None, "Expected None when target lies outside grid range (no extrapolation)"


class TestSensitivityComparison:
    """Test suite for compare_sensitivity_against_baseline."""

    def _make_dummy_record(
        self,
        config_id: str,
        group: str,
        param_value: float,
        is_complete: bool = True,
        u1_th: float = 0.0388118370167232,
        b0: float = 0.85267901,
        u1_tmin: float = 0.10658822,
        b_tmin: float = 0.89283740,
        u1_002: float = 0.10645000,
        b_002: float = 0.89290000,
    ) -> SensitivityRunRecord:
        return SensitivityRunRecord(
            config_id=config_id,
            group=group,
            param_name=group,
            param_value=param_value,
            option_type="call",
            r=0.05,
            sigma=0.30,
            T=1.0,
            t_h=0.90,
            t_min=0.001,
            dxi=0.00125,
            xi_max=6.0,
            rho=4e9,
            M_p=1600,
            N_ff=1600,
            M_ff=3200,
            provenance_hash="dummy_hash",
            handover_hash="dummy_handover",
            max_obstacle_violation=2.78e-10,
            max_raw_nonlinear_residual=8.3e-11,
            max_normalized_nonlinear_residual=0.415,
            num_accepted_intervals=1600,
            num_stored_time_nodes=1601,
            num_retries=0,
            num_subdivisions=0,
            e1_estimate=0.8525,
            e2_estimate=0.852501,
            e3_estimate=b0,
            resolution_ratio=1040.7,
            is_usable=True,
            unusable_reason=None,
            B_0=b0,
            startup_u1_th=u1_th,
            startup_runtime_sec=3.0,
            transfer_valid=True,
            transfer_method="cubic_spline",
            transfer_curvature_res=0.0,
            is_complete=is_complete,
            failure_reason=None if is_complete else "Trial step rejected",
            ff_runtime_sec=20.0,
            u1_tmin=u1_tmin if is_complete else None,
            B_tmin=b_tmin if is_complete else None,
            t_midlife=0.5,
            B_midlife=0.8160 if is_complete else None,
            u1_midlife=0.0840 if is_complete else None,
            u1_at_tau_002=u1_002 if is_complete else None,
            B_at_tau_002=b_002 if is_complete else None,
            u1_at_tau_050=0.0840 if is_complete else None,
            B_at_tau_050=0.8160 if is_complete else None,
            tmin_theo_curv=1.7e3 if is_complete else None,
            tmin_disc_curv=1.3e3 if is_complete else None,
            tmin_scaled_curv_res=0.287 if is_complete else None,
            max_added_diffusion=0.0617 if is_complete else None,
        )

    def test_full_precision_comparison(self):
        base = self._make_dummy_record("baseline", "baseline", 1.0, u1_th=0.03881183701672318)
        # Shift u1_th by exactly +7.61768e-12
        var = self._make_dummy_record("var", "volatility", 0.35, u1_th=0.03881183702434086)

        comp = compare_sensitivity_against_baseline(base, var, m15_spatial_u1=1.0422e-8, m15_spatial_B=3.1908e-4)

        assert comp.delta_startup_u1_th is not None
        assert math.isclose(comp.delta_startup_u1_th, 7.61768e-12, rel_tol=1e-4)

    def test_incomplete_run_suppresses_endpoint_differences(self):
        base = self._make_dummy_record("baseline", "baseline", 1.0, is_complete=True)
        var_fail = self._make_dummy_record("failed_var", "handover", 0.80, is_complete=False)

        comp = compare_sensitivity_against_baseline(base, var_fail, m15_spatial_u1=1.0422e-8, m15_spatial_B=3.1908e-4)

        # Startup diagnostics must remain available
        assert comp.delta_startup_u1_th is not None
        assert comp.delta_B0 is not None

        # Solution endpoint differences must be suppressed to None
        assert comp.delta_u1_tmin_own is None
        assert comp.delta_B_tmin_own is None
        assert comp.delta_u1_tau_002 is None
        assert comp.delta_B_tau_002 is None
        assert comp.delta_u1_tau_050 is None
        assert comp.delta_B_tau_050 is None
        assert comp.ratio_to_m15_spatial_u1 is None
        assert "Comparison suppressed" in comp.notes


class TestCacheValidation:
    """Test suite for cache schema validation, configuration matching, and anti-substitution safeguards."""

    @pytest.fixture
    def baseline_cfg(self) -> SensitivityCaseConfig:
        return get_sensitivity_configs()["baseline"]

    @pytest.fixture
    def valid_baseline_dict(self, baseline_cfg: SensitivityCaseConfig) -> dict:
        prov = compute_config_provenance_hash(baseline_cfg, "put")
        return {
            "config_id": "baseline",
            "group": "baseline",
            "param_name": "baseline",
            "param_value": 1.0,
            "option_type": "put",
            "r": 0.05,
            "sigma": 0.30,
            "T": 1.0,
            "t_h": 0.90,
            "t_min": 0.001,
            "dxi": 0.00125,
            "xi_max": 6.0,
            "rho": 4.0e9,
            "M_p": 1600,
            "N_ff": 1600,
            "M_ff": 3200,
            "provenance_hash": prov,
            "handover_hash": "dummy_handover_hash",
            "max_obstacle_violation": 1e-10,
            "max_raw_nonlinear_residual": 1e-11,
            "max_normalized_nonlinear_residual": 0.1,
            "num_accepted_intervals": 1600,
            "num_stored_time_nodes": 1601,
            "num_retries": 0,
            "num_subdivisions": 0,
            "e1_estimate": 1.11,
            "e2_estimate": 1.11,
            "e3_estimate": 1.1115,
            "resolution_ratio": 250.0,
            "is_usable": True,
            "unusable_reason": None,
            "B_0": 1.1115,
            "startup_u1_th": 0.03495,
            "startup_runtime_sec": 2.0,
            "transfer_valid": True,
            "transfer_method": "cubic_spline",
            "transfer_curvature_res": 0.05,
            "is_complete": True,
            "failure_reason": None,
            "ff_runtime_sec": 20.0,
            "u1_tmin": 0.0906253,
            "B_tmin": 1.0906,
            "t_midlife": 0.5,
            "B_midlife": 1.15,
            "u1_midlife": 0.0701,
            "u1_at_tau_002": 0.0906254,  # distinct from u1_tmin
            "B_at_tau_002": 1.09065,     # distinct from B_tmin
            "u1_at_tau_050": 0.07012,
            "B_at_tau_050": 1.1501,
            "tmin_theo_curv": 100.0,
            "tmin_disc_curv": 99.0,
            "tmin_scaled_curv_res": 0.01,
            "max_added_diffusion": 0.0,
            "ff_retries": 0,
            "ff_subdivisions": 0,
        }

    def test_cache_validation_accepts_valid_record(self, baseline_cfg, valid_baseline_dict):
        assert validate_cached_sensitivity_record(valid_baseline_dict, baseline_cfg, "put") is True

    def test_cache_validation_rejects_changed_interest_rate(self, baseline_cfg, valid_baseline_dict):
        # Change interest rate r from 0.05 to 0.06
        tampered = dict(valid_baseline_dict)
        tampered["r"] = 0.06
        with pytest.raises(ValueError, match="Interest rate mismatch"):
            validate_cached_sensitivity_record(tampered, baseline_cfg, "put")

    def test_cache_validation_rejects_endpoint_substitution(self, baseline_cfg, valid_baseline_dict):
        # Substitute endpoint u1_tmin for requested time u1_at_tau_002
        tampered = dict(valid_baseline_dict)
        tampered["u1_at_tau_002"] = tampered["u1_tmin"]
        with pytest.raises(ValueError, match="Endpoint substitution rejected"):
            validate_cached_sensitivity_record(tampered, baseline_cfg, "put")

    def test_cache_validation_rejects_provenance_mismatch(self, baseline_cfg, valid_baseline_dict):
        # Tamper provenance hash
        tampered = dict(valid_baseline_dict)
        tampered["provenance_hash"] = "incorrect_sha256_hash"
        with pytest.raises(ValueError, match="Provenance hash mismatch"):
            validate_cached_sensitivity_record(tampered, baseline_cfg, "put")

    def test_cache_validation_rejects_option_type_mismatch(self, baseline_cfg, valid_baseline_dict):
        with pytest.raises(ValueError, match="Option type mismatch"):
            validate_cached_sensitivity_record(valid_baseline_dict, baseline_cfg, "call")

