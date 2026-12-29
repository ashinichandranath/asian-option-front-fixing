"""
Independent Simulation Validation Engine for Floating-Strike Asian Options (Milestone 18).

Provides rigorous, independent Monte Carlo simulation validation for European and American
floating-strike arithmetic Asian puts and calls, implementing the mathematical specifications
from Methodology Section 9.2, 9.3, and 9.4.

Features:
  1. European Simulation Validation with Analytical Geometric Control Variates (Margrabe formula):
     - Exact GBM path simulation under the risk-neutral measure Q.
     - Discrete arithmetic average via trapezoidal quadrature on [t_0, T] with initial integral I(t_0) = t_0 * A(t_0).
     - Analytical expectation for matching weighted discrete geometric average via the Margrabe exchange option formula.
     - Independent pilot run of 10,000 paths for optimal control coefficient beta estimation.
     - Mandatory formula check: plain Monte Carlo of control variate must agree with analytical E[Y] within 95% CI.
     - High-precision pricing on 100,000 paths with variance reduction, standard error, and 95% CI.
  2. European Fixed-Grid PDE Benchmark:
     - Solves the European floating-strike similarity PDE on a fixed xi-grid using midpoint Crank-Nicolson
       and Rannacher start-up (first two steps implicit Euler).
     - European asymptotic boundary conditions at xi_max:
       * Put: u(xi_max, t) = alpha(t)*xi_max + beta(t) - exp(-r(T-t))
       * Call: u(xi_max, t) = 0
  3. Out-of-Sample Longstaff-Schwartz (LSM) Bermudan Prising (V5):
     - 50,000 training paths; 100,000 independent pricing paths.
     - Exercise-date counts m in {50, 100, 200} nested in 2000-step monitoring grid.
     - In-the-money backward regression on polynomials in xi = A/S up to degree 4 with SVD conditioning.
     - Frozen policy evaluated on independent paths to guarantee the theoretical lower-bound property.
  4. Computed-Boundary Exercise Policy Evaluation (V6):
     - Evaluates early exercise using the validated PDE boundary B(t) linearly interpolated at exercise dates.
     - Safeguard: Never extrapolates missing boundary segments silently. If exercise dates lack validated
       boundary estimates, early exercise is skipped at those dates and labeled explicitly.
  5. Section 9.3 Acceptance Criteria Evaluation:
     - Separates sampling uncertainty, averaging-discretization changes (n), and exercise-date sensitivity (m).
     - Evaluates Criterion 2 (European consistency) and Criterion 3 (American lower bound bounds).
"""

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.special

from .linalg import solve_tridiagonal
from .operators import build_similarity_spatial_operator
from .options import CallSpec, OptionSpec, PutSpec


@dataclass(frozen=True)
class GeometricControlVariateMoments:
    """Exact moments and analytical expectation of the discrete geometric average control variate."""

    m_G: float
    v_G: float
    m_S: float
    v_S: float
    c_GS: float
    s2: float
    s: float
    E_G: float
    E_ST: float
    E_Y: float  # Analytical expectation of discounted control payoff: exp(-r(T-t0)) * E[ (G - S_T)^+ ] or call


@dataclass(frozen=True)
class SimulationPilotResult:
    """Outcome of the independent pilot estimation for the geometric control variate."""

    beta: float
    cov_XY: float
    var_Y: float
    E_Y_analytical: float
    E_Y_mc: float
    se_Y_mc: float
    formula_check_passed: bool
    z_stat: float
    num_paths: int = 10000
    seed: int = 12345
    r: float = 0.05
    sigma: float = 0.30
    T: float = 1.0
    t0: float = 0.001


@dataclass(frozen=True)
class EuropeanSimulationResult:
    """Results from European Monte Carlo pricing with geometric control variate."""

    option_type: str
    n_steps: int
    num_paths: int
    price_plain: float
    se_plain: float
    ci95_plain: Tuple[float, float]
    price_cv: float
    se_cv: float
    ci95_cv: Tuple[float, float]
    variance_reduction: float
    beta_used: float
    runtime_sec: float
    # Serialized pilot statistics (mandatory evidence; never defaulted to True or zero)
    formula_check_passed: Optional[bool] = None
    formula_check_z: Optional[float] = None
    pilot_mean: Optional[float] = None
    pilot_expected: Optional[float] = None
    pilot_se: Optional[float] = None
    pilot_paths: Optional[int] = None
    pilot_seed: Optional[int] = None


@dataclass(frozen=True)
class EuropeanPDEResult:
    """Outcome of European fixed-grid PDE solve."""

    option_type: str
    price_pde: float
    xi_max: float
    dxi: float
    M_time: int
    t_min: float
    runtime_sec: float


@dataclass(frozen=True)
class LSMTrainingResult:
    """Frozen policy parameters from Longstaff-Schwartz training."""

    option_type: str
    num_train_paths: int
    m_exercise_dates: int
    exercise_times: np.ndarray
    poly_degree: int
    # List of regression coefficient vectors of shape (degree + 1,) for dates k = 0 .. m-2
    regression_coefficients: List[Optional[np.ndarray]]
    training_runtime_sec: float
    r: float
    sigma: float
    T: float
    t0: float = 0.001


@dataclass(frozen=True)
class AmericanSimulationResult:
    """Results from out-of-sample simulation evaluation of an American exercise policy."""

    option_type: str
    method: str  # "LSM" or "ComputedBoundary"
    m_exercise_dates: int
    num_pricing_paths: int
    price: float
    se: float
    ci95: Tuple[float, float]
    early_exercise_fraction: float
    policy_restricted: bool
    policy_restriction_reason: Optional[str]
    runtime_sec: float


@dataclass(frozen=True)
class AcceptanceCriteriaResult:
    """Evaluation of Section 9.3 Acceptance Criteria and observed diagnostics."""

    option_type: str
    # Criterion 2: European consistency
    crit2_pde_price: float
    crit2_mc_price: float
    crit2_diff: float
    crit2_se: float
    crit2_averaging_change: float
    crit2_spatial_refine_diff: float
    crit2_domain_diff: float
    crit2_diagnostic_threshold: float
    crit2_passed: bool
    crit2_assessment: str

    # Criterion 3: American lower bound checks
    crit3_pde_price: float
    crit3_lsm_price: float
    crit3_lsm_se: float
    crit3_lsm_gap: float
    crit3_lsm_passed: bool
    crit3_lsm_assessment: str

    crit3_bnd_price: float
    crit3_bnd_se: float
    crit3_bnd_gap: float
    crit3_bnd_passed: bool
    crit3_bnd_assessment: str


def compute_trapezoidal_weights(s_grid: np.ndarray) -> np.ndarray:
    """
    Compute trapezoidal quadrature weights for an arbitrary non-decreasing monitoring grid.

    Grid: s_0 < s_1 < ... < s_n.
    Weights satisfy sum(omega) = s_n - s_0.
    """
    n = len(s_grid) - 1
    if n < 1:
        raise ValueError("Monitoring grid must contain at least two points.")
    weights = np.empty(n + 1, dtype=np.float64)
    dt = np.diff(s_grid)
    weights[0] = 0.5 * dt[0]
    weights[n] = 0.5 * dt[-1]
    if n > 1:
        weights[1:n] = 0.5 * (dt[:-1] + dt[1:])
    return weights


def compute_geometric_control_variate_moments(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    s_grid: np.ndarray,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
) -> GeometricControlVariateMoments:
    """
    Compute exact joint moments of (ln G, ln S_T) and the Margrabe exchange option formula
    expectation for the discrete geometric average control variate (Methodology Section 9.2).
    """
    opt = spec.option_type.lower()
    weights = compute_trapezoidal_weights(s_grid)
    a = s_grid - t0
    mu = r - 0.5 * sigma * sigma
    T_eff = T - t0

    # 1. Moments of ln G and ln S_T
    m_G = (t0 / T) * math.log(A0) + (1.0 / T) * np.sum(weights * (math.log(S0) + mu * a))
    
    # 2. Covariance matrix elements
    # Double sum v_G = (sigma^2 / T^2) * sum_{j,k} omega_j omega_k min(a_j, a_k)
    min_a = np.minimum.outer(a, a)
    v_G = float((sigma * sigma / (T * T)) * np.sum(np.outer(weights, weights) * min_a))

    m_S = math.log(S0) + mu * T_eff
    v_S = float(sigma * sigma * T_eff)
    c_GS = float((sigma * sigma / T) * np.sum(weights * a))

    s2 = max(v_G + v_S - 2.0 * c_GS, 1e-16)
    s = math.sqrt(s2)

    E_G = float(math.exp(m_G + 0.5 * v_G))
    E_ST = float(S0 * math.exp(r * T_eff))
    D = math.exp(-r * T_eff)

    # 3. Margrabe exchange option formula (1978)
    d = (math.log(E_G / E_ST) + 0.5 * s2) / s
    d_prime = -d + s

    def Phi(x: float) -> float:
        return 0.5 * (1.0 + scipy.special.erf(x / math.sqrt(2.0)))

    if opt == "put":
        # Y_p = exp(-r(T-t0)) * (G - S_T)^+
        E_Y = D * (E_G * Phi(d) - E_ST * Phi(d - s))
    elif opt == "call":
        # Y_c = exp(-r(T-t0)) * (S_T - G)^+
        E_Y = D * (E_ST * Phi(d_prime) - E_G * Phi(d_prime - s))
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    return GeometricControlVariateMoments(
        m_G=m_G,
        v_G=v_G,
        m_S=m_S,
        v_S=v_S,
        c_GS=c_GS,
        s2=s2,
        s=s,
        E_G=E_G,
        E_ST=E_ST,
        E_Y=float(E_Y),
    )


def simulate_gbm_monitoring_paths(
    r: float,
    sigma: float,
    s_grid: np.ndarray,
    num_paths: int,
    rng: np.random.Generator,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    record_indices: Optional[np.ndarray] = None,
    chunk_size: int = 25000,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate exact geometric Brownian motion paths at monitoring dates s_grid.

    Computes running arithmetic average A(t) via trapezoidal quadrature:
      A(t) = [t0 * A0 + int_{t0}^t S(s) ds] / t
    And terminal discrete geometric average ln(G).

    Returns:
      (S_recorded, A_recorded, log_G_T, S_T, A_T)
    """
    n = len(s_grid) - 1
    T = float(s_grid[-1])
    dt = np.diff(s_grid)
    weights = compute_trapezoidal_weights(s_grid)
    mu = r - 0.5 * sigma * sigma

    record = record_indices is not None
    m_rec = len(record_indices) if record else 0

    S_rec = np.empty((num_paths, m_rec), dtype=np.float64) if record else None
    A_rec = np.empty((num_paths, m_rec), dtype=np.float64) if record else None
    log_G_all = np.empty(num_paths, dtype=np.float64)
    S_T_all = np.empty(num_paths, dtype=np.float64)
    A_T_all = np.empty(num_paths, dtype=np.float64)

    # Process in memory-efficient chunks
    num_chunks = int(math.ceil(num_paths / chunk_size))
    for c_idx in range(num_chunks):
        p_start = c_idx * chunk_size
        p_end = min(p_start + chunk_size, num_paths)
        chunk_n = p_end - p_start

        # Standard normal increments
        z = rng.standard_normal((chunk_n, n))
        log_inc = mu * dt + sigma * np.sqrt(dt) * z

        # Spot paths
        log_S = np.empty((chunk_n, n + 1), dtype=np.float64)
        log_S[:, 0] = math.log(S0)
        np.cumsum(log_inc, axis=1, out=log_S[:, 1:])
        log_S[:, 1:] += math.log(S0)
        S_chunk = np.exp(log_S)

        # Trapezoidal integral accumulation
        trapz_inc = 0.5 * dt * (S_chunk[:, :-1] + S_chunk[:, 1:])
        I_chunk = np.empty((chunk_n, n + 1), dtype=np.float64)
        I_chunk[:, 0] = t0 * A0
        np.cumsum(trapz_inc, axis=1, out=I_chunk[:, 1:])
        I_chunk[:, 1:] += t0 * A0

        A_chunk = I_chunk / s_grid

        # Terminal quantities
        log_G_all[p_start:p_end] = ((t0 / T) * math.log(A0) + (1.0 / T) * np.sum(weights * log_S, axis=1))
        S_T_all[p_start:p_end] = S_chunk[:, -1]
        A_T_all[p_start:p_end] = A_chunk[:, -1]

        if record:
            S_rec[p_start:p_end, :] = S_chunk[:, record_indices]
            A_rec[p_start:p_end, :] = A_chunk[:, record_indices]

    return S_rec, A_rec, log_G_all, S_T_all, A_T_all


def run_pilot_estimation(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    s_grid: np.ndarray,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    num_pilot_paths: int = 10000,
    seed: int = 12345,
) -> SimulationPilotResult:
    """
    Execute independent pilot run of 10,000 paths to estimate the optimal control coefficient beta
    and perform the mandatory analytical formula check on E[Y] (Methodology Section 9.2).
    """
    opt = spec.option_type.lower()
    moments = compute_geometric_control_variate_moments(spec, r, sigma, T, s_grid, t0=t0, S0=S0, A0=A0)
    E_Y_ana = moments.E_Y

    rng = np.random.default_rng(seed)
    _, _, log_G, S_T, A_T = simulate_gbm_monitoring_paths(
        r=r,
        sigma=sigma,
        s_grid=s_grid,
        num_paths=num_pilot_paths,
        rng=rng,
        t0=t0,
        S0=S0,
        A0=A0,
        record_indices=None,
    )

    G = np.exp(log_G)
    D = math.exp(-r * (T - t0))

    if opt == "put":
        X = D * np.maximum(A_T - S_T, 0.0)
        Y = D * np.maximum(G - S_T, 0.0)
    elif opt == "call":
        X = D * np.maximum(S_T - A_T, 0.0)
        Y = D * np.maximum(S_T - G, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    cov_mat = np.cov(X, Y, ddof=1)
    cov_XY = float(cov_mat[0, 1])
    var_Y = float(cov_mat[1, 1])
    beta = float(cov_XY / var_Y) if var_Y > 1e-16 else 1.0

    mean_Y = float(np.mean(Y))
    se_Y = float(np.std(Y, ddof=1) / math.sqrt(num_pilot_paths))
    diff = mean_Y - E_Y_ana
    z_stat = float(diff / se_Y) if se_Y > 1e-16 else 0.0

    # Formula check: MC of Y must agree with E[Y] within 95% CI (1.96 standard errors)
    formula_check_passed = bool(abs(z_stat) <= 1.96)

    return SimulationPilotResult(
        beta=beta,
        cov_XY=cov_XY,
        var_Y=var_Y,
        E_Y_analytical=E_Y_ana,
        E_Y_mc=mean_Y,
        se_Y_mc=se_Y,
        formula_check_passed=formula_check_passed,
        z_stat=z_stat,
        num_paths=num_pilot_paths,
        seed=seed,
        r=r,
        sigma=sigma,
        T=T,
        t0=t0,
    )


def run_european_monte_carlo(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    s_grid: np.ndarray,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    num_pricing_paths: int = 100000,
    pilot_result: Optional[SimulationPilotResult] = None,
    seed: int = 54321,
) -> EuropeanSimulationResult:
    """
    Run European floating-strike Asian option Monte Carlo pricing on 100,000 paths
    using the matching weighted geometric-average control variate.
    """
    t_start = time.time()
    opt = spec.option_type.lower()
    moments = compute_geometric_control_variate_moments(spec, r, sigma, T, s_grid, t0=t0, S0=S0, A0=A0)

    if pilot_result is None:
        pilot_result = run_pilot_estimation(spec, r, sigma, T, s_grid, t0=t0, S0=S0, A0=A0, seed=seed)

    if not pilot_result.formula_check_passed:
        print(f"  [WARNING] Pilot control variate formula check |z| = {abs(pilot_result.z_stat):.2f} > 1.96")

    beta = pilot_result.beta

    rng = np.random.default_rng(seed + 1000)
    _, _, log_G, S_T, A_T = simulate_gbm_monitoring_paths(
        r=r,
        sigma=sigma,
        s_grid=s_grid,
        num_paths=num_pricing_paths,
        rng=rng,
        t0=t0,
        S0=S0,
        A0=A0,
        record_indices=None,
    )

    G = np.exp(log_G)
    D = math.exp(-r * (T - t0))

    if opt == "put":
        X = D * np.maximum(A_T - S_T, 0.0)
        Y = D * np.maximum(G - S_T, 0.0)
    elif opt == "call":
        X = D * np.maximum(S_T - A_T, 0.0)
        Y = D * np.maximum(S_T - G, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    X_cv = X - beta * (Y - moments.E_Y)

    # Plain MC statistics
    price_plain = float(np.mean(X))
    se_plain = float(np.std(X, ddof=1) / math.sqrt(num_pricing_paths))
    ci95_plain = (price_plain - 1.96 * se_plain, price_plain + 1.96 * se_plain)

    # Control variate MC statistics
    price_cv = float(np.mean(X_cv))
    se_cv = float(np.std(X_cv, ddof=1) / math.sqrt(num_pricing_paths))
    ci95_cv = (price_cv - 1.96 * se_cv, price_cv + 1.96 * se_cv)

    var_plain = float(np.var(X, ddof=1))
    var_cv = float(np.var(X_cv, ddof=1))
    var_red = float(1.0 - var_cv / var_plain) if var_plain > 1e-16 else 0.0

    runtime = time.time() - t_start

    fc_passed = pilot_result.formula_check_passed if pilot_result is not None else None
    fc_z = pilot_result.z_stat if pilot_result is not None else None
    p_mean = pilot_result.E_Y_mc if pilot_result is not None else None
    p_exp = pilot_result.E_Y_analytical if pilot_result is not None else None
    p_se = pilot_result.se_Y_mc if pilot_result is not None else None
    p_paths = pilot_result.num_paths if pilot_result is not None else None
    p_seed = pilot_result.seed if pilot_result is not None else None

    return EuropeanSimulationResult(
        option_type=opt,
        n_steps=len(s_grid) - 1,
        num_paths=num_pricing_paths,
        price_plain=price_plain,
        se_plain=se_plain,
        ci95_plain=ci95_plain,
        price_cv=price_cv,
        se_cv=se_cv,
        ci95_cv=ci95_cv,
        variance_reduction=var_red,
        beta_used=beta,
        runtime_sec=runtime,
        formula_check_passed=fc_passed,
        formula_check_z=fc_z,
        pilot_mean=p_mean,
        pilot_expected=p_exp,
        pilot_se=p_se,
        pilot_paths=p_paths,
        pilot_seed=p_seed,
    )


def solve_european_fixed_grid_pde(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    t_min: float = 0.001,
    xi_max: float = 6.0,
    dxi: float = 0.0025,
    M_time: int = 800,
) -> EuropeanPDEResult:
    """
    Solve European floating-strike Asian option PDE on fixed xi-grid using midpoint Crank-Nicolson
    with Rannacher start-up and exact asymptotic boundary conditions at xi_max.
    """
    t_start = time.time()
    opt = spec.option_type.lower()
    N_xi = int(round(xi_max / dxi))
    xi_grid = np.linspace(0.0, xi_max, N_xi + 1)
    idx_1 = int(round(1.0 / dxi))

    # Quadratic time grid marching backward from T to t_min
    j_arr = np.arange(M_time + 1)
    t_grid = t_min + (T - t_min) * (j_arr / M_time) ** 2

    # Payoff at T
    if opt == "put":
        u = np.maximum(xi_grid - 1.0, 0.0)
    elif opt == "call":
        u = np.maximum(1.0 - xi_grid, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    N = N_xi

    for j in range(M_time, 0, -1):
        t_curr = float(t_grid[j])
        t_next = float(t_grid[j - 1])
        dt = float(t_curr - t_next)

        # Rannacher startup: first two full intervals use implicit Euler (theta = 1.0)
        is_euler = bool(j >= M_time - 1)
        theta = 1.0 if is_euler else 0.5
        t_star = t_next if is_euler else 0.5 * (t_curr + t_next)

        # Boundary values at xi_max
        if opt == "put":
            # Asymptotic European put boundary condition:
            # For large xi, u(xi, t) ~ alpha(t)*xi + beta(t) - 1.0
            tau_curr = T - t_curr
            tau_next = T - t_next
            if r > 0.0:
                alpha_c = (t_curr / T) * math.exp(-r * tau_curr)
                beta_c = (1.0 - math.exp(-r * tau_curr)) / (r * T)
                g_curr = alpha_c * xi_max + beta_c - 1.0

                alpha_n = (t_next / T) * math.exp(-r * tau_next)
                beta_n = (1.0 - math.exp(-r * tau_next)) / (r * T)
                g_next = alpha_n * xi_max + beta_n - 1.0
            else:
                alpha_c = t_curr / T
                beta_c = (T - t_curr) / T
                g_curr = alpha_c * xi_max + beta_c - 1.0

                alpha_n = t_next / T
                beta_n = (T - t_next) / T
                g_next = alpha_n * xi_max + beta_n - 1.0
        else:
            # Call far-field truncation
            g_curr = 0.0
            g_next = 0.0

        L_op = build_similarity_spatial_operator(
            xi_grid=xi_grid,
            t=t_star,
            sigma=sigma,
            r=r,
            scheme="hybrid",
        )

        A_main = 1.0 - theta * dt * L_op.main[:N]
        A_lower = -theta * dt * L_op.lower[: N - 1]
        A_upper = -theta * dt * L_op.upper[: N - 1]

        c = np.zeros(N, dtype=np.float64)
        c[0] = (1.0 + (1.0 - theta) * dt * L_op.main[0]) * u[0] + (
            (1.0 - theta) * dt * L_op.upper[0]
        ) * u[1]
        if N > 2:
            c[1 : N - 1] = (
                ((1.0 - theta) * dt * L_op.lower[: N - 2]) * u[: N - 2]
                + (1.0 + (1.0 - theta) * dt * L_op.main[1 : N - 1]) * u[1 : N - 1]
                + ((1.0 - theta) * dt * L_op.upper[1 : N - 1]) * u[2:N]
            )
        c[N - 1] = (
            ((1.0 - theta) * dt * L_op.lower[N - 2]) * u[N - 2]
            + (1.0 + (1.0 - theta) * dt * L_op.main[N - 1]) * u[N - 1]
            + ((1.0 - theta) * dt * L_op.upper[N - 1]) * g_curr
        )

        b_coupling = theta * dt * L_op.upper[N - 1] * g_next
        rhs = c
        rhs[N - 1] += b_coupling

        u_new = solve_tridiagonal(A_lower, A_main, A_upper, rhs)
        u[:N] = u_new
        u[N] = g_next

    price_pde = float(u[idx_1])
    runtime = time.time() - t_start

    return EuropeanPDEResult(
        option_type=opt,
        price_pde=price_pde,
        xi_max=xi_max,
        dxi=dxi,
        M_time=M_time,
        t_min=t_min,
        runtime_sec=runtime,
    )


def train_longstaff_schwartz(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    s_grid: np.ndarray,
    m_exercise_dates: int,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    num_train_paths: int = 50000,
    poly_degree: int = 4,
    seed: int = 10101,
) -> LSMTrainingResult:
    """
    Train Longstaff-Schwartz Bermudan exercise policy on 50,000 paths using degree-4 polynomials
    in xi = A/S on in-the-money paths with SVD numerical conditioning safeguards.
    """
    t_start = time.time()
    opt = spec.option_type.lower()
    n = len(s_grid) - 1

    stride = n // m_exercise_dates
    ex_idx = np.arange(stride, n + 1, stride)
    if len(ex_idx) != m_exercise_dates:
        ex_idx = np.linspace(stride, n, m_exercise_dates, dtype=int)
    ex_times = s_grid[ex_idx]

    rng = np.random.default_rng(seed)
    S_rec, A_rec, _, _, _ = simulate_gbm_monitoring_paths(
        r=r,
        sigma=sigma,
        s_grid=s_grid,
        num_paths=num_train_paths,
        rng=rng,
        t0=t0,
        S0=S0,
        A0=A0,
        record_indices=ex_idx,
    )

    xi = A_rec / S_rec
    if opt == "put":
        payoff = np.maximum(xi - 1.0, 0.0)
    elif opt == "call":
        payoff = np.maximum(1.0 - xi, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    # Backward pass over exercise dates m-1 down to 0
    tau_ex = np.full(num_train_paths, T, dtype=np.float64)
    cf = S_rec[:, -1] * payoff[:, -1]
    coefs_list: List[Optional[np.ndarray]] = []

    for k in range(m_exercise_dates - 2, -1, -1):
        t_k = float(ex_times[k])
        xi_k = xi[:, k]
        itm = payoff[:, k] > 1e-12

        if np.sum(itm) >= (poly_degree + 5):
            xi_itm = xi_k[itm]
            disc = np.exp(-r * (tau_ex[itm] - t_k))
            Y = disc * cf[itm] / S_rec[itm, k]

            # Construct polynomial design matrix
            X_mat = np.column_stack([xi_itm ** p for p in range(poly_degree + 1)])
            beta, _, _, _ = np.linalg.lstsq(X_mat, Y, rcond=1e-12)

            C_hat = X_mat @ beta
            ex_now = payoff[itm, k] >= C_hat

            itm_indices = np.where(itm)[0]
            exercised_indices = itm_indices[ex_now]

            cf[exercised_indices] = S_rec[exercised_indices, k] * payoff[exercised_indices, k]
            tau_ex[exercised_indices] = t_k
            coefs_list.append(beta)
        else:
            coefs_list.append(None)

    coefs_list.reverse()
    runtime = time.time() - t_start

    return LSMTrainingResult(
        option_type=opt,
        num_train_paths=num_train_paths,
        m_exercise_dates=m_exercise_dates,
        exercise_times=ex_times,
        poly_degree=poly_degree,
        regression_coefficients=coefs_list,
        training_runtime_sec=runtime,
        r=r,
        sigma=sigma,
        T=T,
        t0=t0,
    )


def evaluate_longstaff_schwartz(
    spec: OptionSpec,
    r: float,
    sigma: float,
    training_result: LSMTrainingResult,
    s_grid: np.ndarray,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    num_pricing_paths: int = 100000,
    seed: int = 20202,
) -> AmericanSimulationResult:
    """
    Evaluate frozen Longstaff-Schwartz exercise policy on 100,000 independent pricing paths.
    Validates complete model parameters against the trained policy without silent fallbacks.
    """
    t_start = time.time()
    opt = spec.option_type.lower()
    if opt != training_result.option_type.lower():
        raise ValueError(
            f"Option type mismatch: evaluator given '{opt}', but policy was trained on '{training_result.option_type}'"
        )
    if not math.isclose(r, training_result.r, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"Interest rate mismatch: evaluator given r={r}, but policy was trained with r={training_result.r}"
        )
    if not math.isclose(sigma, training_result.sigma, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"Volatility mismatch: evaluator given sigma={sigma}, but policy was trained with sigma={training_result.sigma}"
        )
    T = float(s_grid[-1])
    if not math.isclose(T, training_result.T, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"Maturity mismatch: s_grid ends at {T}, but policy was trained with T={training_result.T}"
        )
    if not math.isclose(t0, training_result.t0, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"Valuation time mismatch: evaluator given t0={t0}, but policy was trained with t0={training_result.t0}"
        )
    s_start = float(s_grid[0])
    if not math.isclose(s_start, t0, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(
            f"Monitoring grid start mismatch: s_grid begins at {s_start}, but t0={t0}"
        )

    n = len(s_grid) - 1
    m = training_result.m_exercise_dates
    stride = n // m
    ex_idx = np.arange(stride, n + 1, stride)
    if len(ex_idx) != m:
        ex_idx = np.linspace(stride, n, m, dtype=int)
    ex_times = s_grid[ex_idx]

    if len(ex_times) != len(training_result.exercise_times) or not np.allclose(
        ex_times, training_result.exercise_times, rtol=1e-7, atol=1e-9
    ):
        raise ValueError(
            "Exercise calendar mismatch: evaluation exercise times do not match the dates used during training."
        )

    rng = np.random.default_rng(seed)
    S_rec, A_rec, _, _, _ = simulate_gbm_monitoring_paths(
        r=r,
        sigma=sigma,
        s_grid=s_grid,
        num_paths=num_pricing_paths,
        rng=rng,
        t0=t0,
        S0=S0,
        A0=A0,
        record_indices=ex_idx,
    )

    xi = A_rec / S_rec
    if opt == "put":
        payoff = np.maximum(xi - 1.0, 0.0)
    elif opt == "call":
        payoff = np.maximum(1.0 - xi, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    exercised = np.zeros(num_pricing_paths, dtype=bool)
    discounted_payoffs = np.zeros(num_pricing_paths, dtype=np.float64)

    for k in range(m - 1):
        t_k = float(ex_times[k])
        coefs = training_result.regression_coefficients[k]
        active = ~exercised

        if coefs is not None and np.any(active):
            xi_active = xi[active, k]
            payoff_active = payoff[active, k]
            itm_active = payoff_active > 1e-12

            X_active = np.column_stack([xi_active ** p for p in range(training_result.poly_degree + 1)])
            C_hat_active = X_active @ coefs
            ex_active = itm_active & (payoff_active >= C_hat_active)

            active_indices = np.where(active)[0]
            ex_indices = active_indices[ex_active]

            disc = math.exp(-r * (t_k - t0))
            discounted_payoffs[ex_indices] = disc * S_rec[ex_indices, k] * payoff[ex_indices, k]
            exercised[ex_indices] = True

    # Terminal payoff for unexercised paths
    unex = ~exercised
    disc_T = math.exp(-r * (T - t0))
    discounted_payoffs[unex] = disc_T * S_rec[unex, -1] * payoff[unex, -1]

    price = float(np.mean(discounted_payoffs))
    se = float(np.std(discounted_payoffs, ddof=1) / math.sqrt(num_pricing_paths))
    ci95 = (price - 1.96 * se, price + 1.96 * se)
    runtime = time.time() - t_start

    return AmericanSimulationResult(
        option_type=opt,
        method="LSM",
        m_exercise_dates=m,
        num_pricing_paths=num_pricing_paths,
        price=price,
        se=se,
        ci95=ci95,
        early_exercise_fraction=float(np.mean(exercised)),
        policy_restricted=False,
        policy_restriction_reason=None,
        runtime_sec=runtime,
    )


def evaluate_computed_boundary_policy(
    spec: OptionSpec,
    r: float,
    sigma: float,
    T: float,
    s_grid: np.ndarray,
    m_exercise_dates: int,
    pde_boundary_times: np.ndarray,
    pde_boundary_values: np.ndarray,
    t0: float = 0.001,
    S0: float = 1.0,
    A0: float = 1.0,
    num_pricing_paths: int = 100000,
    seed: int = 20202,
) -> AmericanSimulationResult:
    """
    Evaluate the computed-boundary early-exercise policy on 100,000 independent pricing paths.
    Takes explicit model parameters r, sigma, T without silent defaults.

    Safeguard: Never extrapolates missing boundary segments silently. If an exercise date
    falls outside [min(pde_boundary_times), max(pde_boundary_times)], early exercise is skipped
    at that date and policy_restricted is flagged explicitly. Terminal payoff at T is always allowed.
    """
    t_start = time.time()
    opt = spec.option_type.lower()
    n = len(s_grid) - 1
    stride = n // m_exercise_dates
    ex_idx = np.arange(stride, n + 1, stride)
    if len(ex_idx) != m_exercise_dates:
        ex_idx = np.linspace(stride, n, m_exercise_dates, dtype=int)
    ex_times = s_grid[ex_idx]

    # Pre-interpolate boundary at exercise dates without extrapolation
    b_min_t = float(np.min(pde_boundary_times))
    b_max_t = float(np.max(pde_boundary_times))

    boundary_at_ex = np.empty(m_exercise_dates, dtype=np.float64)
    valid_ex_dates = np.ones(m_exercise_dates, dtype=bool)
    restriction_reasons: List[str] = []

    # Sort boundary arrays for monotonic np.interp
    sort_idx = np.argsort(pde_boundary_times)
    t_bnd_sorted = np.asarray(pde_boundary_times[sort_idx], dtype=np.float64)
    v_bnd_sorted = np.asarray(pde_boundary_values[sort_idx], dtype=np.float64)

    for k in range(m_exercise_dates):
        t_k = float(ex_times[k])
        if t_k < b_min_t - 1e-11 or t_k > b_max_t + 1e-11:
            valid_ex_dates[k] = False
            boundary_at_ex[k] = float("nan")
            restriction_reasons.append(f"Exercise date t={t_k:.4f} outside PDE boundary span [{b_min_t:.4f}, {b_max_t:.4f}]")
        else:
            boundary_at_ex[k] = float(np.interp(t_k, t_bnd_sorted, v_bnd_sorted))

    policy_restricted = bool(not np.all(valid_ex_dates[:-1]))
    policy_reason = "; ".join(restriction_reasons) if policy_restricted else None

    rng = np.random.default_rng(seed)
    S_rec, A_rec, _, _, _ = simulate_gbm_monitoring_paths(
        r=r,
        sigma=sigma,
        s_grid=s_grid,
        num_paths=num_pricing_paths,
        rng=rng,
        t0=t0,
        S0=S0,
        A0=A0,
        record_indices=ex_idx,
    )

    xi = A_rec / S_rec
    if opt == "put":
        payoff = np.maximum(xi - 1.0, 0.0)
    elif opt == "call":
        payoff = np.maximum(1.0 - xi, 0.0)
    else:
        raise ValueError(f"Unknown option type '{opt}'")

    exercised = np.zeros(num_pricing_paths, dtype=bool)
    discounted_payoffs = np.zeros(num_pricing_paths, dtype=np.float64)

    for k in range(m_exercise_dates - 1):
        t_k = float(ex_times[k])
        active = ~exercised

        if valid_ex_dates[k] and np.any(active):
            xi_active = xi[active, k]
            b_val = boundary_at_ex[k]

            if opt == "put":
                ex_active = (xi_active >= b_val) & (payoff[active, k] > 1e-12)
            else:
                ex_active = (xi_active <= b_val) & (payoff[active, k] > 1e-12)

            active_indices = np.where(active)[0]
            ex_indices = active_indices[ex_active]

            disc = math.exp(-r * (t_k - t0))
            discounted_payoffs[ex_indices] = disc * S_rec[ex_indices, k] * payoff[ex_indices, k]
            exercised[ex_indices] = True

    # Terminal payoff for unexercised paths
    unex = ~exercised
    disc_T = math.exp(-r * (T - t0))
    discounted_payoffs[unex] = disc_T * S_rec[unex, -1] * payoff[unex, -1]

    price = float(np.mean(discounted_payoffs))
    se = float(np.std(discounted_payoffs, ddof=1) / math.sqrt(num_pricing_paths))
    ci95 = (price - 1.96 * se, price + 1.96 * se)
    runtime = time.time() - t_start

    return AmericanSimulationResult(
        option_type=opt,
        method="ComputedBoundary",
        m_exercise_dates=m_exercise_dates,
        num_pricing_paths=num_pricing_paths,
        price=price,
        se=se,
        ci95=ci95,
        early_exercise_fraction=float(np.mean(exercised)),
        policy_restricted=policy_restricted,
        policy_restriction_reason=policy_reason,
        runtime_sec=runtime,
    )


def evaluate_acceptance_criteria(
    option_type: str,
    v_pde_european: float,
    v_mc_european: float,
    se_mc_european: float,
    averaging_change_diff: float,
    spatial_refine_diff: float,
    domain_diff: float,
    v_pde_american: float,
    v_lsm_american: float,
    se_lsm: float,
    v_boundary_american: float,
    se_boundary: float,
    bnd_restricted: bool = False,
) -> AcceptanceCriteriaResult:
    """
    Evaluate Section 9.3 Acceptance Criteria using explicit observed numerical diagnostics.

    Criterion 2 (European consistency):
      |PDE - Monte Carlo| <= 2*SE_MC + Delta_averaging + Delta_spatial_refine
    Criterion 3 (American lower bound):
      V_sim <= V_PDE + 2*SE_sim (evaluated against continuous American PDE value).
    """
    # Criterion 2
    crit2_diff = abs(v_pde_european - v_mc_european)
    crit2_threshold = 2.0 * se_mc_european + averaging_change_diff + spatial_refine_diff
    crit2_passed = bool(crit2_diff <= crit2_threshold)
    crit2_assessment = (
        "Consistent within reported sampling and discretization diagnostics"
        if crit2_passed
        else "Discrepancy exceeds reported diagnostics"
    )

    # Criterion 3: LSM
    crit3_lsm_gap = v_pde_american - v_lsm_american
    crit3_lsm_passed = bool(v_lsm_american <= v_pde_american + 2.0 * se_lsm)
    if crit3_lsm_gap >= 0.0:
        crit3_lsm_assessment = "Consistent with lower-bound property (V_LSM <= V_PDE)"
    elif crit3_lsm_passed:
        crit3_lsm_assessment = "Consistent with lower-bound property within sampling uncertainty (2*SE)"
    else:
        crit3_lsm_assessment = "Exceeds continuous PDE upper bound beyond sampling noise"

    # Criterion 3: Computed Boundary
    crit3_bnd_gap = v_pde_american - v_boundary_american
    crit3_bnd_passed = bool(v_boundary_american <= v_pde_american + 2.0 * se_boundary)
    if bnd_restricted:
        crit3_bnd_assessment = (
            "Partial validation: early exercise restricted at t > 0.90T due to front-fixing boundary domain"
        )
    elif crit3_bnd_gap >= 0.0:
        crit3_bnd_assessment = "Consistent with lower-bound property (V_BND <= V_PDE)"
    elif crit3_bnd_passed:
        crit3_bnd_assessment = "Consistent with lower-bound property within sampling uncertainty (2*SE)"
    else:
        crit3_bnd_assessment = "Exceeds continuous PDE upper bound beyond sampling noise"

    return AcceptanceCriteriaResult(
        option_type=option_type.lower(),
        crit2_pde_price=v_pde_european,
        crit2_mc_price=v_mc_european,
        crit2_diff=crit2_diff,
        crit2_se=se_mc_european,
        crit2_averaging_change=averaging_change_diff,
        crit2_spatial_refine_diff=spatial_refine_diff,
        crit2_domain_diff=domain_diff,
        crit2_diagnostic_threshold=crit2_threshold,
        crit2_passed=crit2_passed,
        crit2_assessment=crit2_assessment,
        crit3_pde_price=v_pde_american,
        crit3_lsm_price=v_lsm_american,
        crit3_lsm_se=se_lsm,
        crit3_lsm_gap=crit3_lsm_gap,
        crit3_lsm_passed=crit3_lsm_passed,
        crit3_lsm_assessment=crit3_lsm_assessment,
        crit3_bnd_price=v_boundary_american,
        crit3_bnd_se=se_boundary,
        crit3_bnd_gap=crit3_bnd_gap,
        crit3_bnd_passed=crit3_bnd_passed,
        crit3_bnd_assessment=crit3_bnd_assessment,
    )
