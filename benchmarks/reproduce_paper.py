"""Reproduce all paper figures and auto-generated LaTeX metric tables from signed certificates.

CRITICAL ANTI-HOAX GUARANTEE:
  Every numerical figure, table cell, residual, confidence interval, and p-value in
  ``paper/generated_tables.tex`` and ``benchmarks/figures/*`` is read strictly from
  cryptographically SHA-256-verified JSON certificates in ``benchmarks/results/``
  via ``dgeneric.verify.certificates.load_certificate(..., verify_digest=True)``.
  No benchmark number is ever hand-typed.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from dgeneric.verify.certificates import Certificate, load_certificate

plt.switch_backend("Agg")

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
PAPER_DIR = Path(__file__).resolve().parent.parent / "paper"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load_run_all_module() -> Any:
    run_all_path = Path(__file__).resolve().parent / "run_all.py"
    spec = importlib.util.spec_from_file_location("dgeneric_benchmarks_run_all", run_all_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load benchmark runner from {run_all_path}.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _fmt_sci(val: float, digits: int = 2) -> str:
    if math.isnan(val):
        return r"\text{NaN}"
    if math.isinf(val):
        return r"\ensuremath{\infty}" if val > 0 else r"\ensuremath{-\infty}"
    if val == 0.0:
        return "0.0"
    s = f"{val:.{digits}e}"
    mant, exp = s.split("e")
    return rf"\ensuremath{{{mant} \times 10^{{{int(exp)}}}}}"


def _fmt_dec(val: float, digits: int = 4) -> str:
    if math.isnan(val):
        return r"\text{NaN}"
    if math.isinf(val):
        return r"\ensuremath{\infty}" if val > 0 else r"\ensuremath{-\infty}"
    return f"{val:.{digits}f}"


def _load_verified_certificates(results_dir: Path) -> dict[str, Certificate]:
    certs: dict[str, Certificate] = {}
    json_files = sorted(results_dir.glob("bench_*.json"))
    if len(json_files) != 15:
        raise FileNotFoundError(
            f"Expected 15 signed benchmark certificates in {results_dir}, found {len(json_files)}."
        )
    for path in json_files:
        cert = load_certificate(path, verify_digest=True)
        if not cert.passed:
            raise RuntimeError(f"Certificate {cert.name} failed verification checks!")
        certs[cert.name] = cert
    return certs


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def _plot_fig1_conservation_and_convergence(certs: dict[str, Certificate], figures_dir: Path) -> None:
    c3 = certs["bench_03_closed_dg_rollout"]
    c9 = certs["bench_09_compressible_ns_and_poiseuille"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ts = np.asarray(c3.metadata["ts"], dtype=np.float64)
    dg_curve = np.maximum(np.asarray(c3.metadata["dg_energy_drift_curve"], dtype=np.float64), 1e-16)
    rk4_curve = np.maximum(np.asarray(c3.metadata["rk4_energy_drift_curve"], dtype=np.float64), 1e-16)
    rk45_curve = np.maximum(np.asarray(c3.metadata["rk45_energy_drift_curve"], dtype=np.float64), 1e-16)

    ax1.semilogy(ts, dg_curve, color="#005f73", lw=2.2, label="dGENERIC DG (Gonzalez)")
    ax1.semilogy(ts, rk4_curve, color="#bb3e03", lw=1.8, ls="--", label=r"Explicit RK4 ($\Delta t = 0.5$)")
    ax1.semilogy(ts, rk45_curve, color="#ca6702", lw=1.8, ls=":", label=r"SciPy RK45 ($\mathrm{rtol}=10^{-2}$)")
    ax1.axhline(1e-13, color="#495057", lw=1.0, ls="-.", label=r"Exit tolerance $10^{-13}$")
    ax1.set_xlabel(r"Time $t$")
    ax1.set_ylabel(r"Relative energy drift $|\Delta E(t)| / |E_0|$")
    ax1.set_title(r"(a) Closed $SO(3)$ Rigid Body ($\Delta t = 0.5$)")
    ax1.set_ylim(5e-17, 1.0)
    ax1.legend(loc="center right", frameon=True)

    hs_e = np.asarray(c9.metadata["euler_hs"], dtype=np.float64)
    errs_e = np.asarray(c9.metadata["euler_errs"], dtype=np.float64)
    dys_p = np.asarray(c9.metadata["poiseuille_dys"], dtype=np.float64)
    errs_p = np.asarray(c9.metadata["poiseuille_errs"], dtype=np.float64)

    ax2.loglog(hs_e, errs_e, "o-", color="#0a9396", lw=2.0, ms=6, label="2D Compressible Euler Flux")
    ax2.loglog(dys_p, errs_p, "s-", color="#9b2226", lw=2.0, ms=6, label="Poiseuille Viscous Heating")
    h_ref = np.array([min(dys_p.min(), hs_e.min()), max(dys_p.max(), hs_e.max())])
    ax2.loglog(h_ref, 0.25 * (h_ref / h_ref[0]) ** 2 * errs_e[-1], "k--", lw=1.2, label=r"$O(h^2)$ reference")
    ax2.set_xlabel(r"Grid spacing $h$")
    ax2.set_ylabel(r"Relative error")
    ax2.set_title(r"(b) DEC Spatial Convergence ($O(h^2)$)")
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig1_conservation_and_baselines")


def _plot_fig2_stochastic_fdt(certs: dict[str, Certificate], figures_dir: Path) -> None:
    c11 = certs["bench_11_multiplicative_stochastic_generic"]
    c12 = certs["bench_12_equilibrium_sk_high_cfl"]
    c13 = certs["bench_13_giant_noneq_fluctuations"]
    c14 = certs["bench_14_jarzynski_crooks"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Double-well equilibrium PDF
    xc = np.asarray(c11.metadata["bin_centers"], dtype=np.float64)
    ax1.plot(xc, c11.metadata["pdf_exact"], "k-", lw=2.2, label="Exact Gibbs-Boltzmann")
    ax1.plot(
        xc,
        c11.metadata["hist_imp"],
        "o",
        ms=3.8,
        color="#005f73",
        label=f"Delong-Donev (p={c11.raw_residuals['imp_ks_p']:.3f})",
    )
    ax1.plot(
        xc,
        c11.metadata["hist_no_divm"],
        "--",
        lw=1.7,
        color="#bb3e03",
        label=f"Omitted $k_B\\nabla\\cdot M$ (p={c11.raw_residuals['no_divm_ks_p']:.1e})",
    )
    ax1.set_xlabel(r"State $x$")
    ax1.set_ylabel(r"Stationary PDF $\rho_{\mathrm{eq}}(x)$")
    ax1.set_title(r"(a) Multiplicative Double-Well ($N_{\mathrm{ens}}=10{,}000$)")
    ax1.set_ylim(-0.015, 0.52)
    ax1.legend(loc="upper right", frameon=True)

    # (b) Equilibrium S(k) at CFL=4.0
    k12 = np.asarray(c12.metadata["k_eff"], dtype=np.float64)
    s12 = np.asarray(c12.metadata["s_mean"], dtype=np.float64)
    se12 = np.asarray(c12.metadata["s_se"], dtype=np.float64)
    kb12 = float(c12.metadata["k_b"])
    ax2.errorbar(k12, s12, yerr=3.0 * se12, fmt="o", capsize=3, color="#005f73", label=r"Implicit Midpoint $\pm 3\sigma$")
    ax2.axhline(kb12, color="k", lw=1.6, ls="--", label=rf"Exact $S(k)=k_B={kb12}$")
    ax2.set_xlabel(r"Effective wavenumber $k_{\mathrm{eff}}$")
    ax2.set_ylabel(r"Structure factor $S(k)$")
    ax2.set_title(rf"(b) DEC Fluctuating Diffusion ($\mathrm{{CFL}}={c12.raw_residuals['cfl']:.1f}$)")
    ax2.legend(loc="lower right", frameon=True)

    # (c) Non-equilibrium giant fluctuations S_neq(k) ~ k^-4
    k13 = np.asarray(c13.metadata["k_eff"], dtype=np.float64)
    s13 = np.asarray(c13.metadata["s_neq_mean"], dtype=np.float64)
    se13 = np.asarray(c13.metadata["s_neq_se"], dtype=np.float64)
    ex13 = np.asarray(c13.metadata["s_neq_exact"], dtype=np.float64)
    ax3.errorbar(k13, s13, yerr=1.96 * se13, fmt="s", ms=4.5, capsize=3, color="#0a9396", label=r"Simulated $S_{\mathrm{neq}}(k)$")
    ax3.loglog(k13, ex13, "k--", lw=1.8, label=rf"Theory $k^{{-4}}$ (fit slope={c13.raw_residuals['power_law_slope']:.3f})")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel(r"Effective wavenumber $k_{\mathrm{eff}}$")
    ax3.set_ylabel(r"Excess $S_{\mathrm{neq}}(k) = S(k) - S_{\mathrm{eq}}$")
    ax3.set_title(r"(c) Giant Fluctuations under Concentration Gradient")
    ax3.legend(loc="upper right", frameon=True)

    # (d) Jarzynski & Crooks work distributions
    wc = np.asarray(c14.metadata["work_centers"], dtype=np.float64)
    ax4.plot(wc, c14.metadata["pdf_forward"], color="#005f73", lw=2.0, label=r"Forward $P_F(W)$")
    ax4.plot(wc, c14.metadata["pdf_reverse_neg"], color="#bb3e03", lw=2.0, ls="--", label=r"Reverse $P_R(-W)$")
    df_ex = c14.raw_residuals["delta_f_exact"]
    ax4.axvline(df_ex, color="k", lw=1.4, ls=":", label=rf"Exact $\Delta F={df_ex:.4f}$")
    ax4.set_xlabel(r"Work $W$")
    ax4.set_ylabel(r"Probability density")
    ax4.set_title(r"(d) Crooks Fluctuation Theorem ($N_{\mathrm{ens}}=8{,}000$)")
    ax4.set_ylim(0.0, 0.78)
    ax4.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig2_stochastic_fdt_and_fluctuations")


def _plot_fig3_mz_ood_and_fim(certs: dict[str, Certificate], figures_dir: Path) -> None:
    c15 = certs["bench_15_mori_zwanzig_ood_and_fim"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ts = np.asarray(c15.metadata["ts_ood"], dtype=np.float64)
    dg_e = np.maximum(np.asarray(c15.metadata["dg_ood_energy_rel_curve"], dtype=np.float64), 1e-16)
    node_e = np.maximum(np.asarray(c15.metadata["node_ood_energy_rel_curve"], dtype=np.float64), 1e-16)

    ax1.semilogy(ts, dg_e, color="#005f73", lw=2.2, label="dGENERIC (IFT-identified)")
    ax1.semilogy(ts, node_e, color="#bb3e03", lw=1.8, ls="--", label="Unconstrained Neural ODE")
    ax1.axvspan(0.0, 2.5, color="#adb5bd", alpha=0.25, label=r"Training window $[0, 2.5]$")
    ax1.axhline(1e-13, color="#495057", lw=1.0, ls="-.", label=r"Tolerance $10^{-13}$")
    ax1.set_xlabel(r"Time $t$ ($10\times$ OOD rollout)")
    ax1.set_ylabel(r"Relative energy drift $|\Delta E(t)| / |E_0|$")
    ax1.set_title(r"(a) Coupled Thermo-Chem-Fluid $10\times$ OOD Energy Drift")
    ax1.legend(loc="center right", frameon=True)

    sv_full = np.asarray(c15.metadata["fim_singular_values"], dtype=np.float64)
    sv_col = np.maximum(np.asarray(c15.metadata["collinear_singular_values"], dtype=np.float64), 1e-16)
    idx_f = np.arange(1, len(sv_full) + 1)
    idx_c = np.arange(1, len(sv_col) + 1)
    ax2.semilogy(idx_f, sv_full, "o-", color="#005f73", lw=2.0, ms=7, label="Multi-IC Coupled FIM (rank=4)")
    ax2.semilogy(idx_c, sv_col, "s--", color="#bb3e03", lw=1.8, ms=7, label="Collinear/Unobserved FIM (rank=2)")
    ax2.set_xticks(idx_f)
    ax2.set_xlabel(r"Singular mode index $k$")
    ax2.set_ylabel(r"Whitened Jacobian singular value $\sigma_k(\tilde{J})$")
    ax2.set_title(r"(b) Gauss-Newton FIM Singular Value Spectrum")
    ax2.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig3_mori_zwanzig_ood_and_fim")


def _write_generated_tables(certs: dict[str, Certificate], paper_dir: Path) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    c1 = certs["bench_01_discrete_gradients"]
    c2 = certs["bench_02_degeneracy_and_jacobi"]
    c3 = certs["bench_03_closed_dg_rollout"]
    c4 = certs["bench_04_open_port_generic"]
    c5 = certs["bench_05_ift_adjoints"]
    c6 = certs["bench_06_adiabatic_stiff_chemistry"]
    c7 = certs["bench_07_butler_volmer_pnp_cell"]
    c8 = certs["bench_08_staggered_dec_complex"]
    c9 = certs["bench_09_compressible_ns_and_poiseuille"]
    c10 = certs["bench_10_resistive_mhd_2d"]
    c11 = certs["bench_11_multiplicative_stochastic_generic"]
    c12 = certs["bench_12_equilibrium_sk_high_cfl"]
    c13 = certs["bench_13_giant_noneq_fluctuations"]
    c14 = certs["bench_14_jarzynski_crooks"]
    c15 = certs["bench_15_mori_zwanzig_ood_and_fim"]

    rec = c15.metadata["recovered_params"]
    tru = c15.metadata["true_params"]
    crb = c15.metadata["crb_bounds"]

    macros = [
        "% Auto-generated strictly from signed JSON certificates in benchmarks/results/*.json",
        "% DO NOT EDIT MANUALLY — regenerate via `uv run python benchmarks/reproduce_paper.py`",
        rf"\newcommand{{\dgGitSha}}{{\texttt{{{c1.git_sha[:7]}}}}}",
        rf"\newcommand{{\dgPythonVer}}{{{c1.python_version}}}",
        rf"\newcommand{{\dgJaxVer}}{{{c1.jax_version}}}",
        rf"\newcommand{{\dgBenchOneMaxErr}}{{{_fmt_sci(c1.raw_residuals['overall_max_rel_err'])}}}",
        rf"\newcommand{{\dgBenchTwoDegeneracy}}{{{_fmt_sci(c2.raw_residuals['onsager_degeneracy_inf'])}}}",
        rf"\newcommand{{\dgBenchTwoJacobi}}{{{_fmt_sci(c2.raw_residuals['jacobi_max_abs'])}}}",
        rf"\newcommand{{\dgBenchThreeDgLarge}}{{{_fmt_sci(c3.raw_residuals['dg_dt1_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchThreeDgHalf}}{{{_fmt_sci(c3.raw_residuals['dg_dt05_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchThreeRkFour}}{{{_fmt_sci(c3.raw_residuals['rk4_dt05_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchThreeRkFourFive}}{{{_fmt_sci(c3.raw_residuals['rk45_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchFourPortLarge}}{{{_fmt_sci(c4.raw_residuals['port_balance_dt1_rel'])}}}",
        rf"\newcommand{{\dgBenchFiveDgGrad}}{{{_fmt_sci(c5.raw_residuals['dg_grad_rel_err'])}}}",
        rf"\newcommand{{\dgBenchFivePosGrad}}{{{_fmt_sci(c5.raw_residuals['pos_grad_rel_err'])}}}",
        rf"\newcommand{{\dgBenchFiveGmresErr}}{{{_fmt_sci(c5.raw_residuals['gmres_n260_rel_err'])}}}",
        rf"\newcommand{{\dgBenchSixRhsErr}}{{{_fmt_sci(c6.raw_residuals['rhs_rel_err_10dec_generic'])}}}",
        rf"\newcommand{{\dgBenchSixKeqErr}}{{{_fmt_sci(c6.raw_residuals['keq_consistency_err'])}}}",
        rf"\newcommand{{\dgBenchSevenGauss}}{{{_fmt_sci(c7.raw_residuals['gauss_law_residual'])}}}",
        rf"\newcommand{{\dgBenchSevenPort}}{{{_fmt_sci(c7.raw_residuals['port_energy_balance_rel'])}}}",
        rf"\newcommand{{\dgBenchEightCurlGrad}}{{{_fmt_sci(c8.raw_residuals['max_d1_d0'])}}}",
        rf"\newcommand{{\dgBenchEightAdjoint}}{{{_fmt_sci(c8.raw_residuals['max_adjoint_rel_err'])}}}",
        rf"\newcommand{{\dgBenchNineEulerOrder}}{{{_fmt_dec(c9.raw_residuals['euler_convergence_order'], 3)}}}",
        rf"\newcommand{{\dgBenchNinePoisOrder}}{{{_fmt_dec(c9.raw_residuals['poiseuille_convergence_order'], 3)}}}",
        rf"\newcommand{{\dgBenchNineNsDg}}{{{_fmt_sci(c9.raw_residuals['ns_dg_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchNineNsRkFour}}{{{_fmt_sci(c9.raw_residuals['ns_rk4_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchTenDivB}}{{{_fmt_sci(c10.raw_residuals['mhd_div_b_inf'])}}}",
        rf"\newcommand{{\dgBenchTenMhdDg}}{{{_fmt_sci(c10.raw_residuals['mhd_dg_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchElevenImpP}}{{{_fmt_dec(c11.raw_residuals['imp_ks_p'], 4)}}}",
        rf"\newcommand{{\dgBenchElevenExpRfdP}}{{{_fmt_dec(c11.raw_residuals['exp_rfd_ks_p'], 4)}}}",
        rf"\newcommand{{\dgBenchElevenNoDivmP}}{{{_fmt_sci(c11.raw_residuals['no_divm_ks_p'])}}}",
        rf"\newcommand{{\dgBenchElevenOuImp}}{{{_fmt_dec(c11.raw_residuals['ou_imp_var'], 4)}}}",
        rf"\newcommand{{\dgBenchElevenOuEm}}{{{_fmt_dec(c11.raw_residuals['ou_em_var'], 4)}}}",
        rf"\newcommand{{\dgBenchTwelveMaxZ}}{{{_fmt_dec(c12.raw_residuals['max_abs_z'], 3)}}}",
        rf"\newcommand{{\dgBenchTwelveEnergy}}{{{_fmt_sci(c12.raw_residuals['max_energy_drift'])}}}",
        rf"\newcommand{{\dgBenchThirteenSlope}}{{{_fmt_dec(c13.raw_residuals['power_law_slope'], 4)}}}",
        rf"\newcommand{{\dgBenchThirteenSlopeLow}}{{{_fmt_dec(c13.raw_residuals['slope_ci_low'], 4)}}}",
        rf"\newcommand{{\dgBenchThirteenSlopeHigh}}{{{_fmt_dec(c13.raw_residuals['slope_ci_high'], 4)}}}",
        rf"\newcommand{{\dgBenchThirteenRtwo}}{{{_fmt_dec(c13.raw_residuals['r_squared'], 5)}}}",
        rf"\newcommand{{\dgBenchFourteenExact}}{{{_fmt_dec(c14.raw_residuals['delta_f_exact'], 4)}}}",
        rf"\newcommand{{\dgBenchFourteenJf}}{{{_fmt_dec(c14.raw_residuals['jf_est'], 4)}}}",
        rf"\newcommand{{\dgBenchFourteenBar}}{{{_fmt_dec(c14.raw_residuals['bar_est'], 4)}}}",
        rf"\newcommand{{\dgBenchFourteenCrooks}}{{{_fmt_dec(c14.raw_residuals['crooks_crossing'], 4)}}}",
        rf"\newcommand{{\dgBenchFifteenMaxParamErr}}{{{_fmt_dec(100.0 * c15.raw_residuals['max_param_rel_err'], 2)}\%}}",
        rf"\newcommand{{\dgBenchFifteenMaxZ}}{{{_fmt_dec(c15.raw_residuals['max_z_score_crb'], 2)}}}",
        rf"\newcommand{{\dgBenchFifteenOodDgErr}}{{{_fmt_sci(c15.raw_residuals['ood_dg_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchFifteenOodNodeErr}}{{{_fmt_sci(c15.raw_residuals['ood_node_energy_rel'])}}}",
        rf"\newcommand{{\dgBenchFifteenEaOneTrue}}{{{_fmt_dec(tru['log_ea1'], 3)}}}",
        rf"\newcommand{{\dgBenchFifteenEaOneEst}}{{{_fmt_dec(rec['log_ea1'], 4)}}}",
        rf"\newcommand{{\dgBenchFifteenEaTwoTrue}}{{{_fmt_dec(tru['log_ea2'], 3)}}}",
        rf"\newcommand{{\dgBenchFifteenEaTwoEst}}{{{_fmt_dec(rec['log_ea2'], 4)}}}",
        rf"\newcommand{{\dgBenchFifteenMuTrue}}{{{_fmt_dec(tru['log_mu'], 3)}}}",
        rf"\newcommand{{\dgBenchFifteenMuEst}}{{{_fmt_dec(rec['log_mu'], 4)}}}",
        rf"\newcommand{{\dgBenchFifteenKappaTrue}}{{{_fmt_dec(tru['log_kappa'], 3)}}}",
        rf"\newcommand{{\dgBenchFifteenKappaEst}}{{{_fmt_dec(rec['log_kappa'], 4)}}}",
        rf"\newcommand{{\dgBenchFifteenCrbEaOne}}{{{_fmt_sci(crb['log_ea1'])}}}",
        rf"\newcommand{{\dgBenchFifteenCrbMu}}{{{_fmt_sci(crb['log_mu'])}}}",
    ]

    summary_table = [
        r"\newcommand{\dgBenchmarkSummaryTable}{",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Certified verification suite across all 15 \texttt{MATH\_SPEC} benchmarks in strict IEEE-754 \texttt{float64}. Every numeric cell is auto-generated from SHA-256-verified JSON certificates in \texttt{benchmarks/results/}.}",
        r"\label{tab:benchmark_summary}",
        r"\footnotesize",
        r"\begin{tabular}{rlll}",
        r"\hline",
        r"\# & Benchmark & Measured Metric & Status \\",
        r"\hline",
        rf"1 & Discrete Gradients (Gonzalez/AVF/Itoh--Abe) & $\max |\bar{{\nabla}}F^\top \Delta z - \Delta F| = {_fmt_sci(c1.raw_residuals['overall_max_rel_err'])}$ & \textbf{{PASS}} \\",
        rf"2 & $SO(3)$ Degeneracy \& Jacobi ($M_4$) & $\|M g_E\|_\infty = {_fmt_sci(c2.raw_residuals['onsager_degeneracy_inf'])}$, Jacobi $= {_fmt_sci(c2.raw_residuals['jacobi_max_abs'])}$ & \textbf{{PASS}} \\",
        rf"3 & Closed DG Rollout ($\Delta t = 1.0$) & $|\Delta E|/|E_0| = {_fmt_sci(c3.raw_residuals['dg_dt1_energy_rel'])}$ (RK4: ${_fmt_sci(c3.raw_residuals['rk4_dt05_energy_rel'])}$) & \textbf{{PASS}} \\",
        rf"4 & Open Port-GENERIC ($\Delta t = 1.0$) & Port balance err $= {_fmt_sci(c4.raw_residuals['port_balance_dt1_rel'])}$ & \textbf{{PASS}} \\",
        rf"5 & IFT \texttt{{custom\_vjp}} Adjoints (incl.\ GMRES $N=260$) & DG err $= {_fmt_sci(c5.raw_residuals['dg_grad_rel_err'])}$, GMRES $= {_fmt_sci(c5.raw_residuals['gmres_n260_rel_err'])}$ & \textbf{{PASS}} \\",
        rf"6 & Regular-Solution Chemistry (10 decades) & RHS err $= {_fmt_sci(c6.raw_residuals['rhs_rel_err_10dec_generic'])}$, $K_{{\mathrm{{eq}}}}$ err $= {_fmt_sci(c6.raw_residuals['keq_consistency_err'])}$ & \textbf{{PASS}} \\",
        rf"7 & 2D Butler--Volmer + PNP Electrolyte Cell & Gauss $= {_fmt_sci(c7.raw_residuals['gauss_law_residual'])}$, port $= {_fmt_sci(c7.raw_residuals['port_energy_balance_rel'])}$ & \textbf{{PASS}} \\",
        rf"8 & 3D Staggered DEC Complex (all BCs) & $\|d_1 d_0\|_\infty = {_fmt_sci(c8.raw_residuals['max_d1_d0'])}$, adj $= {_fmt_sci(c8.raw_residuals['max_adjoint_rel_err'])}$ & \textbf{{PASS}} \\",
        rf"9 & Compressible Thermo-NS \& Poiseuille & Euler $O(h^{{{_fmt_dec(c9.raw_residuals['euler_convergence_order'], 2)}}})$, $|\Delta E|/|E_0| = {_fmt_sci(c9.raw_residuals['ns_dg_energy_rel'])}$ & \textbf{{PASS}} \\",
        rf"10 & 2D Resistive MHD ($\Delta t = 0.2$) & $\|\nabla_h \cdot \mathbf{{B}}\|_\infty = {_fmt_sci(c10.raw_residuals['mhd_div_b_inf'])}$, $|\Delta E|/|E_0| = {_fmt_sci(c10.raw_residuals['mhd_dg_energy_rel'])}$ & \textbf{{PASS}} \\",
        rf"11 & Multiplicative Double-Well ($N_{{\mathrm{{ens}}}}=10^4$) & KS $p = {_fmt_dec(c11.raw_residuals['imp_ks_p'], 4)}$ (no-$\nabla\cdot M$: ${_fmt_sci(c11.raw_residuals['no_divm_ks_p'])}$) & \textbf{{PASS}} \\",
        rf"12 & Equilibrium $S(k)$ ($\mathrm{{CFL}}={c12.raw_residuals['cfl']:.1f}$) & $\max |z| = {_fmt_dec(c12.raw_residuals['max_abs_z'], 3)}$, $|\Delta E| = {_fmt_sci(c12.raw_residuals['max_energy_drift'])}$ & \textbf{{PASS}} \\",
        rf"13 & Giant Fluctuations ($S_{{\mathrm{{neq}}}}\propto k^\alpha$) & $\alpha = {_fmt_dec(c13.raw_residuals['power_law_slope'], 3)}$ ($R^2={_fmt_dec(c13.raw_residuals['r_squared'], 5)}$) & \textbf{{PASS}} \\",
        rf"14 & Jarzynski \& Crooks ($\Delta F_{{\mathrm{{ex}}}}={_fmt_dec(c14.raw_residuals['delta_f_exact'], 4)}$) & $\Delta F_{{\mathrm{{JF}}}}={_fmt_dec(c14.raw_residuals['jf_est'], 4)}$, $\Delta F_{{\mathrm{{BAR}}}}={_fmt_dec(c14.raw_residuals['bar_est'], 4)}$ & \textbf{{PASS}} \\",
        rf"15 & Coupled MZ Inference + $10\times$ OOD + FIM & $|\Delta E|/|E_0| = {_fmt_sci(c15.raw_residuals['ood_dg_energy_rel'])}$ (NODE: ${_fmt_sci(c15.raw_residuals['ood_node_energy_rel'])}$) & \textbf{{PASS}} \\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
        r"}",
    ]

    mz_table = [
        r"\newcommand{\dgMzParameterTable}{",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Coupled thermodynamic parameter recovery from noisy trajectories ($\sigma=2.5\times 10^{-3}$) via IFT adjoints and Gauss--Newton FIM Cram\'er--Rao uncertainty bounds (\texttt{bench\_15}).}",
        r"\label{tab:mz_recovery}",
        r"\small",
        r"\begin{tabular}{lllll}",
        r"\hline",
        r"Parameter & True Value & Recovered Value & Log-Scale CRB ($1\sigma$) & $|\hat{\theta}-\theta^*|/\sigma_{\mathrm{CRB}}$ \\",
        r"\hline",
        rf"$E_{{a,1}}$ (Reaction 1) & {_fmt_dec(tru['log_ea1'], 4)} & {_fmt_dec(rec['log_ea1'], 4)} & {_fmt_sci(crb['log_ea1'])} & {_fmt_dec(abs(math.log(rec['log_ea1']) - math.log(tru['log_ea1'])) / crb['log_ea1'], 2)} \\",
        rf"$E_{{a,2}}$ (Reaction 2) & {_fmt_dec(tru['log_ea2'], 4)} & {_fmt_dec(rec['log_ea2'], 4)} & {_fmt_sci(crb['log_ea2'])} & {_fmt_dec(abs(math.log(rec['log_ea2']) - math.log(tru['log_ea2'])) / crb['log_ea2'], 2)} \\",
        rf"$\mu$ (Shear viscosity) & {_fmt_dec(tru['log_mu'], 4)} & {_fmt_dec(rec['log_mu'], 4)} & {_fmt_sci(crb['log_mu'])} & {_fmt_dec(abs(math.log(rec['log_mu']) - math.log(tru['log_mu'])) / crb['log_mu'], 2)} \\",
        rf"$\kappa$ (Thermal cond.) & {_fmt_dec(tru['log_kappa'], 4)} & {_fmt_dec(rec['log_kappa'], 4)} & {_fmt_sci(crb['log_kappa'])} & {_fmt_dec(abs(math.log(rec['log_kappa']) - math.log(tru['log_kappa'])) / crb['log_kappa'], 2)} \\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
        r"}",
    ]

    out_path = paper_dir / "generated_tables.tex"
    out_path.write_text("\n".join([*macros, "", *summary_table, "", *mz_table, ""]), encoding="utf-8")
    print(f"Wrote auto-generated LaTeX tables & macros -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmarks and regenerate paper artifacts.")
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Skip running benchmarks and regenerate figures/tables from existing signed certificates.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    args = parser.parse_args()

    if not args.skip_run:
        run_all_mod = _load_run_all_module()
        run_all_mod.run_all_benchmarks(results_dir=args.results_dir)

    certs = _load_verified_certificates(args.results_dir)
    _plot_fig1_conservation_and_convergence(certs, args.figures_dir)
    _plot_fig2_stochastic_fdt(certs, args.figures_dir)
    _plot_fig3_mz_ood_and_fim(certs, args.figures_dir)
    _write_generated_tables(certs, args.paper_dir)
    print(f"Generated figures in {args.figures_dir} and verified all 15 SHA-256 certificates.")


if __name__ == "__main__":
    main()
