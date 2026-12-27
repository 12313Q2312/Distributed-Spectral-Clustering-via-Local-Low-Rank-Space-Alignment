"""Generate the complete bidirectional claim -> CSV primary key -> formula -> paper location manifest
(`results_manifest.csv`) for LLFA V7 (Main Paper Tables 3-6, Figures 1-4, Supplement Tables S2-S12,
Abstract, Highlights, and README).
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pandas as pd


def generate_full_results_manifest(repo_root: Path, out_csv: Path) -> list[dict[str, str]]:
    repo_root = Path(repo_root).resolve()
    v7 = repo_root / "results" / "llfa_v7"
    v6 = repo_root / "results" / "llfa_v6"

    df_theory = pd.read_csv(v7 / "theory_examples.csv")
    df_dev = pd.read_csv(v7 / "dev_240_audit.csv")
    df_conf = pd.read_csv(v7 / "confirmatory_480.csv")
    df_rp = pd.read_csv(v7 / "alt_shift_randproj_120.csv")
    df_boot = pd.read_csv(v7 / "paired_bootstrap_v7.csv")
    df_wdbc = pd.read_csv(v7 / "wdbc_bandwidth_interp.csv")
    df_iris = pd.read_csv(v7 / "iris_ref_kmeans_sensitivity.csv")
    df_sweep = pd.read_csv(v7 / "anchor_and_rank_sweep.csv")
    df_time = pd.read_csv(v7 / "timing_and_ondemand_grid.csv")
    df_seeds = pd.read_csv(v7 / "large_uci_seeds_120.csv")
    df_usps = pd.read_csv(v7 / "large_usps_10seeds.csv")
    df_mnist = pd.read_csv(v7 / "large_mnist_full.csv")

    df_v6_bounds = pd.read_csv(v6 / "archive_bounds.csv")
    df_v6_main = pd.read_csv(v6 / "archive_main.csv")
    df_v6_mnist = pd.read_csv(v6 / "archive_mnist.csv")
    df_stage5d = pd.read_csv(repo_root / "results" / "stage5d_summary.csv")

    rows: list[dict[str, str]] = []

    def add(
        claim_id: str,
        paper_location: str,
        dataset: str,
        regime: str,
        csv_file: str,
        pk_filter: str,
        formula: str,
        unrounded: float | int,
        fmt: str,
        script_path: str,
        cmd: str,
    ) -> None:
        if isinstance(unrounded, (int, np.integer)):
            unr_s = str(int(unrounded))
            disp_s = str(int(unrounded))
        else:
            val = float(unrounded)
            unr_s = f"{val:.12g}"
            disp_s = format(val, fmt)
        rows.append(
            {
                "claim_id": claim_id,
                "paper_location": paper_location,
                "dataset": dataset,
                "regime": regime,
                "csv_file": csv_file,
                "primary_key_filter": pk_filter,
                "formula": formula,
                "unrounded_value": unr_s,
                "displayed_value": disp_s,
                "script_path": script_path,
                "reproduction_command": cmd,
            }
        )

    cmd_paper = "python reproduce.py --mode paper-v7 --offline --output ../llfa-paper"
    cmd_fig = "python reproduce.py --mode figures-v7 --input results/llfa_v7 --output ../llfa-figures"
    cmd_large = "python reproduce.py --mode large-v7 --data-dir ../llfa-data --output ../llfa-large"
    cmd_check = "python reproduce.py --mode check-v7 --offline"

    # 1. Proposition 2 & Proposition 3 (1D Post counterexample + Table 3 3D symmetry)
    r_1d = df_theory[df_theory["family"] == "post_1d_counterexample"].iloc[0]
    add("prop3_1d_gx", "Main Sec 4.2 Prop 3", "1D_Gaussian", "analytic", "results/llfa_v7/theory_examples.csv", "family=post_1d_counterexample", "GX = ||F||_F^2 - tr(W_pre)", r_1d["G_pre"], "+.6f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
    add("prop3_1d_gpost", "Main Sec 4.2 Prop 3", "1D_Gaussian", "analytic", "results/llfa_v7/theory_examples.csv", "family=post_1d_counterexample", "Gpost = ||F||_F^2 - tr(W_post)", r_1d["G_post"], "+.6f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
    add("prop3_1d_svmin", "Main Sec 4.2 Prop 3", "1D_Gaussian", "analytic", "results/llfa_v7/theory_examples.csv", "family=post_1d_counterexample", "sigma_min(H2^T H1)", r_1d["sv_min_cross"], ".6f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    for _, tr in df_theory[df_theory["family"] != "post_1d_counterexample"].iterrows():
        eid = f"{tr['family']}_{tr['case_id']}_side{tr['side']}"
        add(f"tab3_{eid}_svmin", "Main Table 3", "3D_Gaussian", eid, "results/llfa_v7/theory_examples.csv", f"family={tr['family']} & case_id={tr['case_id']} & side={tr['side']}", "sigma_min(H2^T H1)", tr["sv_min_cross"], ".2e", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab3_{eid}_angle", "Main Table 3", "3D_Gaussian", eid, "results/llfa_v7/theory_examples.csv", f"family={tr['family']} & case_id={tr['case_id']} & side={tr['side']}", "principal_angle_deg", tr["principal_angle_deg"], ".1f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab3_{eid}_ari", "Main Table 3", "3D_Gaussian", eid, "results/llfa_v7/theory_examples.csv", f"family={tr['family']} & case_id={tr['case_id']} & side={tr['side']}", "ARI(pred, central_pred)", tr["ari_vs_central"], "+.3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 2. Figure 1 analytical thresholds
    q = float(np.exp(-0.5 / (1.5**2)))
    c_star = q * q + (q - 1.0) / 2.0
    h_thr = q**2.25
    add("fig1_c_star", "Main Fig 1 / Thm 2", "Gaussian_Translation", "sigma=1.5", "results/llfa_v7/FIGURES_AUDIT.json", "sigma=1.5", "q^2 + (q - 1)/2", c_star, ".4f", "experiments/llfa_v7/figures_v7.py", cmd_fig)
    add("fig1_h_threshold", "Main Fig 1 / Thm 2", "Gaussian_Translation", "sigma=1.5", "results/llfa_v7/FIGURES_AUDIT.json", "sigma=1.5", "q^(9/4)", h_thr, ".4f", "experiments/llfa_v7/figures_v7.py", cmd_fig)

    # 3. Main Table 4 & Figure 2: Krylov & Lanczos nuclear comparison on Dev 240 and Confirmatory 480
    for tag, df_c in [("dev240", df_dev), ("conf480", df_conf)]:
        csv_p = "results/llfa_v7/dev_240_audit.csv" if tag == "dev240" else "results/llfa_v7/confirmatory_480.csv"
        add(f"tab4_{tag}_pre_cert_lower", "Main Table 4 / Abstract / Highlights", "All4", "all_modes", csv_p, "all rows", "sum(verdict_pre == 1)", int((df_c["verdict_pre"] == 1).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_pre_cert_higher", "Main Table 4", "All4", "all_modes", csv_p, "all rows", "sum(verdict_pre == -1)", int((df_c["verdict_pre"] == -1).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_pre_resolved", "Main Table 4 / Abstract / Highlights", "All4", "all_modes", csv_p, "all rows", "sum(verdict_pre != 0)", int((df_c["verdict_pre"] != 0).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_post_cert_lower", "Main Table 4", "All4", "all_modes", csv_p, "all rows", "sum(verdict_post == 1)", int((df_c["verdict_post"] == 1).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_post_cert_higher", "Main Table 4", "All4", "all_modes", csv_p, "all rows", "sum(verdict_post == -1)", int((df_c["verdict_post"] == -1).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_post_resolved", "Main Table 4 / Abstract / Highlights", "All4", "all_modes", csv_p, "all rows", "sum(verdict_post != 0)", int((df_c["verdict_post"] != 0).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_krylov_matvecs", "Main Table 4", "All4", "all_modes", csv_p, "all rows", "mean(krylov_w_products)", df_c["krylov_w_products"].mean(), ".2f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab4_{tag}_lanczos_matvecs", "Main Table 4", "All4", "all_modes", csv_p, "all rows", "mean(lanczos_w_products)", df_c["lanczos_w_products"].mean(), ".2f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    for md in ("random", "moderate", "shift", "fixed"):
        sub = df_conf[df_conf["mode"] == md]
        add(f"fig2_conf_{md}_wins_pre", "Main Fig 2 / Sec 6.2", "All4", md, "results/llfa_v7/confirmatory_480.csv", f"mode={md}", "sum(nuc_llfa < nuc_pre - 1e-7)", int((sub["nuc_llfa"] < sub["nuc_pre"] - 1.0e-7).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"fig2_conf_{md}_wins_post", "Main Fig 2 / Sec 6.2", "All4", md, "results/llfa_v7/confirmatory_480.csv", f"mode={md}", "sum(nuc_llfa < nuc_post - 1e-7)", int((sub["nuc_llfa"] < sub["nuc_post"] - 1.0e-7).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 4. Main Table 5 & Supp Table S4: 480-trial 4-endpoint metrics & bootstrap differences
    for ds in ("Wine", "WDBC", "Digits", "Iris"):
        for md in ("random", "moderate", "shift", "fixed"):
            sub = df_conf[(df_conf["dataset"] == ds) & (df_conf["mode"] == md)]
            pk_f = f"dataset={ds} & mode={md} & seed in 200..229"
            for col, tag, fmt in [
                ("nuc_llfa", "nuc_llfa", ".1f"),
                ("nuc_post", "nuc_post", ".1f"),
                ("llfa_sin", "sin_llfa", ".3f"),
                ("post_sin", "sin_post", ".3f"),
                ("central_ari", "cen_ari", ".3f"),
                ("llfa_ari", "llfa_ari", ".3f"),
                ("gpa_ari", "gpa_ari", ".3f"),
                ("post_ari", "post_ari", ".3f"),
                ("llfa_vs_central_ari", "llfa_vs_cen", ".3f"),
                ("post_vs_central_ari", "post_vs_cen", ".3f"),
                ("tied_ref_range", "tied_ref_range", ".3f"),
            ]:
                add(f"tab5_{ds}_{md}_{tag}", "Main Table 5 / Fig 4", ds, md, "results/llfa_v7/confirmatory_480.csv", pk_f, f"mean({col})", sub[col].mean(), fmt, "experiments/llfa_v7/paper_v7.py", cmd_paper)

            b_row = df_boot[(df_boot["cohort"] == "confirmatory_480") & (df_boot["dataset"] == ds) & (df_boot["mode"] == md) & (df_boot["comparator"] == "Post")].iloc[0]
            add(f"tab5_{ds}_{md}_diff_post", "Main Table 5 / Supp Table S4", ds, md, "results/llfa_v7/paired_bootstrap_v7.csv", f"cohort=confirmatory_480 & dataset={ds} & mode={md} & comparator=Post", "mean(llfa_ari - post_ari)", b_row["mean_diff"], "+.3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
            add(f"tab5_{ds}_{md}_ci95_low", "Main Table 5 / Supp Table S4", ds, md, "results/llfa_v7/paired_bootstrap_v7.csv", f"cohort=confirmatory_480 & dataset={ds} & mode={md} & comparator=Post", "percentile_2.5(boot_means)", b_row["ci95_low"], "+.3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
            add(f"tab5_{ds}_{md}_ci95_high", "Main Table 5 / Supp Table S4", ds, md, "results/llfa_v7/paired_bootstrap_v7.csv", f"cohort=confirmatory_480 & dataset={ds} & mode={md} & comparator=Post", "percentile_97.5(boot_means)", b_row["ci95_high"], "+.3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 5. Supp Table S2 (archive_bounds.csv) & Supp Table S3 (dev_240_audit.csv)
    for case_v, g in df_v6_bounds.groupby("case"):
        add(f"tabs2_{case_v}_bker_mean", "Supp Table S2", f"Synthetic_{case_v}", "perturbation", "results/llfa_v6/archive_bounds.csv", f"case={case_v}", "mean(Bker)", g["Bker"].mean(), ".2f", "experiments/llfa_v6/run.py", cmd_check)
        add(f"tabs2_{case_v}_sin", "Supp Table S2", f"Synthetic_{case_v}", "perturbation", "results/llfa_v6/archive_bounds.csv", f"case={case_v}", "mean(sinTheta_2)", g["sinTheta_2"].mean(), ".4f", "experiments/llfa_v6/run.py", cmd_check)
        add(f"tabs2_{case_v}_xi_mean", "Supp Table S2", f"Synthetic_{case_v}", "perturbation", "results/llfa_v6/archive_bounds.csv", f"case={case_v}", "mean(xi)", g["xi"].mean(), ".3f", "experiments/llfa_v6/run.py", cmd_check)

    for ds in ("Wine", "WDBC", "Digits", "Iris"):
        for md in ("random", "shift", "fixed"):
            sub = df_dev[(df_dev["dataset"] == ds) & (df_dev["mode"] == md)]
            add(f"tabs3_dev_{ds}_{md}_llfa_ari", "Supp Table S3", ds, md, "results/llfa_v7/dev_240_audit.csv", f"dataset={ds} & mode={md} & seed in 100..119", "mean(llfa_ari)", sub["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
            add(f"tabs3_dev_{ds}_{md}_post_ari", "Supp Table S3", ds, md, "results/llfa_v7/dev_240_audit.csv", f"dataset={ds} & mode={md} & seed in 100..119", "mean(post_ari)", sub["post_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 6. Supp Table S5: NMI/ACC & Random-Projection Shift (120 trials)
    for ds in ("Wine", "WDBC", "Digits", "Iris"):
        sub_r = df_conf[(df_conf["dataset"] == ds) & (df_conf["mode"] == "random")]
        add(f"tabs5_{ds}_rand_llfa_nmi", "Supp Table S5", ds, "random", "results/llfa_v7/confirmatory_480.csv", f"dataset={ds} & mode=random", "mean(llfa_nmi)", sub_r["llfa_nmi"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs5_{ds}_rand_llfa_acc", "Supp Table S5", ds, "random", "results/llfa_v7/confirmatory_480.csv", f"dataset={ds} & mode=random", "mean(llfa_acc)", sub_r["llfa_acc"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        sub_rp = df_rp[df_rp["dataset"] == ds]
        add(f"tabs5_{ds}_randproj_llfa_ari", "Supp Table S5", ds, "randproj_shift", "results/llfa_v7/alt_shift_randproj_120.csv", f"dataset={ds} & mode=randproj_shift", "mean(llfa_ari)", sub_rp["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs5_{ds}_randproj_post_ari", "Supp Table S5", ds, "randproj_shift", "results/llfa_v7/alt_shift_randproj_120.csv", f"dataset={ds} & mode=randproj_shift", "mean(post_ari)", sub_rp["post_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 7. Fig 3 & Supp Table S6: WDBC bandwidth interpolation & readout decoupling
    for t_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        sub_w = df_wdbc[(df_wdbc["cohort"] == "confirm_200_229") & (df_wdbc["t"] == t_val)]
        add(f"fig3a_wdbc_t{t_val:.2f}_cen", "Main Fig 3a / Supp Table S6", "WDBC", f"t={t_val:.2f}", "results/llfa_v7/wdbc_bandwidth_interp.csv", f"cohort=confirm_200_229 & t={t_val}", "mean(central_ari)", sub_w["central_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"fig3a_wdbc_t{t_val:.2f}_llfa", "Main Fig 3a / Supp Table S6", "WDBC", f"t={t_val:.2f}", "results/llfa_v7/wdbc_bandwidth_interp.csv", f"cohort=confirm_200_229 & t={t_val}", "mean(llfa_ari)", sub_w["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"fig3a_wdbc_t{t_val:.2f}_post", "Main Fig 3a / Supp Table S6", "WDBC", f"t={t_val:.2f}", "results/llfa_v7/wdbc_bandwidth_interp.csv", f"cohort=confirm_200_229 & t={t_val}", "mean(post_ari)", sub_w["post_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs6_wdbc_t{t_val:.2f}_truedeg", "Main Sec 6.4 / Supp Table S6", "WDBC", f"t={t_val:.2f}", "results/llfa_v7/wdbc_bandwidth_interp.csv", f"cohort=confirm_200_229 & t={t_val}", "mean(true_deg_ari)", sub_w["true_deg_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs6_wdbc_t{t_val:.2f}_globtrunc", "Main Sec 6.4 / Supp Table S6", "WDBC", f"t={t_val:.2f}", "results/llfa_v7/wdbc_bandwidth_interp.csv", f"cohort=confirm_200_229 & t={t_val}", "mean(global_trunc_ari)", sub_w["global_trunc_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    w_mod = df_conf[(df_conf["dataset"] == "WDBC") & (df_conf["mode"] == "moderate")]
    for col, nm in [("llfa_ari", "readout_b"), ("llfa_whiten_ari", "always_whiten"), ("llfa_trig_whiten_ari", "trig_whiten"), ("llfa_clip_ari", "always_clip"), ("llfa_trig_clip_ari", "trig_clip")]:
        add(f"fig3b_wdbc_mod_{nm}", "Main Fig 3b / Sec 6.4", "WDBC", "moderate", "results/llfa_v7/confirmatory_480.csv", "dataset=WDBC & mode=moderate", f"mean({col})", w_mod[col].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 8. Supp Table S7: Iris tied-reference sensitivity
    for sd in (107, 203):
        for ref_w in range(4):
            ir = df_iris[(df_iris["seed"] == sd) & (df_iris["ref_worker"] == ref_w)].iloc[0]
            add(f"tabs7_iris_seed{sd}_ref{ref_w}_ari", "Supp Table S7 / Main Sec 6.4", "Iris", f"shift_seed{sd}", "results/llfa_v7/iris_ref_kmeans_sensitivity.csv", f"seed={sd} & ref_worker={ref_w}", "default_ari", ir["default_ari"], ".4f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 9. Supp Table S8: Silent-loss counts & single-branch on-demand runtimes
    for md in ("random", "moderate", "shift", "fixed"):
        sub = df_conf[df_conf["mode"] == md]
        loss10 = sub["llfa_ari"] < sub["post_ari"] - 0.10
        add(f"tabs8_{md}_loss10_total", "Main Sec 6.4 / Supp Table S8", "All4", md, "results/llfa_v7/confirmatory_480.csv", f"mode={md}", "sum(llfa_ari < post_ari - 0.10)", int(loss10.sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs8_{md}_loss10_silent_orig", "Main Sec 6.4 / Fig 4b / Supp Table S8", "All4", md, "results/llfa_v7/confirmatory_480.csv", f"mode={md}", "sum((llfa_ari < post_ari - 0.10) & (alarm_orig == 0))", int((loss10 & (sub["alarm_orig"] == 0)).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs8_{md}_loss10_silent_ext", "Main Sec 6.4 / Supp Table S8", "All4", md, "results/llfa_v7/confirmatory_480.csv", f"mode={md}", "sum((llfa_ari < post_ari - 0.10) & (alarm_ext == 0))", int((loss10 & (sub["alarm_ext"] == 0)).sum()), "d", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    for md in ("random", "moderate"):
        for mth in ("always_clip_mf", "ondemand_clip_mf", "ondemand_whiten"):
            sub_od = df_time[(df_time["dataset"] == "WDBC_ondemand") & (df_time["mode"] == md) & (df_time["method"] == mth)]
            add(f"tabs8_ondemand_{md}_{mth}_ms", "Main Sec 6.4 / Supp Table S8", "WDBC", md, "results/llfa_v7/timing_and_ondemand_grid.csv", f"dataset=WDBC_ondemand & mode={md} & method={mth}", "median(ms)", sub_od["ms"].median(), ".1f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 10. Supp Table S9: Anchor sweep & r=k+2 check
    ds_k = {"Wine": 3, "WDBC": 2, "Digits": 10, "Iris": 3}
    for ds, k_v in ds_k.items():
        for mult in (1, 2, 4):
            sub_sw = df_sweep[(df_sweep["study"] == "anchor_sweep") & (df_sweep["dataset"] == ds) & (df_sweep["a"] == mult * k_v)]
            add(f"tabs9_anchor_{ds}_a{mult}k_llfa", "Supp Table S9 / Main Sec 6.5", ds, f"a={mult}k_random", "results/llfa_v7/anchor_and_rank_sweep.csv", f"study=anchor_sweep & dataset={ds} & a={mult*k_v}", "mean(llfa_ari)", sub_sw["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
            add(f"tabs9_anchor_{ds}_a{mult}k_post", "Supp Table S9 / Main Sec 6.5", ds, f"a={mult}k_random", "results/llfa_v7/anchor_and_rank_sweep.csv", f"study=anchor_sweep & dataset={ds} & a={mult*k_v}", "mean(post_ari)", sub_sw["post_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    for (ds, md, r_val), g in df_sweep[df_sweep["study"] != "anchor_sweep"].groupby(["dataset", "mode", "r"]):
        add(f"tabs9_rank_{ds}_{md}_r{int(r_val)}_b", "Supp Table S9 / Main Sec 6.4", ds, f"{md}_r={int(r_val)}", "results/llfa_v7/anchor_and_rank_sweep.csv", f"study={g['study'].iloc[0]} & dataset={ds} & mode={md} & r={int(r_val)}", "mean(llfa_ari)", g["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs9_rank_{ds}_{md}_r{int(r_val)}_whiten", "Supp Table S9 / Main Sec 6.4", ds, f"{md}_r={int(r_val)}", "results/llfa_v7/anchor_and_rank_sweep.csv", f"study={g['study'].iloc[0]} & dataset={ds} & mode={md} & r={int(r_val)}", "mean(whiten_ari)", g["whiten_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    # 11. Supp Table S10: External UCI Seeds (120 trials)
    for md in ("random", "moderate", "shift", "fixed"):
        sub_s = df_seeds[df_seeds["mode"] == md]
        add(f"tabs10_uciseeds_{md}_llfa_ari", "Main Sec 6.3 / Supp Table S10", "UCI_Seeds", md, "results/llfa_v7/large_uci_seeds_120.csv", f"dataset=UCI_Seeds & mode={md}", "mean(llfa_ari)", sub_s["llfa_ari"].mean(), ".3f", "experiments/llfa_v7/large_v7.py", cmd_large)
        add(f"tabs10_uciseeds_{md}_post_ari", "Main Sec 6.3 / Supp Table S10", "UCI_Seeds", md, "results/llfa_v7/large_uci_seeds_120.csv", f"dataset=UCI_Seeds & mode={md}", "mean(post_ari)", sub_s["post_ari"].mean(), ".3f", "experiments/llfa_v7/large_v7.py", cmd_large)

    # 12. Main Table 6 & Supp Table S11 & Table S12: Budget, Timing, USPS & Full 70k MNIST + Historical Archives
    for ds in ("Wine", "WDBC", "Digits", "Iris"):
        sub_cal = df_time[(df_time["dataset"] == ds) & (df_time["calibrate"] == 1) & (df_time["method"] == "llfa")]
        sub_tst = df_time[(df_time["dataset"] == ds) & (df_time["calibrate"] == 0) & (df_time["method"] == "llfa")]
        add(f"tab6_{ds}_llfa_test_ms", "Main Table 6 / Supp Table S11", ds, "random_test", "results/llfa_v7/timing_and_ondemand_grid.csv", f"dataset={ds} & calibrate=0 & method=llfa", "median(ms)", sub_tst["ms"].median(), ".1f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tabs11_{ds}_llfa_cal_ms", "Supp Table S11", ds, "random_calib", "results/llfa_v7/timing_and_ondemand_grid.csv", f"dataset={ds} & calibrate=1 & method=llfa", "median(ms)", sub_cal["ms"].median(), ".1f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        sub_cp = df_conf[(df_conf["dataset"] == ds) & (df_conf["mode"] == "random")]
        add(f"tab6_{ds}_capped_post_ari", "Main Table 6", ds, "random", "results/llfa_v7/confirmatory_480.csv", f"dataset={ds} & mode=random", "mean(capped_post_ari)", sub_cp["capped_post_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)
        add(f"tab6_{ds}_dml_cap_ari", "Main Table 6", ds, "random", "results/llfa_v7/confirmatory_480.csv", f"dataset={ds} & mode=random", "mean(dml_ari)", sub_cp["dml_ari"].mean(), ".3f", "experiments/llfa_v7/paper_v7.py", cmd_paper)

    for mth, g in df_usps.groupby("method"):
        add(f"tabs12_usps_{mth}_ari", "Abstract / Main Table 6 / Supp Table S12", "USPS", "random_200_209", "results/llfa_v7/large_usps_10seeds.csv", f"method={mth}", "mean(ARI)", g["ARI"].mean(), ".3f", "experiments/llfa_v7/large_v7.py", cmd_large)
        add(f"tabs12_usps_{mth}_sim_s", "Main Table 6 / Supp Table S12", "USPS", "random_200_209", "results/llfa_v7/large_usps_10seeds.csv", f"method={mth}", "mean(sim_parallel_ms)/1000", g["sim_parallel_ms"].mean() / 1000.0, ".2f", "experiments/llfa_v7/large_v7.py", cmd_large)
        add(f"tabs12_usps_{mth}_mib", "Main Sec 6.5 / Supp Table S12", "USPS", "random_200_209", "results/llfa_v7/large_usps_10seeds.csv", f"method={mth}", "mean(peak_MiB)", g["peak_MiB"].mean(), ".1f", "experiments/llfa_v7/large_v7.py", cmd_large)

    for mth, g in df_mnist.groupby("method"):
        add(f"tabs12_mnist_{mth}_ari", "Main Table 6 / Supp Table S12", "MNIST_70k", "random_200_202", "results/llfa_v7/large_mnist_full.csv", f"method={mth}", "mean(ARI)", g["ARI"].mean(), ".3f", "experiments/llfa_v7/large_v7.py", cmd_large)
        add(f"tabs12_mnist_{mth}_sim_s", "Main Table 6 / Supp Table S12", "MNIST_70k", "random_200_202", "results/llfa_v7/large_mnist_full.csv", f"method={mth}", "mean(sim_parallel_ms)/1000", g["sim_parallel_ms"].mean() / 1000.0, ".2f", "experiments/llfa_v7/large_v7.py", cmd_large)
        add(f"tabs12_mnist_{mth}_mib", "Main Sec 6.5 / Supp Table S12", "MNIST_70k", "random_200_202", "results/llfa_v7/large_mnist_full.csv", f"method={mth}", "mean(peak_MiB)", g["peak_MiB"].mean(), ".1f", "experiments/llfa_v7/large_v7.py", cmd_large)

    # Historical archive entries in Supp Table S12 and README Stage 5d memory/time ratios
    usps_hist = df_v6_main[(df_v6_main["dataset"] == "usps") & (df_v6_main["partition"] == "random")]
    for idx_u, ur in usps_hist.iterrows():
        add(f"tabs12_hist_usps_row{idx_u}_ari", "Supp Table S12", "USPS_archive", "seeds_0_9", "results/llfa_v6/archive_main.csv", f"dataset=usps & partition=random & method={ur['method']}", "ARI_mean", ur["ARI_mean"], ".3f", "experiments/llfa_v6/run.py", cmd_check)
    for idx_m, (mth, g) in enumerate(df_v6_mnist.groupby("method")):
        add(f"tabs12_hist_mnist_m{idx_m}_ari", "Supp Table S12", "MNIST_archive", "seeds_0_2", "results/llfa_v6/archive_mnist.csv", f"method={mth}", "mean(ARI)", g["ARI"].mean(), ".3f", "experiments/llfa_v6/run.py", cmd_check)

    s5_rand = df_stage5d[(df_stage5d["anchor_mode"] == "random") & (df_stage5d["N"] == 10000) & (df_stage5d["m"] == 10)]
    for idx_s, (_, sr) in enumerate(s5_rand.iterrows()):
        add(f"readme_stage5d_N10000_row{idx_s}_mb", "README Key Clarification 1", "Synthetic_N10000", "random_anchors_m10", "results/stage5d_summary.csv", f"anchor_mode=random & N=10000 & m=10 & method={sr['method']}", "peak_mb", sr["peak_mb"], ".2f", "experiments/stage5_experiments.py", cmd_check)
        add(f"readme_stage5d_N10000_row{idx_s}_ms", "README Key Clarification 1", "Synthetic_N10000", "random_anchors_m10", "results/stage5d_summary.csv", f"anchor_mode=random & N=10000 & m=10 & method={sr['method']}", "t_parallel_ms", sr["t_parallel_ms"], ".1f", "experiments/stage5_experiments.py", cmd_check)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="\n") as handle:
        wr = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    dest = root / "results_manifest.csv"
    entries = generate_full_results_manifest(root, dest)
    print(f"[PASS] Wrote {len(entries)} bidirectional claim entries to {dest}")
