"""
write_m2s_numbers.py -- writes every number quoted in Sneha's report as LaTeX macros
(paper/milestone2_sneha/numbers.tex) and builds the result tables (tab_*.tex), so the text
cannot drift from the results.

    python scripts/write_m2s_numbers.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from m2_aggregate import ci  # noqa: E402

M2S = os.path.join(ROOT, "results", "m2s")
M2 = os.path.join(ROOT, "results", "m2")
PAPER = os.path.join(ROOT, "paper", "milestone2_sneha")
ROMAN = {20: "XX", 40: "XL", 60: "LX", 100: "C", 200: "CC", 500: "D", 1000: "K"}
NAMES = {"mlp": "Mlp", "ls": "Ls", "tgls": "Tgls", "mlp_wps": "MlpW", "hybrid": "Hyb", "hybrid_wps": "HybW",
         "harm": "Harm", "harm_wps": "HarmW", "harm_nocmn": "HarmN"}
CL = ["N", "S", "V", "F"]


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    if abs(x) < 0.0005:
        return "0.000"
    return f"{x:+.3f}".replace("-", "$-$") if x < 0 else f"{x:+.3f}"


def comma(n):
    return f"{int(round(n)):,}".replace(",", "{,}")


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def main():
    S = json.load(open(os.path.join(M2S, "summary.json")))
    A = json.load(open(os.path.join(M2S, "analysis.json")))
    team = json.load(open(os.path.join(M2, "summary.json")))
    m, H = S["main"], S["harmonic"]
    allv = {**{k: m[k] for k in ("mlp", "ls", "tgls", "mlp_wps", "hybrid", "hybrid_wps")},
            **{k: H[k] for k in ("harm", "harm_wps", "harm_nocmn")}}
    mac = {}

    def put(name, val):
        mac[name] = val

    phi = S["phi_full_team"]
    put("phiFull", f3(phi))
    put("phiNine", f3(0.9 * phi))
    put("phiNineFive", f3(0.95 * phi))
    put("mlpReproDiff", f"{S['mlp_reproduces_team_random_max_abs_diff']:.0f}")
    for v, e in allv.items():
        n = NAMES[v]
        put(f"alc{n}", f3(e["alc"]["mean"]))
        put(f"alc{n}Lo", f3(e["alc"]["lo"]))
        put(f"alc{n}Hi", f3(e["alc"]["hi"]))
        put(f"alcVal{n}", f3(e["alc_val"]["mean"]))
        for b, r in ROMAN.items():
            if str(b) in e["at"]:
                put(f"f{n}{r}", f3(e["at"][str(b)]["f1"]["mean"]))
        for a, tag in ((0.8, "Eight"), (0.9, "Nine"), (0.95, "NineFive")):
            put(f"L{tag}{n}", comma(e[f"L{a}"]) if e[f"L{a}"] else "${>}1{,}000$")
    # budget from which the mean curve stays at or above the target
    B_ = np.array(m["budgets"])
    for v in ("tgls", "ls", "hybrid_wps"):
        mu = np.array(m[v]["f1_mean"])
        for a, tag in ((0.9, "Nine"), (0.95, "NineFive")):
            ok = mu >= a * phi
            stay = next((int(B_[j]) for j in range(len(B_)) if ok[j:].all()), None)
            put(f"LStay{tag}{NAMES[v]}", comma(stay) if stay else "${>}1{,}000$")
    # paired differences
    def pair(a, b, split="alc_by_seed"):
        A_, B_ = allv[a], allv[b]
        return ci(np.array(A_[split]) - np.array(B_[split]))
    for a, b, n in (("tgls", "mlp", "TgMlp"), ("ls", "mlp", "LsMlp"), ("tgls", "ls", "TgLs"),
                    ("mlp_wps", "mlp", "MlpWMlp"), ("hybrid", "mlp", "HybMlp"), ("hybrid_wps", "mlp", "HybWMlp"),
                    ("hybrid_wps", "tgls", "HybWTg"), ("hybrid_wps", "hybrid", "HybWHyb"), ("harm", "mlp", "HarmMlp"),
                    ("harm", "ls", "HarmLs"), ("harm_wps", "harm", "HarmWHarm"), ("harm", "harm_nocmn", "HarmHarmN"),
                    ("harm_nocmn", "mlp", "HarmNMlp"), ("harm_wps", "mlp", "HarmWMlp"), ("mlp_wps", "mlp", "MlpWMlpB"),
                    ("tgls", "harm_wps", "TgHarmW")):
        d, dv = pair(a, b), pair(a, b, "alc_val_by_seed")
        put(f"d{n}", sgn(d["mean"]))
        put(f"d{n}Lo", sgn(d["lo"]))
        put(f"d{n}Hi", sgn(d["hi"]))
        put(f"dVal{n}", sgn(dv["mean"]))
        put(f"dVal{n}Lo", sgn(dv["lo"]))
        put(f"dVal{n}Hi", sgn(dv["hi"]))
    for k, p in m["pairs"].items():
        if k in ("tgls-mlp", "tgls-ls", "mlp_wps-mlp"):
            put({"tgls-mlp": "winsTgMlp", "tgls-ls": "winsTgLs", "mlp_wps-mlp": "winsMlpWMlp"}[k], str(p["budgets_won"]))
    put("nBudgets", "35")
    # relative gain in ALC
    put("relGainTg", f"{100 * (m['tgls']['alc']['mean'] / m['mlp']['alc']['mean'] - 1):.0f}")
    # supervised MLP on large random label sets (team runs)
    RL = team["random_large"]
    for k, n in (("1000", "K"), ("2000", "MM"), ("5000", "VM"), ("10000", "XM"), ("16983", "Pool")):
        put(f"rl{n}", f3(RL[k]["mean"]))
    def l_large(target):
        for k in sorted(RL, key=int):
            if RL[k]["mean"] >= target:
                return comma(int(k))
        return "never"
    put("LNineMlpLarge", l_large(0.9 * phi))
    put("LNineFiveMlpLarge", l_large(0.95 * phi))
    # label equivalence
    for v, n in (("tgls", "Tg"), ("ls", "Ls"), ("hybrid_wps", "HybW")):
        for b, r in ROMAN.items():
            x = S["label_equivalence"][v].get(str(b))
            if x:
                put(f"le{n}{r}", comma(round(x["labels_needed_by_mlp"], -1) if x["labels_needed_by_mlp"] > 200
                                       else x["labels_needed_by_mlp"]))
                put(f"leRatio{n}{r}", f"{x['ratio']:.1f}")
    # per-class at 100 / 1000
    for v in ("mlp", "ls", "tgls", "hybrid_wps"):
        n = NAMES[v]
        for b, r in ((100, "C"), (1000, "K")):
            a = m[v]["at"][str(b)]
            for c in CL:
                put(f"se{c}{n}{r}", f"{a['se_' + c]['mean']:.2f}")
                put(f"ppv{c}{n}{r}", f"{a['ppv_' + c]['mean']:.2f}")
                put(f"fone{c}{n}{r}", f"{a['f1_' + c]['mean']:.2f}")
            put(f"seSTwoThreeTwo{n}{r}", f"{a['se_S_232']['mean']:.2f}")
            put(f"seSOthers{n}{r}", f"{a['se_S_not232']['mean']:.2f}")
            put(f"seFTwoOneThree{n}{r}", f"{a['se_F_213']['mean']:.2f}")
            put(f"falseAlarm{n}{r}", pct(1 - a["se_N"]["mean"], 1))
    # graph diagnostics
    g = A["graph"]
    put("crossCen", pct(g["vae_c"]["pool"]["cross_patient_edge_share"], 1))
    put("crossRaw", pct(g["vae"]["pool"]["cross_patient_edge_share"], 1))
    put("crossRatio", f"{g['vae_c']['pool']['cross_patient_edge_share'] / g['vae']['pool']['cross_patient_edge_share']:.0f}")
    put("crossHomCen", pct(g["vae_c"]["pool"]["cross_patient_homophily"], 1))
    put("crossHomRaw", pct(g["vae"]["pool"]["cross_patient_homophily"], 1))
    put("homChance", pct(g["vae_c"]["pool"]["chance"], 1))
    put("homAll", pct(g["vae_c"]["pool"]["overall"], 1))
    for c in CL:
        put(f"hom{c}Cross", pct(g["vae_c"]["pool"][f"class_{c}_cross"]))
        put(f"hom{c}Pool", pct(g["vae_c"]["pool"][f"class_{c}"]))
        put(f"hom{c}TestPool", pct(g["vae_c"]["test_to_pool"][f"class_{c}"]))
        put(f"hom{c}Within", pct(g["vae_c"]["test_within_patient"][f"class_{c}"]))
        put(f"hom{c}WithinX", pct(g["vae_c"]["test_within_patient_excl232"][f"class_{c}"]))
        put(f"hom{c}TestPoolRaw", pct(g["vae"]["test_to_pool"][f"class_{c}"]))
    # error structure
    for b, r in (("100", "C"), ("1000", "K")):
        for base, n in (("ls", "Ls"), ("mlp", "Mlp")):
            s = A["errors"][b]["structure"][base]
            put(f"err{n}{r}", comma(s["errors"]))
            put(f"iso{n}{r}", comma(s["isolated"]))
            put(f"isoShare{n}{r}", pct(s["isolated"] / s["errors"]))
            put(f"clu{n}{r}", comma(s["clustered"]))
            put(f"fixIso{n}{r}", pct(s["fixed_isolated"] / s["isolated"]))
            put(f"fixClu{n}{r}", pct(s["fixed_clustered"] / s["clustered"]))
            put(f"newErr{n}{r}", comma(s["new_errors"]))
            net = s["fixed_isolated"] + s["fixed_clustered"] - s["new_errors"]
            put(f"netFix{n}{r}", comma(net))
            put(f"netFixPct{n}{r}", pct(net / s["errors"]))
            nb = s["new_errors_by_true_class"]
            put(f"newErrS{n}{r}", comma(nb[1]))
            put(f"newErrSShare{n}{r}", pct(nb[1] / max(sum(nb), 1)))
            fb = s["fixed_by_true_class"]
            put(f"fixedN{n}{r}", comma(fb[0]))
            put(f"fixedS{n}{r}", comma(fb[1]))
            put(f"fixedNShare{n}{r}", pct(fb[0] / max(sum(fb), 1)))
        pe = A["errors"][b]["per_patient_errors_mean"]
        d = np.array(pe["tgls"]) - np.array(pe["ls"])
        put(f"tgFewerPatients{ROMAN[int(b)]}", str(int((d < 0).sum())))
        put(f"tgMorePatients{ROMAN[int(b)]}", str(int((d > 0).sum())))
        d = np.array(pe["tgls"]) - np.array(pe["mlp"])
        put(f"tgVsMlpFewerPatients{ROMAN[int(b)]}", str(int((d < 0).sum())))
    # worked example
    for p in (233,):
        E = np.load(os.path.join(M2S, f"example_{p}.npz"))
        y = E["y"]
        put("exPatient", str(p))
        put("exBeats", comma(len(y)))
        put("exV", comma((y == 2).sum()))
        put("exErrMlp", comma((E["mlp"] != y).sum()))
        put("exErrLs", comma((E["ls"] != y).sum()))
        put("exErrTg", comma((E["tgls"] != y).sum()))
        put("exFaLs", comma(((y == 0) & (E["ls"] != 0)).sum()))
        put("exFaTg", comma(((y == 0) & (E["tgls"] != 0)).sum()))
    # ablations
    Ab = S["ablations"]
    put("ablDefTg", f3(Ab["default"]["tgls"]["mean_f1"]["mean"]))
    put("ablDefLs", f3(Ab["default"]["ls"]["mean_f1"]["mean"]))
    for tag, n in (("abl_unbalanced", "Unbal"), ("abl_rawcodes", "Raw"), ("abl_alpha0.9", "AlphaLo"),
                   ("abl_alpha0.999", "AlphaHi"), ("abl_k5", "KLo"), ("abl_k20", "KHi"), ("abl_beta0.5", "BetaLo"),
                   ("abl_beta0.99", "BetaHi")):
        e = Ab[tag]["tgls"]
        put(f"abl{n}", f3(e["mean_f1"]["mean"]))
        put(f"abl{n}D", sgn(e["d_mean_f1"]["mean"]))
        put(f"abl{n}DLo", sgn(e["d_mean_f1"]["lo"]))
        put(f"abl{n}DHi", sgn(e["d_mean_f1"]["hi"]))
    # active learning + TGLS
    for strat, n in (("entropy", "Ent"), ("alq_lam0", "Lam"), ("bald", "Bald")):
        e = S["preview"][strat]
        for v in ("mlp", "tgls", "hybrid_wps", "ls"):
            put(f"alc{n}{NAMES[v]}", f3(e[v]["alc"]["mean"]))
            put(f"f{n}{NAMES[v]}C", f3(e[v]["at"]["100"]["f1"]["mean"]))
            put(f"f{n}{NAMES[v]}K", f3(e[v]["at"]["1000"]["f1"]["mean"]))
            for a, tag in ((0.9, "Nine"), (0.95, "NineFive")):
                put(f"L{tag}{n}{NAMES[v]}", comma(e[v][f"L{a}"]) if e[v][f"L{a}"] else "${>}1{,}000$")
        for pk, pn in (("tgls-mlp", "TgMlp"), ("hybrid_wps-mlp", "HybWMlp")):
            d = e["pairs"][pk]["dalc"]
            put(f"d{n}{pn}", sgn(d["mean"]))
            put(f"d{n}{pn}Lo", sgn(d["lo"]))
            put(f"d{n}{pn}Hi", sgn(d["hi"]))
    best = S["preview"]["alq_lam0"]["tgls"]["alc"]["mean"]
    put("gainCombined", f3(best - m["mlp"]["alc"]["mean"]))
    put("gainAcq", f3(S["preview"]["alq_lam0"]["mlp"]["alc"]["mean"] - m["mlp"]["alc"]["mean"]))
    put("gainSsl", f3(m["tgls"]["alc"]["mean"] - m["mlp"]["alc"]["mean"]))
    put("gainSum", f3(S["preview"]["alq_lam0"]["mlp"]["alc"]["mean"] - m["mlp"]["alc"]["mean"]
                      + m["tgls"]["alc"]["mean"] - m["mlp"]["alc"]["mean"]))
    put("alcTeamAlq", f3(team["runs"]["vae_c|alq"]["alc"]["mean"]))
    put("alcTeamBest", f3(max(team["runs"][k]["alc"]["mean"] for k in team["runs"] if k.startswith("vae_c|"))))
    # all pool labels
    full = json.load(open(os.path.join(M2S, "full.json")))
    for v in ("mlp", "mlp_wps", "ls", "tgls", "hybrid", "hybrid_wps"):
        put(f"full{NAMES[v]}", f3(S["full"][v]["test"]["mean"]))
        put(f"fullVal{NAMES[v]}", f3(S["full"][v]["val"]["mean"]))
    d = ci([r["test"]["mlp_wps"]["macro_f1"] - r["test"]["mlp"]["macro_f1"] for r in full])
    put("dFullMlpW", sgn(d["mean"]))
    put("dFullMlpWLo", sgn(d["lo"]))
    put("dFullMlpWHi", sgn(d["hi"]))
    dv = ci([r["val"]["mlp_wps"]["macro_f1"] - r["val"]["mlp"]["macro_f1"] for r in full])
    put("dFullValMlpW", sgn(dv["mean"]))
    put("dFullTgLs", sgn(S["full"]["tgls"]["test"]["mean"] - S["full"]["ls"]["test"]["mean"]))
    # timing
    import glob
    sec_main = [r["seconds"] for f in glob.glob(os.path.join(M2S, "main__seed*.json")) for r in json.load(open(f))["curve"]]
    sec_g = [r["seconds"] for f in glob.glob(os.path.join(M2S, "abl_k20__seed*.json")) +
             glob.glob(os.path.join(M2S, "abl_unbalanced__seed*.json")) for r in json.load(open(f))["curve"]]
    put("secBudget", f"{np.mean(sec_main):.1f}")
    T = json.load(open(os.path.join(M2S, "timing.json")))
    put("secBudgetGraph", f"{T['graph_learner_s']:.1f}")
    put("secGraphBuild", f"{T['graph_build_s']:.0f}")
    # data sizes
    put("nPool", "42{,}458")
    put("nTest", "49{,}661")
    put("nVal", "8{,}511")

    with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
        fh.write("% generated by scripts/write_m2s_numbers.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(len(mac), "macros")

    # ---------------- tables ----------------
    def L(e, a):
        return comma(e[f"L{a}"]) if e[f"L{a}"] else "${>}$1k"

    rows = [("MLP, supervised only (team baseline)", "mlp", None),
            ("Harmonic functions, no class balancing", "harm_nocmn", "mlp"),
            ("Harmonic functions + class mass normalisation", "harm", "mlp"),
            ("\\quad + within-patient spreading", "harm_wps", "mlp"),
            ("Pool spreading (TGLS stages 1--2)", "ls", "mlp"),
            ("\\textbf{TGLS} (stages 1--3)", "tgls", "mlp"),
            ("MLP + within-patient spreading", "mlp_wps", "mlp"),
            ("Hybrid (MLP and pool spreading averaged)", "hybrid", "mlp"),
            ("\\quad + within-patient spreading", "hybrid_wps", "mlp")]
    out = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
           "& \\multicolumn{3}{c}{learning-curve area (ALC)} & \\multicolumn{3}{c}{macro-F1 with $B$ labels} & \\multicolumn{2}{c}{labels to target} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-9}",
           "Learner (same random labels) & test [95\\% CI] & $\\Delta$ vs MLP [95\\% CI] & val & 20 & 100 & 1,000 & $L_{0.9}$ & $L_{0.95}$ \\\\",
           "\\midrule"]
    for lab, v, ref in rows:
        e = allv[v]
        if ref:
            d = pair(v, ref)
            dd = f"{sgn(d['mean'])} [{sgn(d['lo'])}, {sgn(d['hi'])}]"
        else:
            dd = "--"
        bold = v == "tgls"
        cell = lambda s: f"\\textbf{{{s}}}" if bold else s  # noqa: E731
        out.append(f"{lab} & {cell(f3(e['alc']['mean']))} [{f3(e['alc']['lo'])}, {f3(e['alc']['hi'])}] & {dd} & "
                   f"{f3(e['alc_val']['mean'])} & {f3(e['at']['20']['f1']['mean'])} & {f3(e['at']['100']['f1']['mean'])} & "
                   f"{f3(e['at']['1000']['f1']['mean'])} & {L(e, 0.9)} & {L(e, 0.95)} \\\\")
        if v in ("mlp", "harm_wps", "tgls"):
            out.append("\\addlinespace[2pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_main.tex"), "w").write("\n".join(out) + "\n")

    # per-class
    out = ["\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
           "& & N & \\multicolumn{2}{c}{S} & \\multicolumn{2}{c}{V} & \\multicolumn{2}{c}{F} & & \\\\",
           "\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
           "$B$ & Learner & Se & Se & +P & Se & +P & Se & +P & macro-F1 & S-beat Se, rec.\\ 232 / others \\\\", "\\midrule"]
    for b in ("100", "1000"):
        for v, lab in (("mlp", "MLP"), ("ls", "Pool spreading"), ("tgls", "\\textbf{TGLS}"), ("hybrid_wps", "Hybrid + WPS")):
            a = m[v]["at"][b]
            out.append(f"{comma(int(b)) if v == 'mlp' else ''} & {lab} & {a['se_N']['mean']:.2f} & {a['se_S']['mean']:.2f} & "
                       f"{a['ppv_S']['mean']:.2f} & {a['se_V']['mean']:.2f} & {a['ppv_V']['mean']:.2f} & "
                       f"{a['se_F']['mean']:.2f} & {a['ppv_F']['mean']:.2f} & {a['f1']['mean']:.3f} & "
                       f"{a['se_S_232']['mean']:.2f} / {a['se_S_not232']['mean']:.2f} \\\\")
        if b == "100":
            out.append("\\addlinespace[3pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_class.tex"), "w").write("\n".join(out) + "\n")

    # ablations
    rows = [("Default: $k=10$, $\\alpha=0.99$, $\\beta=0.9$, balanced seeds, centred codes", None),
            ("$\\alpha=0.9$ (shorter walks over the pool graph)", "abl_alpha0.9"),
            ("$\\alpha=0.999$ (longer walks)", "abl_alpha0.999"),
            ("$\\beta=0$ (no within-patient stage; pool spreading)", "ls"),
            ("$\\beta=0.5$", "abl_beta0.5"),
            ("$\\beta=0.99$", "abl_beta0.99"),
            ("$k=5$ neighbours", "abl_k5"),
            ("$k=20$ neighbours", "abl_k20"),
            ("Unit seeds instead of class-balanced ($Y_{ik}=1$)", "abl_unbalanced"),
            ("Raw VAE codes (no patient centring)", "abl_rawcodes")]
    out = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
           "TGLS variant (one change at a time) & mean F1, 5 budgets & $\\Delta$ vs default [95\\% CI] & F1@100 & F1@1,000 \\\\",
           "\\midrule"]
    base = Ab["default"]["tgls"]
    for lab, tag in rows:
        if tag is None:
            e = base
            out.append(f"{lab} & {f3(e['mean_f1']['mean'])} & -- & {f3(e['f1_100']['mean'])} & {f3(e['f1_1000']['mean'])} \\\\")
        elif tag == "ls":
            e = Ab["default"]["ls"]
            # paired difference LS - TGLS over the 5 budgets, from the main runs
            budgets = Ab["budgets"]
            Bm = m["budgets"]
            idx = [Bm.index(b) for b in budgets]
            runs = {}
            for s in range(5):
                r = json.load(open(os.path.join(M2S, f"main__seed{s}.json")))["curve"]
                runs[s] = np.mean([r[j]["test"]["ls"]["macro_f1"] - r[j]["test"]["tgls"]["macro_f1"] for j in idx])
            d = ci(list(runs.values()))
            out.append(f"{lab} & {f3(e['mean_f1']['mean'])} & {sgn(d['mean'])} [{sgn(d['lo'])}, {sgn(d['hi'])}] & "
                       f"{f3(e['f1_100']['mean'])} & {f3(e['f1_1000']['mean'])} \\\\")
        else:
            e = Ab[tag]["tgls"]
            d = e["d_mean_f1"]
            out.append(f"{lab} & {f3(e['mean_f1']['mean'])} & {sgn(d['mean'])} [{sgn(d['lo'])}, {sgn(d['hi'])}] & "
                       f"{f3(e['f1_100']['mean'])} & {f3(e['f1_1000']['mean'])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_ablation.tex"), "w").write("\n".join(out) + "\n")

    # all pool labels
    out = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", "All \\nPool{} pool labels & test & val \\\\", "\\midrule"]
    for v, lab in (("mlp", "MLP"), ("mlp_wps", "MLP + within-patient spreading"), ("ls", "Pool spreading"),
                   ("tgls", "TGLS"), ("hybrid", "Hybrid"), ("hybrid_wps", "Hybrid + WPS")):
        e = S["full"][v]
        out.append(f"{lab} & {f3(e['test']['mean'])} & {f3(e['val']['mean'])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_full.tex"), "w").write("\n".join(out) + "\n")
    print("tables written")


if __name__ == "__main__":
    main()
