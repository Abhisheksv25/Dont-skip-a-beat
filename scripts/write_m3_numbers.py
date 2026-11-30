"""
write_m3_numbers.py -- every number in the Milestone 3 report, as LaTeX macros
(paper/milestone3/numbers.tex), plus the result tables (paper/milestone3/tab_*.tex).

    python scripts/write_m3_numbers.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M3 = os.path.join(ROOT, "results", "m3")
PAPER = os.path.join(ROOT, "paper", "milestone3")
RC = {"random": "Rand", "entropy": "Ent", "alq_lam0": "Bald", "entropy_cov": "EntCov", "graph": "Graph",
      "hybrid": "Hyb"}
LC = {"mlp": "Mlp", "tgls": "Tg", "hybrid_wps": "Hw", "ls": "Ls"}
RULE_NAME = {"random": "random", "entropy": "entropy", "alq_lam0": "BALD with coverage",
             "entropy_cov": "entropy with coverage", "graph": "graph entropy with coverage",
             "hybrid": "hybrid entropy with coverage"}
LEARNER_NAME = {"mlp": "the MLP", "tgls": "TGLS", "hybrid_wps": "the hybrid with stage 3"}
CL = ["N", "S", "V", "F"]
ROMAN = {20: "XX", 40: "XL", 100: "C", 200: "CC", 500: "D", 1000: "K"}


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    if abs(x) < 0.0005:
        return "0.000"
    return f"{x:+.3f}".replace("-", "$-$")


def comma(n):
    return f"{int(round(n)):,}".replace(",", "{,}")


def main():
    S = json.load(open(os.path.join(M3, "summary.json")))
    T, C = S["test"], S["cv"]
    fr, fv = S["final"]
    mac = {}

    def put(k, v):
        mac[k] = v

    put("phiFull", f3(S["phi_full"]))
    put("phiNine", f3(0.9 * S["phi_full"]))
    put("reproDiff", f"{S['repro_max_abs_diff']:.0f}")
    put("finalRuleName", RULE_NAME[fr])
    put("finalLearnerName", LEARNER_NAME[fv])
    put("finalCvAlc", f3(S["choice"]["cv_alc"]))
    rk = S["choice"]["ranking"]
    put("cvSecondName", f"{RULE_NAME[rk[1][1]]} with {LEARNER_NAME[rk[1][2]]}")
    put("cvSecondAlc", f3(rk[1][0]))
    put("cvSpearman", f"{S['cv_test_spearman']:.2f}" if S["cv_test_spearman"] is not None else "--")
    # RR weight CV
    rr = json.load(open(os.path.join(M3, "rr_cv.json")))
    B = rr["budgets"]
    lb = np.log(B)

    def f1c(Cm):
        Cm = np.array(Cm, float)
        tp = np.diag(Cm)
        p, t = Cm.sum(0), Cm.sum(1)
        pr = np.divide(tp, p, out=np.zeros(4), where=p > 0)
        rc = np.divide(tp, t, out=np.zeros(4), where=t > 0)
        f = np.divide(2 * pr * rc, pr + rc, out=np.zeros(4), where=(pr + rc) > 0)
        return f.mean(), rc
    for w, name in (("1.0", "One"), ("2.0", "Two"), ("3.0", "Three")):
        d = rr["conf"][w]
        a = [np.trapezoid([f1c(np.sum(d[f"{s}|{b}"], 0))[0] for b in B], lb) / (lb[-1] - lb[0]) for s in rr["seeds"]]
        put(f"rrAlc{name}", f3(np.mean(a)))
        put(f"rrSeS{name}", f"{np.mean([f1c(np.sum(d[f'{s}|1000'], 0))[1][1] for s in rr['seeds']]):.2f}")
    # ALC tables
    for r in RC:
        for v in ("mlp", "tgls", "hybrid_wps"):
            if r in T and v in T[r]:
                e = T[r][v]
                put(f"alcT{RC[r]}{LC[v]}", f3(e["alc"]["mean"]))
                put(f"alcT{RC[r]}{LC[v]}Lo", f3(e["alc"]["lo"]))
                put(f"alcT{RC[r]}{LC[v]}Hi", f3(e["alc"]["hi"]))
                put(f"alcV{RC[r]}{LC[v]}", f3(e["alc_val"]["mean"]))
                for b, rm in ROMAN.items():
                    put(f"f{RC[r]}{LC[v]}{rm}", f3(e["at"][str(b)]["macro_f1"]["mean"]))
                for a, tag in ((0.9, "Nine"), (0.95, "NineFive")):
                    put(f"L{tag}{RC[r]}{LC[v]}", comma(e[f"L{a}"]) if e[f"L{a}"] else "${>}1{,}000$")
                    put(f"Lstay{tag}{RC[r]}{LC[v]}", comma(e[f"Lstay{a}"]) if e[f"Lstay{a}"] else "${>}1{,}000$")
            if r in C and v in C[r]:
                put(f"alcC{RC[r]}{LC[v]}", f3(C[r][v]["alc"]))
        if r in T:
            put(f"nS{RC[r]}D", comma(T[r]["rare_at_500"][1]))
            put(f"nF{RC[r]}D", comma(T[r]["rare_at_500"][3]))
            put(f"nV{RC[r]}D", comma(T[r]["rare_at_500"][2]))
    put("gainAcq", sgn(T["alq_lam0"]["mlp"]["alc"]["mean"] - T["random"]["mlp"]["alc"]["mean"]))
    put("gainLearner", sgn(T["random"]["tgls"]["alc"]["mean"] - T["random"]["mlp"]["alc"]["mean"]))
    put("gainSum", sgn(T["alq_lam0"]["mlp"]["alc"]["mean"] + T["random"]["tgls"]["alc"]["mean"] - 2 * T["random"]["mlp"]["alc"]["mean"]))
    test_rank = sorted([(T[r][v]["alc"]["mean"], r, v) for r in T for v in ("mlp", "tgls", "hybrid_wps")], reverse=True)
    put("finalTestRank", str([(r, v) for _, r, v in test_rank].index((fr, fv)) + 1))
    put("topTestAlc", f3(test_rank[0][0]))
    put("topTestName", f"{RULE_NAME[test_rank[0][1]]} with {LEARNER_NAME[test_rank[0][2]]}")
    phi = S["phi_full"]
    mu = np.array(T[fr][fv]["f1_mean"])
    bud = [20 + 20 * i for i in range(25)] + [550 + 50 * i for i in range(10)]
    ok = mu >= phi
    put("finalStaysFull", comma(next((bud[j] for j in range(len(bud)) if ok[j:].all()), 0)))
    put("finalFirstFull", comma(bud[int(np.argmax(ok))]))
    put("alcFinal", f3(T[fr][fv]["alc"]["mean"]))
    put("alcFinalLo", f3(T[fr][fv]["alc"]["lo"]))
    put("alcFinalHi", f3(T[fr][fv]["alc"]["hi"]))
    put("alcValFinal", f3(T[fr][fv]["alc_val"]["mean"]))
    for b, rm in ROMAN.items():
        put(f"fFinal{rm}", f3(T[fr][fv]["at"][str(b)]["macro_f1"]["mean"]))
    for a, tag in ((0.9, "Nine"), (0.95, "NineFive")):
        e = T[fr][fv]
        put(f"L{tag}Final", comma(e[f"L{a}"]) if e[f"L{a}"] else "${>}1{,}000$")
        put(f"Lstay{tag}Final", comma(e[f"Lstay{a}"]) if e[f"Lstay{a}"] else "${>}1{,}000$")
    # paired comparisons
    names = {("random", "mlp"): "Rand", ("alq_lam0", "mlp"): "Abh", ("entropy", "mlp"): "Ent",
             ("random", "tgls"): "Sne"}
    for key, d in S["paired_seed"].items():
        a, b = key.split("-")
        a, b = tuple(a.split(":")), tuple(b.split(":"))
        if a == (fr, fv) and b in names:
            tag = f"Fin{names[b]}"
        else:
            tag = f"{RC[a[0]]}{LC[a[1]]}V{RC[b[0]]}{LC[b[1]]}"
        bt = S["boot_patient"][key]
        for k, val in (("", d["test"]["mean"]), ("Lo", d["test"]["lo"]), ("Hi", d["test"]["hi"])):
            put(f"d{tag}{k}", sgn(val))
        for k, val in (("", bt["mean"]), ("Lo", bt["lo"]), ("Hi", bt["hi"])):
            put(f"b{tag}{k}", sgn(val))
        put(f"dv{tag}", sgn(d["val"]["mean"]))
        put(f"dv{tag}Lo", sgn(d["val"]["lo"]))
        put(f"dv{tag}Hi", sgn(d["val"]["hi"]))
    # noise
    npath = os.path.join(M3, "noise_eval.json")
    if os.path.exists(npath):
        R = json.load(open(npath))

        def nf(rule, learner, cond, budget=1000):
            v = [r["macro_f1"] for r in R if r["rule"] == rule and r["learner"] == learner and r["cond"] == cond
                 and r["budget"] == budget]
            return float(np.mean(v)) if v else float("nan")
        for (r, v), tag in ((("random", "mlp"), "RandMlp"), (("alq_lam0", "mlp"), "BaldMlp"),
                            (("random", "tgls"), "RandTg"), ((fr, fv), "Final"), (("hybrid", "ls"), "HybLs"),
                            (("hybrid", "tgls"), "HybTg"), (("hybrid", "mlp"), "HybMlp"),
                            (("hybrid", "mlp_wps"), "HybMlpW"), (("hybrid", "hybrid_wps"), "HybHw"),
                            (("entropy", "mlp"), "EntMlp"), (("alq_lam0", "tgls"), "BaldTg")):
            put(f"nz{tag}Clean", f3(nf(r, v, "clean")))
            for kind in ("bw", "ma", "em"):
                for snr, sn in ((24, "XXIV"), (12, "XII"), (6, "VI"), (0, "Zero")):
                    put(f"nz{tag}{kind.capitalize()}{sn}", f3(nf(r, v, f"{kind}_{snr}")))
        # within-patient stage as label-space denoiser: gain of stage 3 at em 0 dB vs clean
        for base, sm, tag in (("ls", "tgls", "Ls"), ("mlp", "mlp_wps", "Mlp")):
            g_clean = nf(fr, sm, "clean") - nf(fr, base, "clean")
            g_em = nf(fr, sm, "em_0") - nf(fr, base, "em_0")
            put(f"nzFin{tag}Clean", f3(nf(fr, base, "clean")))
            put(f"nzFin{tag}EmZero", f3(nf(fr, base, "em_0")))
            put(f"nzFin{tag}SmClean", f3(nf(fr, sm, "clean")))
            put(f"nzFin{tag}SmEmZero", f3(nf(fr, sm, "em_0")))
            put(f"wpsGain{tag}Clean", sgn(g_clean))
            put(f"wpsGain{tag}EmZero", sgn(g_em))
    # explanation
    epath = os.path.join(M3, "explain.json")
    if os.path.exists(epath):
        E = json.load(open(epath))
        put("exBudget", str(E["budget"]))
        for c, tag in zip(E["cases"], ("A", "B", "C")):
            put(f"ex{tag}Rec", str(c["patient"]))
            put(f"ex{tag}Share", f"{100 * c['exemplars'][0]['share']:.0f}\\%")
            put(f"ex{tag}Nninety", str(c["n90"]))
            put(f"ex{tag}Top", str(c["exemplars"][0]["patient"]))
        fe = E["flag_errors"]
        put("exMedTopCorrect", f"{fe['median_top1_correct']:.2f}")
        put("exMedTopWrong", f"{fe['median_top1_wrong']:.2f}")
    with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
        fh.write("% generated by scripts/write_m3_numbers.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(len(mac), "macros")

    # --------------------------------------------------------------- main table
    rows = [(("random", "mlp"), "Random", "MLP", "team baseline (M2)"),
            (("alq_lam0", "mlp"), "BALD + coverage", "MLP", "Abhishek's best (M2)"),
            (("entropy", "mlp"), "Entropy", "MLP", "Abhishek, large budgets (M2)"),
            (("random", "tgls"), "Random", "TGLS", "Sneha's best (M2)"),
            (("alq_lam0", "tgls"), "BALD + coverage", "TGLS", "open-loop combination"),
            (("entropy", "hybrid_wps"), "Entropy", "Hybrid + WPS", "open-loop combination"),
            (("graph", "tgls"), "Graph entropy + cov.", "TGLS", "new (M3)"),
            (("hybrid", "tgls"), "Hybrid entropy + cov.", "TGLS", "new (M3)"),
            (("hybrid", "hybrid_wps"), "Hybrid entropy + cov.", "Hybrid + WPS", "new (M3)")]
    if (fr, fv) not in [r[0] for r in rows]:
        rows.append(((fr, fv), RULE_NAME[fr], fv, "final"))
    base = T["random"]["mlp"]
    out = ["\\begin{tabular}{@{}lllccccccc@{}}", "\\toprule",
           "& & & \\multicolumn{2}{c}{ALC (20--1,000 labels)} & & \\multicolumn{2}{c}{macro-F1 at} & & \\\\",
           "\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}",
           "Labels chosen by & Learner & Origin & test [95\\% CI] & CV (DS1) & val & 100 & 1,000 & $L_{0.9}$ & S\\,/\\,F at 500 \\\\",
           "\\midrule"]
    for (r, v), rn, ln, orig in rows:
        if r not in T or v not in T[r]:
            continue
        e = T[r][v]
        bold = (r, v) == (fr, fv)
        cell = (lambda x: f"\\textbf{{{x}}}") if bold else (lambda x: x)
        cvv = f3(C[r][v]["alc"]) if r in C and v in C[r] else "--"
        L9 = comma(e["L0.9"]) if e["L0.9"] else "${>}$1k"
        out.append(f"{cell(rn)} & {cell(ln)} & {orig} & {cell(f3(e['alc']['mean']))} {{\\scriptsize[{f3(e['alc']['lo'])}, {f3(e['alc']['hi'])}]}} & "
                   f"{cvv} & {f3(e['alc_val']['mean'])} & {f3(e['at']['100']['macro_f1']['mean'])} & "
                   f"{f3(e['at']['1000']['macro_f1']['mean'])} & {L9} & "
                   f"{T[r]['rare_at_500'][1]:.0f}\\,/\\,{T[r]['rare_at_500'][3]:.0f} \\\\")
        if (r, v) in (("entropy", "mlp"), ("random", "tgls"), ("entropy", "hybrid_wps")):
            out.append("\\addlinespace[2pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_main.tex"), "w").write("\n".join(out) + "\n")

    # --------------------------------------------------------------- per-class table
    cfgs = [(("random", "mlp"), "Random + MLP"), (("alq_lam0", "mlp"), "BALD + cov. + MLP"),
            (("random", "tgls"), "Random + TGLS"), ((fr, fv), "\\textbf{Final}")]
    out = ["\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
           "& & N & \\multicolumn{2}{c}{S} & \\multicolumn{2}{c}{V} & \\multicolumn{2}{c}{F} & & \\\\",
           "\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
           "Labels & Pipeline & Se & Se & +P & Se & +P & Se & +P & macro-F1 & false alarms \\\\", "\\midrule"]
    for b in ("100", "1000"):
        for (r, v), name in cfgs:
            a = T[r][v]["at"][b]
            out.append(f"{comma(int(b)) if name.startswith('Random + MLP') else ''} & {name} & {a['se_N']['mean']:.2f} & "
                       f"{a['se_S']['mean']:.2f} & {a['ppv_S']['mean']:.2f} & {a['se_V']['mean']:.2f} & "
                       f"{a['ppv_V']['mean']:.2f} & {a['se_F']['mean']:.2f} & {a['ppv_F']['mean']:.2f} & "
                       f"{a['macro_f1']['mean']:.3f} & {100 * (1 - a['se_N']['mean']):.1f}\\% \\\\")
        if b == "100":
            out.append("\\addlinespace[3pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(PAPER, "tab_class.tex"), "w").write("\n".join(out) + "\n")
    print("tables written")


if __name__ == "__main__":
    main()
