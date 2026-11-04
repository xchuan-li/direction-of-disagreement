"""E22 · E21 re-check judgement: T1, T2, L1, L2 and validity from B18d9 section 4 (each of the two datasets must satisfy them)."""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    text = json.load(open(os.path.join(OUT, "e21_text.json")))
    res = {}
    ok = True
    for name in ("prob2022", "quant2021"):
        t = text[name]
        tr = json.load(open(os.path.join(OUT, f"e21_train_{name}.json")))["rows"]
        by = {c: sorted([r for r in tr if r["corpus"] == c], key=lambda r: r["seed"]) for c in ("R", "N", "M", "U")}
        rmn = [r["rsa"] - n["rsa"] for r, n in zip(by["R"], by["N"])]
        J = dict(
            T1=dict(R=t["R"], p=t["p_R"], pass_=t["p_R"] < .05),
            T2=dict(RmN=t["T2_stat"], p=t["T2_p"], pass_=bool(t["T2_stat"] > 0 and t["T2_p"] < .01)),
            L1=dict(n_sig=sum(r["p"] < .05 for r in by["R"]), R_range=[min(r["rsa"] for r in by["R"]), max(r["rsa"] for r in by["R"])],
                    R_mean=float(np.mean([r["rsa"] for r in by["R"]]))),
            L2=dict(n_pos=int(sum(x > 0 for x in rmn)), RmN_range=[float(min(rmn)), float(max(rmn))], RmN_mean=float(np.mean(rmn))),
            validity=dict(M_sig=sum(r["p"] < .05 for r in by["M"]), U_sig=sum(r["p"] < .05 for r in by["U"]),
                          M_range=[min(r["rsa"] for r in by["M"]), max(r["rsa"] for r in by["M"])],
                          U_range=[min(r["rsa"] for r in by["U"]), max(r["rsa"] for r in by["U"])]),
            descriptive=dict(text_N_mean=t["N_mean"], text_RmN=t["RmN"], text_M=t["M"], inconsistency=t["inconsistency"],
                             N_trained_sig=sum(r["p"] < .05 for r in by["N"]),
                             N_trained_range=[min(r["rsa"] for r in by["N"]), max(r["rsa"] for r in by["N"])],
                             excess_R_median=float(np.median([r["excess"] for r in by["R"]])),
                             K=t["K"], info={k: v for k, v in t["info"].items() if k not in ("vocab",)}))
        J["L1"]["pass_"] = J["L1"]["n_sig"] >= 8
        J["L2"]["pass_"] = J["L2"]["n_pos"] >= 8
        J["validity"]["pass_"] = J["validity"]["M_sig"] <= 2 and J["validity"]["U_sig"] <= 2
        if "estimation_reference" in t:
            J["estimation_reference"] = t["estimation_reference"]
        J["pass_all"] = all(J[k]["pass_"] for k in ("T1", "T2", "L1", "L2", "validity"))
        ok = ok and J["pass_all"]
        res[name] = J
    res["confirmed"] = bool(ok)
    json.dump(res, open(os.path.join(OUT, "e21_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
