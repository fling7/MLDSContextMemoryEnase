"""Turn results/*.json into LaTeX table rows and number macros (results/tex/)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TEX = RES / "tex"


def pct(x):
    return f"{100 * x:.0f}"


def main():
    r1 = json.load(open(RES / "rq1_scenarios.json"))
    r2 = json.load(open(RES / "rq2_tokens.json"))
    r2s = json.load(open(RES / "rq2_scaling.json"))
    r3 = json.load(open(RES / "rq3_mutation.json"))
    r4 = json.load(open(RES / "rq4_evolution.json"))
    short = {"s1_architecture": "S1", "s2_requirements": "S2", "s3_security": "S3"}

    # Table: scenario characteristics
    rows = []
    for r in r1:
        t = r["types"]
        rows.append(f'{short[r["scenario"]]} & {r["turns"]} & {r["operations"]} & {r["elements"]} & '
                    f'{r["live_elements"]} & {r["links"]} & {r["supersessions"]} & {r["contradictions"]} & '
                    f'{r["probes"]} \\\\')
    (TEX / "tab_scenarios.tex").write_text("\n".join(rows) + "\n")

    # Table: tokens
    rows = []
    for k, v in r2.items():
        rows.append(f'{short[k]} & {v["cum_user"]:,} & {v["mean_patch"]:.0f} & {v["final_snapshot"]:,} & '
                    f'{100 * v["median_patch_ratio"]:.1f} & {v["cum_snapshot"]:,} & {v["cum_patch"]:,} & '
                    f'{100 * v["saving"]:.1f} \\\\')
    (TEX / "tab_tokens.tex").write_text("\n".join(rows).replace(",", "{,}") + "\n")

    # Table: mutation analysis
    rows = []
    for row in r3["table"]:
        ev = row["eventual_V4"]
        rows.append(f'{row["class"]} & {row["name"]} & {row["n"]} & ' +
                    " & ".join(pct(row[f"V{l}"]) for l in (1, 2, 3, 4, 5)) + f' & {pct(ev)} \\\\')
    o, m = r3["overall"], r3["macro"]
    rows.append("\\midrule")
    rows.append(f'\\multicolumn{{2}}{{l}}{{All mutants (pooled)}} & {r3["n"]:,} & ' +
                " & ".join(pct(o[f"V{l}"]) for l in (1, 2, 3, 4, 5)) + f' & {pct(o["eventual_V4"])} \\\\')
    rows.append(f'\\multicolumn{{2}}{{l}}{{Mean over classes}} & -- & ' +
                " & ".join(pct(m[f"V{l}"]) for l in (1, 2, 3, 4, 5)) + ' & -- \\\\')
    (TEX / "tab_mutation.tex").write_text("\n".join(rows).replace("1,555", "1{,}555") + "\n")

    # numbers
    f = r2s["final"]
    mm = r2s["final_minmax"]
    tot_ops = sum(r["operations"] for r in r1)
    tot_el = sum(r["elements"] for r in r1)
    nums = {
        "totOps": tot_ops, "totElements": tot_el, "totLinks": sum(r["links"] for r in r1),
        "totProbes": sum(r["probes"] for r in r1),
        "nMutants": r3["n"],
        "scaleCumPatch": f"{f['cum_patch'] / 1000:.1f}k", "scaleCumSnap": f"{f['cum_snapshot'] / 1e6:.2f}M",
        "scaleSnap": f"{f['snapshot'] / 1000:.1f}k", "scaleCkpt": f"{f['ckpt_context'] / 1000:.1f}k",
        "scaleElements": f"{f['elements']:.0f}",
        "scaleSaving": f"{100 * (1 - f['cum_patch'] / f['cum_snapshot']):.1f}",
        "deckCore": r4["decks"]["core"]["with_protocol"], "deckAll": r4["decks"]["core+req+sec"]["with_protocol"],
        "deckReq": r4["decks"]["core+req"]["with_protocol"], "deckSec": r4["decks"]["core+sec"]["with_protocol"],
    }
    print(json.dumps(nums, indent=1))
    print(json.dumps(mm))
    for k in ("tab_scenarios", "tab_tokens", "tab_mutation"):
        print(f"--- {k}")
        print((TEX / f"{k}.tex").read_text())


if __name__ == "__main__":
    main()
