"""Tables, figures and numbers of report/report.tex, computed from the team's data.

Usage (from the repo root, 230P environment plus matplotlib):
    python report/build_report.py <handoff folder with data/event_panel.parquet> [results/data] [--lang zh]

Writes report/tables/*.tex, report/figures/*.pdf and report/numbers.json. Nothing here is typed by
hand into the report: every table is \\input and every figure is drawn from these numbers.
The panel is licensed data and stays outside git; only aggregates are written.

Part 1  the tone-change long-short portfolio, with one shortcut removed at a time
Part 2  what the profit is made of (explainability): return pieces, legs, speaker groups, quintiles,
        double sorts on the reaction so far, example positions
Part 3  FinBERT, the Loughran-McDonald dictionary and Qwen on the same press releases, alone and jointly
Part 3b FinBERT and the dictionary on the same calls (needs data/dictionary_call_counts.parquet in the
        handoff folder: `newsalpha call-dictionary --turns <interim/turns_clean> --out <that file>`)
Part 4  the release study (results/runs/.../ablation.json): shorts and longs per rung
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsalpha.evaluation.metrics import deflated_sharpe  # noqa: E402

HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
TEST, VAL = pd.Timestamp("2024-04-01"), pd.Timestamp("2020-01-01")
GROUPS = {
    "prepared remarks": "d_tone_prep",
    "answers": "d_tone_ans",
    "analyst questions": "d_tone_q",
}
N_TRIALS = 100  # every call-strategy variant tried: first write-up (30), entry clocks, 40 designs, fitted models; see 3.5
BLUE, ORANGE, AQUA, INK, GREY, LIGHT = (
    "#119da0",  # teal: with ORANGE passes the palette checks (lightness, chroma, colour-blind separation)
    "#d9742b",
    "#6a5acd",
    "#172949",  # navy, the report's text colour
    "#52627b",
    "#e3ecee",
)
NUM: dict = {}
LANG = "en"
# Chinese labels for report_zh.tex (python report/build_report.py <handoff> --lang zh). Numbers are identical.
ZH = {
    "Specification": "设定", "2020-01 to 2024-03": "2020-01 至 2024-03", "2024-04 to 2026-11": "2024-04 至 2026-11", "All": "全期",
    "Break-even": "盈亏平衡", "As first reported": "初稿原样", "Raw returns (P\\&L not winsorised)": "原始收益（盈亏不缩尾）",
    "Signal scaled on the trailing 90 days": "信号用过去 90 天标准化", "Entry only once the scored transcript exists": "打分所用文字稿出现后才入场",
    "Legs matched on call timing": "多空两边按电话会时段配对", "Call timing": "电话会时段", "Calls": "场数", "Prelim.": "初稿", "Final": "终稿",
    "Lag (h)": "滞后（时）", "Hold (h)": "持有（时）", "Entry $+15$ min": "会后 15 分钟入场", "Strict entry": "严格入场",
    "Before the open": "盘前", "During the session": "盘中", "After the close": "盘后", "Year": "年份", "Days": "天数", "Clock": "入场时钟",
    "Long leg": "多头", "Short leg": "空头", "Signal built from": "信号来源", "Strict, without this group": "严格入场，去掉该组",
    "Prepared remarks": "管理层陈述", "Answers": "管理层回答", "Analyst questions": "分析师提问", "Average of the three": "三组平均",
    "Sorted first on": "先按此变量分组", "Low third": "低三分之一", "Middle third": "中三分之一", "High third": "高三分之一",
    "Reaction before entry": "入场前的价格反应", "Earnings surprise (to 2025)": "盈利意外（至 2025 年）", "Stock": "股票", "Side": "方向",
    "Signal $s$": "信号 $s$", "Reaction so far (\\%)": "已有反应（\\%）", "Position return (\\%)": "仓位收益（\\%）", "Short": "空", "Long": "多",
    "Score": "读数", "Before the call $d^{LS}$": "电话会之前 $d^{LS}$", "After the call $r^{A}$": "会后 $r^{A}$",
    "FinBERT, narrative": "FinBERT，叙述部分", "FinBERT, management quotes": "FinBERT，管理层引语", "Dictionary (LM) tone": "词典（LM）语气",
    "Qwen, good minus negative": "Qwen，利好减利空", "Qwen, P(beat)": "Qwen，P(超预期)", "Qwen, guidance raised minus lowered": "Qwen，指引上调减下调",
    "Earnings surprise (SUE)": "盈利意外（SUE）", "$d^{LS}$: before the call": "$d^{LS}$：电话会之前", "$d^{SA}$: call start to entry": "$d^{SA}$：会议开始至入场",
    "$r^{A}$: after call": "$r^{A}$：会后", "$+5$ days": "$+5$ 日", "$+20$ days": "$+20$ 日", "Press release: narrative tone": "新闻稿：叙述语气",
    "Press release: quote tone": "新闻稿：引语语气", "Call: prepared-remarks tone": "电话会：陈述语气", "Call: answers tone": "电话会：回答语气",
    "Call: analyst-question tone": "电话会：提问语气", "Change in prepared-remarks tone": "陈述语气的变化", "Change in answers tone": "回答语气的变化",
    "Change in question tone": "提问语气的变化", "Call minus press-release tone": "电话会减新闻稿语气", "Model": "模型", "Press narrative": "新闻稿叙述",
    "Press quotes": "新闻稿引语", "Prepared tone": "陈述语气", "$\\Delta$ prepared": "$\\Delta$ 陈述", "$\\Delta$ answers": "$\\Delta$ 回答",
    "$\\Delta$ questions": "$\\Delta$ 提问", "M1: numbers, reaction, controls": "M1：数字、已有反应、控制变量", "M2: + press-release tone": "M2：+ 新闻稿语气",
    "M3: + call tone": "M3：+ 电话会语气", "M4: + change in call tone": "M4：+ 电话会语气变化", "Sample": "样本", "Events": "事件数",
    "$\\Delta$ prepared-remarks tone": "$\\Delta$ 陈述语气", "All events": "全部事件", "Strict clock: entry after the final transcript": "严格时钟：终稿出现后入场",
    "Press release filed before entry": "入场前新闻稿已报备", "2020 onward": "2020 年起", "April 2024 onward": "2024 年 4 月起",
    "Calls before the open": "盘前电话会", "Calls after the close": "盘后电话会", "All events, 2018--2025": "全部事件，2018--2025",
    "Test period, April 2024 on": "测试期，2024 年 4 月起",
    "Return piece": "收益分段", "Entry once a first transcript exists": "第一份文字稿出现后入场",
    "Design (one change from the reported design per row)": "设计（每行相对报告中的设计只改一处）", "Validation, 10 bp": "验证期，10 bp", "Test, 10 bp": "测试期，10 bp", "Test, 5 bp": "测试期，5 bp",
    "The reported design": "报告中的设计", "Drop calls held during the session": "去掉盘中电话会", "Weight positions by inverse volatility": "按波动率倒数加权",
    "1. FinBERT tone change (reported)": "1. FinBERT 语气变化（报告中的）", "2. Three readers $-$ reaction": "2. 三位读者 $-$ 已有反应",
    "3. Weighted speaker groups": "3. 发言者组加权", "4. Three readers, hedging $-$ reaction": "4. 三位读者、不确定性词 $-$ 已有反应",
    "5. FinBERT and call $-$ release tone": "5. FinBERT 与电话会 $-$ 新闻稿语气", "Trading rule": "交易规则", "All calls": "全部电话会",
    "Without calls during the session": "去掉盘中电话会", "Equal weights": "等权", "Inverse-volatility weights": "波动率倒数加权",
    "To next close": "到下一收盘", "+5 days": "再持有 5 天",
    "Once the final transcript exists (strict, main)": "终稿出现后（严格，主结论）", "Once a first transcript exists (assumes equal tone)": "第一份文字稿出现后（假设语气相同）",
    "Strict, legs matched on call timing": "严格，多空按电话会时段配对", "15 minutes after the call (upper bound)": "会后 15 分钟，不管有无文字稿（上限）", "Entry": "入场时刻",
    "Strict (main)": "严格（主结论）", "First transcript (assumes equal tone)": "第一份文字稿（假设语气相同）", "Per position, bp": "每个仓位，bp",
    "Annual, gross, \\%": "年化，扣成本前，\\%", "Annual, net, \\%": "年化，扣成本后，\\%", "Sharpe, net": "夏普，扣成本后", "Max drawdown, \\%": "最大回撤，\\%", "Positions/year": "每年仓位数", "Common sample": "共同样本",
    "All, gross": "全期，扣成本前", "Cost": "成本", "All, net": "全期，扣成本后", "SR, net": "夏普，扣成本后", "DSR, net": "折减夏普，扣成本后",
    "Quoted cost": "报价成本", "round-trip cost per position, bp (diamond: quoted spread)": "每仓位往返成本（bp；菱形：实测报价价差）",
    "Hold five more days": "多持有五天", "FinBERT tone change (the reported design)": "FinBERT 语气变化（报告中的设计）", "Three readers, minus the reaction so far": "三位读者，减去已有的价格反应",
    "Speaker groups weighted by past rank correlation": "按过去的秩相关给发言者组加权", "Three readers and hedging words, minus the reaction": "三位读者加不确定性词汇，减去反应",
    "FinBERT and call-minus-press-release tone": "FinBERT 加电话会减新闻稿语气", "Best of the 40 on validation": "验证期 40 种里最好的", "Weakest reaction": "价格反应最弱", "Middle": "居中", "Strongest reaction": "价格反应最强",
    "Tone change: lowest third": "语气变化：最低三分之一", "Tone change: highest third": "语气变化：最高三分之一", "To 2024-03": "至 2024-03", "From 2024-04": "2024-04 起", "Reader of the calls": "电话会的读者", "Alone": "单独", "Jointly": "联合", "Strict, test period": "严格入场，测试期",
    "FinBERT sentence tone": "FinBERT 句子语气", "Both readers agree": "两位读者一致",
    "Signal": "信号", "Daily rank IC": "日度秩 IC", "Long-short, bp/day": "多空，bp/天", "Sharpe, 10 bp": "夏普，10 bp", "Reader of the prepared remarks": "管理层陈述的读者",
    "Language model, net P(good)": "语言模型，净利好概率", "Strict clock, $r^{A_f}$": "严格时钟，$r^{A_f}$",
    "First transcript, $r^{P}$": "第一份文字稿时钟，$r^{P}$", "Long-short, net bp/day": "多空，扣成本后 bp/天", "Slope: model": "斜率：模型", "Slope: average": "斜率：简单平均",
    "Plain average of three tone changes (the reported signal)": "三个语气变化的简单平均（报告中的信号）", "Ridge on FinBERT sentence embeddings": "岭回归，FinBERT 句向量",
    "Ridge on nine call features": "岭回归，九个电话会特征", "Gradient-boosted trees on nine call features": "梯度提升树，九个电话会特征",
    "Slope on $r^{A_f}$": "对 $r^{A_f}$ 的斜率", "Entry $+15$ min} & ": "会后 15 分钟} & ", "Strict entry: bp per day ($t$), then full-period ratios": "严格入场：bp/天（$t$），以及全样本期的比率",
    # figures
    "long-short return, bps per day": "多空收益（基点/天）", "0  as first\nreported": "0  初稿\n原样", "1  raw\nreturns": "1  原始\n收益",
    "2  trailing\nscaling": "2  滚动\n标准化", "3  strict\nclock": "3  严格\n文字稿时钟", "4  legs matched\non timing": "4  多空\n按时段配对",
    "cumulative long-short return, %": "累计多空收益（%）", "  test period": "  测试期", "  entry 15 min\n  after the call": "  会后 15 分钟\n  入场",
    "  entry once the scored\n  transcript exists": "  打分所用文字稿\n  出现后入场", "entry 15 min after the call": "会后 15 分钟入场",
    "entry once the scored transcript exists": "打分所用文字稿出现后入场",
    "5  first\ntranscript": "5  第一份\n文字稿时钟", "  entry once a first\n  transcript exists": "  第一份文字稿\n  出现后入场",
    "entry once a first transcript exists": "第一份文字稿出现后入场", "assumed cost per position, bp": "假设的每仓位成本（bp）",
    "Sharpe ratio after costs": "扣除成本后的夏普比率", "First transcript": "第一份文字稿", "Method": "方法", "Strict clock": "严格时钟", "First-transcript clock": "第一份文字稿时钟",
    "Pooled regression, day fixed effects: slope ($t$)": "合并回归，含交易日固定效应：斜率（$t$）", "Fama--MacBeth: mean daily slope ($t$)": "Fama--MacBeth：逐日斜率的均值（$t$）",
    "Fama--MacBeth with surprise and reaction (to 2025)": "Fama--MacBeth，加入盈利意外和已有反应（至 2025 年）", "Daily rank correlation: mean ($t$)": "日度秩相关：均值（$t$）",
    "Permutation test of the slope: $p$-value": "斜率的置换检验：$p$ 值", "Permutation test of the long-short return: value; $p$-value": "多空收益的置换检验：数值；$p$ 值",
    "1\nmost negative\ntone change": "1\n语气变化\n最负",
    "5\nmost positive\ntone change": "5\n语气变化\n最正", "post-call return minus the\nsame-day average, bps": "会后收益减当日平均（基点）",
    "FinBERT narrative": "FinBERT 叙述", "FinBERT quotes": "FinBERT 引语", "Dictionary tone": "词典语气", "Qwen good - neg.": "Qwen 利好减利空",
    "Qwen P(beat)": "Qwen P(超预期)", "Qwen guidance": "Qwen 指引", "No information\n(drift only)": "无信息\n（仅漂移）", "B0\nprices": "B0\n价格",
    "B1\n+ surprise": "B1\n+ 盈利意外", "B2\n+ dictionary": "B2\n+ 词典", "B3\n+ LLM": "B3\n+ 语言模型", "shorts": "空头",
    "longs (implied)": "多头（推算）", "return per trade at bid/ask, bps": "每笔收益（买卖价成交，基点）",
}  # fmt: skip


def tr(s):
    return ZH.get(s, s) if LANG == "zh" and isinstance(s, str) else s


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cbd8df", "axes.linewidth": 0.6, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": GREY, "text.color": INK,
    "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 150,
})  # fmt: skip


# ---------------------------------------------------------------------------------- helpers
def winsor(s: pd.Series, p: float = 0.01) -> pd.Series:
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def trailing(df: pd.DataFrame, col: str, fn, days: int = 90, min_obs: int = 200) -> pd.Series:
    """fn of `col` over the calls dated in the `days` before each call's own day (never the same day)."""
    v = df[["call_date", col]].dropna().sort_values("call_date")
    dates = v["call_date"].to_numpy()
    vals = v[col].to_numpy()
    out = {}
    for day in np.unique(df["call_date"].to_numpy()):
        lo, hi = (
            np.searchsorted(dates, day - np.timedelta64(days, "D")),
            np.searchsorted(dates, day),
        )
        out[day] = fn(vals[lo:hi]) if hi - lo >= min_obs else np.nan
    return df["call_date"].map(out)


def trailing_z(df: pd.DataFrame, col: str) -> pd.Series:
    return ((df[col] - trailing(df, col, np.mean)) / trailing(df, col, np.std)).clip(-4, 4)


def trailing_positions(df: pd.DataFrame, sig: str) -> pd.Series:
    lo = trailing(df, sig, lambda x: np.quantile(x, 0.2))
    hi = trailing(df, sig, lambda x: np.quantile(x, 0.8))
    pos = pd.Series(0.0, index=df.index)
    pos[df[sig] >= hi] = 1.0
    pos[df[sig] <= lo] = -1.0
    return pos


def quarter_positions(df: pd.DataFrame, sig: str) -> pd.Series:
    """The first write-up's rule: breakpoints of the previous calendar quarter."""
    pos = pd.Series(0.0, index=df.index)
    bp = df.groupby("q")[sig].quantile([0.2, 0.8]).unstack()
    for q, g in df.groupby("q"):
        if q - 1 not in bp.index or bp.loc[q - 1].isna().any():
            continue
        pos.loc[g.index[g[sig] >= bp.loc[q - 1, 0.8]]] = 1.0
        pos.loc[g.index[g[sig] <= bp.loc[q - 1, 0.2]]] = -1.0
    pos[df[sig].isna()] = 0.0
    return pos


def daily_ls(df, mask, pos, ret, matched=False, min_calls=5) -> pd.Series:
    """Long-minus-short return in bps per exit day; both legs must be present that day."""
    d = df[mask].assign(pos=pos[mask])
    d = d[d[ret].notna()]
    d = d[d.groupby("day1")[ret].transform("count") >= min_calls]
    d = d[d["pos"] != 0]
    keys = ["day1", "timing"] if matched else ["day1"]
    cell = d.groupby([*keys, "pos"])[ret].mean().unstack()
    if not {-1.0, 1.0} <= set(cell.columns):
        return pd.Series(dtype=float)
    cell = cell.dropna(subset=[-1.0, 1.0])
    ls = (cell[1.0] - cell[-1.0]) * 100
    return ls.groupby("day1").mean() if matched else ls


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 else float("nan")


def stats(ls: pd.Series) -> dict:
    if len(ls) < 20:
        return {"days": len(ls)}
    years = (ls.index.max() - ls.index.min()).days / 365.25
    ann = np.sqrt(len(ls) / years)
    return {
        "days": len(ls), "gross": ls.mean(), "t": tstat(ls), "hit": 100 * (ls > 0).mean(),
        "sr0": ls.mean() / ls.std(ddof=1) * ann, "sr10": (ls - 20).mean() / ls.std(ddof=1) * ann,
        "sr20": (ls - 40).mean() / ls.std(ddof=1) * ann, "dsr10": deflated_sharpe(ls - 20, N_TRIALS),
        "dsr20": deflated_sharpe(ls - 40, N_TRIALS), "breakeven": ls.mean() / 2,
    }  # fmt: skip


def bt(s: dict) -> str:
    return f"{s['gross']:.0f} ({s['t']:.1f})" if "gross" in s else "--"


def head_cell(c: str) -> str:
    """A header cell in white bold; a \\multicolumn keeps its span."""
    c = c.strip()
    if not c:
        return ""
    if c.startswith("\\multicolumn"):
        k = c.index("{", c.index("}{") + 2)  # the brace that opens the third argument
        return c[: k + 1] + "\\hd{" + c[k + 1 : -1] + "}}"
    return f"\\hd{{{c}}}"


def lead_number(cell) -> float | None:
    """The first number in a table cell, e.g. 0.16 in '+0.16 (5.7)' or -0.08 in '$-$0.08 ($-$1.0)'."""
    m = re.match(r"\s*([+-]?\d+(?:\.\d+)?)", str(cell).replace("$-$", "-").replace("$", ""))
    return float(m.group(1)) if m else None


def bold_best(rows: list, cols: list[int]) -> list:
    """Bold the best (largest) value of each listed column among the body rows."""
    rows = [list(r) if r != "mid" else r for r in rows]
    for c in cols:
        vals = [lead_number(r[c]) for r in rows if r != "mid"]
        top = max((v for v in vals if v is not None), default=None)
        for r in rows:
            if r != "mid" and top is not None and lead_number(r[c]) == top:
                r[c] = f"\\textbf{{{r[c]}}}"
    return rows


def table(
    name: str,
    header: list[str],
    rows: list[list],
    align: str,
    pre: str = "",
    best: list[int] | None = None,
) -> None:
    """Header rows on navy with white text, body rows banded. The `% toprule` style comments are read by
    build_html.py, which turns them back into rules for pandoc. `best`: columns whose best value is bold."""
    rows = bold_best(rows, best) if best else rows
    for k, v in ZH.items():  # the group header line of a table is free text
        pre = pre.replace(k, v) if LANG == "zh" and len(k) > 12 else pre
    lines = [
        f"\\rowcolors{{{3 if pre else 2}}}{{band}}{{white}}",
        f"\\begin{{tabular}}{{{align}}}",
        "% toprule",
    ]
    if pre:
        cells, rules = pre.split("\\\\", 1)
        lines.append(
            "\\rowcolor{navy} " + " & ".join(head_cell(c) for c in cells.split("&")) + " \\\\"
        )
        lines.append("\\arrayrulecolor{white}" + rules.strip() + "\\arrayrulecolor{black}")
    lines += [
        "\\rowcolor{navy} " + " & ".join(head_cell(str(tr(h))) for h in header) + " \\\\",
        "% midrule",
    ]
    lines += [
        (" & ".join(str(tr(c)) for c in r) + " \\\\")
        if r != "mid"
        else "\\arrayrulecolor{rule}\\hline\\arrayrulecolor{black}"
        for r in rows
    ]
    lines += ["% bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def save(fig, name: str) -> None:
    if LANG == "zh":
        fig.canvas.draw()
        for t in fig.findobj(matplotlib.text.Text):
            if t.get_text() in ZH:
                t.set_text(ZH[t.get_text()])
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fe_ols(d, y, xs, fe="day1"):
    """OLS with day fixed effects; t-statistics clustered by firm and by day (Cameron, Gelbach, Miller)."""
    d = d.dropna(subset=[y, *xs, fe, "permno"])
    d = d[d.groupby(fe)[y].transform("size") > 1]
    yv = (d[y] - d.groupby(fe)[y].transform("mean")).to_numpy(float)
    xv = (d[xs] - d.groupby(fe)[xs].transform("mean")).to_numpy(float)
    inv = np.linalg.pinv(xv.T @ xv)
    b = inv @ xv.T @ yv
    e = yv - xv @ b

    def meat(g):
        s = pd.DataFrame(xv * e[:, None]).groupby(g.to_numpy()).sum().to_numpy()
        return s.T @ s

    g1, g2 = d["permno"], d[fe].astype(str)
    v = inv @ (meat(g1) + meat(g2) - meat(g1.astype(str) + "|" + g2)) @ inv
    return pd.Series(b, xs), pd.Series(b / np.sqrt(np.clip(np.diag(v), 0, None)), xs), len(d)


# ---------------------------------------------------------------------------------- part 1

QUOTES = (
    "alpaca_quotes.csv"  # in the handoff data folder; bid/ask from Alpaca (SIP NBBO), not in git
)


def add_costs(df: pd.DataFrame, handoff: Path) -> None:
    """Round-trip cost of each call position in bp: the quoted half-spread at entry plus the quoted
    half-spread at exit (close of day1), for each entry clock. Quotes are the first consolidated
    quote at or after the end of the entry bar (and at 15:59 ET for the exit). Calls without a usable
    quote get the median cost of their call-timing class and year; NUM records the coverage."""
    f = handoff / "data" / QUOTES
    if not f.exists():  # the copy kept in the repository
        f = HERE.parent / "results" / "data" / QUOTES
    NUM["costs_measured"] = f.exists()
    if not f.exists():
        for c in ("c_A", "c_Af", "c_P"):
            df[c] = 10.0
        return
    q = pd.read_csv(f, dtype={"symbol": str, "at_utc": str})
    q = q[(q["status"] == "ok") & (q["bid"] > 0) & (q["ask"] > q["bid"])]
    q["hs"] = (q["ask"] - q["bid"]) / (q["ask"] + q["bid"]) * 1e4  # half-spread in bp of the mid
    q = q[q["hs"] < 250]  # a quote wider than 5% is a stale or crossed book, not a price
    hs = q.drop_duplicates(["symbol", "at_utc"]).set_index(["symbol", "at_utc"])["hs"]
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    key = lambda t: (pd.to_datetime(t, utc=True) + pd.Timedelta(seconds=59)).dt.strftime(fmt)  # noqa: E731
    ex = (pd.to_datetime(df["day1"]).dt.tz_localize("America/New_York") + pd.Timedelta(hours=15, minutes=59)).dt.tz_convert("UTC").dt.strftime(fmt)  # fmt: skip

    def look(t: pd.Series) -> pd.Series:
        return pd.Series(
            hs.reindex(list(zip(df["symbol"], t, strict=True))).to_numpy(), index=df.index
        )

    h_x, h_a, h_af = look(ex), look(key(df["ts_A"])), look(key(df["ts_Af"]))
    yr = pd.to_datetime(df["call_date"]).dt.year
    for c, v in {"c_A": h_a + h_x, "c_Af": h_af + h_x}.items():
        fill = v.groupby([df["timing"], yr]).transform("median").fillna(v.median())
        df[c + "_q"] = v.notna()
        df[c] = v.fillna(fill)
    pre = df["first_prelim_utc"] <= df["ts_A"]
    df["c_P"] = np.where(pre, df["c_A"], df["c_Af"])
    df["c_P_q"] = np.where(pre, df["c_A_q"], df["c_Af_q"])
    NUM["quotes"] = {"rows": len(q), "median_half_spread": float(q["hs"].median())}


def net_ls(df: pd.DataFrame, mask, pos, ret: str, cost: str, matched: bool = False) -> pd.Series:
    """Daily long-short return after each position pays its own round-trip cost."""
    df["_net"] = df[ret] - pos * df[cost] / 100
    return daily_ls(df, mask, pos, "_net", matched)


def net_stats(ls: pd.Series) -> dict:
    years = (ls.index.max() - ls.index.min()).days / 365.25
    return {"net": float(ls.mean()), "t_net": float(tstat(ls)),
            "sr_net": float(ls.mean() / ls.std(ddof=1) * np.sqrt(len(ls) / years)),
            "dsr_net": float(deflated_sharpe(ls, N_TRIALS))}  # fmt: skip


def portfolio(df: pd.DataFrame) -> dict:
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    df["sig_orig"] = pd.concat(
        [winsor(df[k].astype(float)).groupby(df["q"]).transform(z) for k in GROUPS.values()], axis=1
    ).mean(axis=1, skipna=False)
    for k in GROUPS.values():
        df["z_" + k] = trailing_z(df, k)
    df["sig"] = df[["z_" + k for k in GROUPS.values()]].mean(axis=1, skipna=False)
    df["r_A_w"] = winsor(df["r_A"].astype(float))
    po, pr = quarter_positions(df, "sig_orig"), trailing_positions(df, "sig")
    df["pos"] = pr
    periods = {"val": (df["call_date"] >= VAL) & (df["call_date"] < TEST), "test": df["call_date"] >= TEST,
               "all": df["call_date"] >= VAL}  # fmt: skip
    steps = [
        ("0", "As first reported", po, "r_A_w", False),
        ("1", "Raw returns (P\\&L not winsorised)", po, "r_A", False),
        ("2", "Signal scaled on the trailing 90 days", pr, "r_A", False),
        ("3", "Entry only once the scored transcript exists", pr, "r_Af", False),
        ("4", "Legs matched on call timing", pr, "r_Af", True),
    ]
    res = {
        k: {p: stats(daily_ls(df, m, pos, ret, mt)) for p, m in periods.items()}
        for k, _, pos, ret, mt in steps
    }
    # the entry a trader with a transcript feed has: 15 minutes after the call when a preliminary
    # transcript was already out, otherwise when the final one appears. Scores are from the final copy.
    df["r_P"] = np.where(df["first_prelim_utc"] <= df["ts_A"], df["r_A"], df["r_Af"])
    res["P"] = {p: stats(daily_ls(df, m, pr, "r_P")) for p, m in periods.items()}
    for p, m in periods.items():
        ls = daily_ls(df, m, pr, "r_P")
        yrs = (ls.index.max() - ls.index.min()).days / 365.25
        res["P"][p]["sr5"] = float((ls - 10).mean() / ls.std(ddof=1) * np.sqrt(len(ls) / yrs))
        res["P"][p]["sr10_period"] = float(
            (ls - 20).mean() / ls.std(ddof=1) * np.sqrt(len(ls) / yrs)
        )
    NUM["prelim_share"] = float((df["first_prelim_utc"] <= df["ts_A"])[df["r_A"].notna()].mean())
    NUM["steps"] = res
    # one row per entry clock; bold: the best value per column among the clocks that enter only once a
    # transcript exists. The loose clock is shown last, as an upper bound that cannot be realised.
    cost_of = {
        "2": ("r_A", "c_A", False),
        "3": ("r_Af", "c_Af", False),
        "4": ("r_Af", "c_Af", True),
        "P": ("r_P", "c_P", False),
    }
    for k, (ret, cst, mt) in cost_of.items():
        for p, m in periods.items():
            res[k][p] |= net_stats(net_ls(df, m, pr, ret, cst, mt))
        x = df[periods["all"] & (pr != 0) & df[ret].notna()]
        res[k]["all"]["cost"] = float(x[cst].mean())
        res[k]["all"]["quoted_share"] = float(x[cst + "_q"].mean()) if cst + "_q" in x else 0.0
    spec = [("3", "Once the final transcript exists (strict, main)"), ("4", "Strict, legs matched on call timing"),
            ("P", "Once a first transcript exists (assumes equal tone)"), ("2", "15 minutes after the call (upper bound)")]  # fmt: skip
    fmt = [lambda r: bt(r["val"]), lambda r: bt(r["test"]), lambda r: bt(r["all"]), lambda r: f"{r['all']['cost']:.0f}",
           lambda r: f"{r['all']['net']:.0f} ({r['all']['t_net']:.1f})", lambda r: f"{r['all']['sr_net']:.2f}",
           lambda r: f"{r['all']['dsr_net']:.2f}", lambda r: f"{r['all']['breakeven']:.0f}"]  # fmt: skip
    rows = []
    for k, lab in spec:
        cells = [f(res[k]) for f in fmt]
        cells = [f"\\textbf{{{c}}}" for c in cells] if k == "3" else cells
        rows += (["mid"] if k == "P" else []) + [[lab, *cells]]
    table("audit", ["Entry", "2020-01 to 2024-03", "2024-04 to 2026-11", "All, gross", "Cost", "All, net", "SR, net", "DSR, net", "Break-even"],
          rows, "lrrrrrrrr")  # fmt: skip

    # cumulative long-short return, three clocks
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    a = daily_ls(df, periods["all"], pr, "r_A").cumsum() / 100
    b = daily_ls(df, periods["all"], pr, "r_Af").cumsum() / 100
    c = daily_ls(df, periods["all"], pr, "r_P").cumsum() / 100
    ax.plot(a.index, a.values, color=GREY, lw=1.6)
    ax.plot(c.index, c.values, color=ORANGE, lw=1.6)
    ax.plot(b.index, b.values, color=BLUE, lw=1.6)
    ax.text(c.index[-1], c.values[-1], "  entry once a first\n  transcript exists", color=ORANGE, va="top", fontsize=7.5)  # fmt: skip
    ax.axvline(TEST, color="#cbd8df", lw=0.8)
    ax.text(TEST, ax.get_ylim()[1] * 0.97, "  test period", fontsize=7.5, color=GREY, va="top")
    ax.text(
        a.index[-1],
        a.values[-1],
        "  entry 15 min\n  after the call",
        color=GREY,
        va="bottom",
        fontsize=7.5,
    )
    ax.text(
        b.index[-1],
        b.values[-1],
        "  entry once the scored\n  transcript exists",
        color=BLUE,
        va="center",
        fontsize=7.5,
    )
    ax.set_ylabel("cumulative long-short return, %")
    ax.set_xlim(a.index[0], a.index[-1] + pd.Timedelta(days=760))
    ax.set_xticks(
        [pd.Timestamp(f"{y}-01-01") for y in range(2021, 2027)], [str(y) for y in range(2021, 2027)]
    )
    ax.grid(axis="x", visible=False)
    save(fig, "cumulative")
    NUM["cum_end"] = {
        "loose": float(a.iloc[-1]),
        "strict": float(b.iloc[-1]),
        "first": float(c.iloc[-1]),
    }

    # Sharpe ratio after costs as a function of the assumed cost, three clocks, full period
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    costs = np.arange(0, 41)
    curve = {}
    for ret, col, lab in [("r_A", GREY, "entry 15 min after the call"), ("r_P", ORANGE, "entry once a first transcript exists"),
                          ("r_Af", BLUE, "entry once the scored transcript exists")]:  # fmt: skip
        ls = daily_ls(df, periods["all"], pr, ret)
        ann = np.sqrt(len(ls) / ((ls.index.max() - ls.index.min()).days / 365.25))
        sr = (ls.mean() - 2 * costs) / ls.std(ddof=1) * ann
        ax.plot(costs, sr, color=col, lw=1.6)
        ax.text(costs[-1] + 0.6, sr[-1], lab, color=col, fontsize=7.5, va="center")
        be = ls.mean() / 2
        ax.plot([be], [0], "o", color=col, ms=4)
        cst = {"r_A": "c_A", "r_P": "c_P", "r_Af": "c_Af"}[ret]
        mc = float(df.loc[periods["all"] & (pr != 0) & df[ret].notna(), cst].mean())
        ax.plot(
            [mc], [(ls.mean() - 2 * mc) / ls.std(ddof=1) * ann], "D", color=col, ms=4, mfc="white"
        )
        ax.text(be, -0.12, f"{be:.0f}", color=col, fontsize=7.5, ha="center", va="top")
        curve[ret] = {
            "sr0": float(sr[0]),
            "sr5": float(sr[5]),
            "sr10": float(sr[10]),
            "breakeven": float(be),
            "measured_cost": mc,
        }
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("round-trip cost per position, bp (diamond: quoted spread)")
    ax.set_ylabel("Sharpe ratio after costs")
    ax.set_xlim(0, 62)
    ax.set_xticks(np.arange(0, 41, 5))
    ax.grid(axis="x", visible=False)
    save(fig, "cost_curve")
    NUM["cost_curve"] = curve

    # by call timing
    x = df.dropna(subset=["ts_A"])
    final_before = (x["first_final_utc"] <= x["ts_A"]).groupby(x["timing"]).mean()
    prelim_before = (x["first_prelim_utc"] <= x["ts_A"]).groupby(x["timing"]).mean()
    hold = ((x["ts_E"] - x["ts_A"]).dt.total_seconds() / 3600).groupby(x["timing"]).median()
    lag = ((x["ts_Af"] - x["ts_A"]).dt.total_seconds() / 3600).groupby(x["timing"]).median()
    names = {
        "before_open": "Before the open",
        "intraday": "During the session",
        "after_close": "After the close",
    }
    rows, tm_res = [], {}
    for tm, lab in names.items():
        m = periods["all"] & (df["timing"] == tm)
        la, st = (
            stats(daily_ls(df, m, pr, "r_A", min_calls=1)),
            stats(daily_ls(df, m, pr, "r_Af", min_calls=1)),
        )
        tm_res[tm] = {"loose": la, "strict": st, "final_before": float(final_before[tm]), "prelim_before": float(prelim_before[tm]),
                      "hold_h": float(hold[tm]), "lag_h": float(lag[tm]), "calls": int((df["timing"] == tm).sum())}  # fmt: skip
        rows.append([lab, f"{tm_res[tm]['calls']:,}", f"{100 * prelim_before[tm]:.0f}\\%", f"{100 * final_before[tm]:.1f}\\%",
                     f"{lag[tm]:.1f}", f"{hold[tm]:.1f}", bt(la), bt(st), f"{st['breakeven']:.0f}",
                     f"{df.loc[m & (pr != 0) & df['r_Af'].notna(), 'c_Af'].mean():.0f}"])  # fmt: skip
    NUM["timing"] = tm_res
    NUM["final_before_all"] = float((x["first_final_utc"] <= x["ts_A"]).mean())
    NUM["prelim_before_all"] = float((x["first_prelim_utc"] <= x["ts_A"]).mean())
    table(
        "timing",
        [
            "Call timing",
            "Calls",
            "Prelim.",
            "Final",
            "Lag (h)",
            "Hold (h)",
            "Entry $+15$ min",
            "Strict entry",
            "Break-even",
            "Quoted cost",
        ],
        rows,
        "lrrrrrrrrr",
        best=[6, 7, 8],
    )

    # by year
    rows = []
    for y in range(2020, 2027):
        m = df["call_date"].dt.year == y
        la, st, fp = (
            daily_ls(df, m, pr, "r_A"),
            daily_ls(df, m, pr, "r_Af"),
            daily_ls(df, m, pr, "r_P"),
        )
        rows.append(
            [
                y,
                len(st),
                f"{la.mean():.0f} ({tstat(la):.1f})",
                f"{fp.mean():.0f} ({tstat(fp):.1f})",
                f"{st.mean():.0f} ({tstat(st):.1f})",
            ]  # fmt: skip
        )
    NUM["years_strict_positive"] = int(sum(float(r[4].split()[0]) > 0 for r in rows))
    NUM["years_first_positive"] = int(sum(float(r[3].split()[0]) > 0 for r in rows))
    cell = lambda c: [float(c.split()[0]), float(c.split()[1].strip("()"))]  # noqa: E731
    NUM["years"] = {
        str(r[0]): {"loose": cell(r[2]), "first": cell(r[3]), "strict": cell(r[4])} for r in rows
    }
    # one figure carries what the by-year table held: three clocks, with the t-statistic under each value
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    x = np.arange(len(rows))
    for off, j, col, lab in [(-0.28, 2, GREY, "entry 15 min after the call"), (0.0, 3, ORANGE, "entry once a first transcript exists"),
                             (0.28, 4, BLUE, "entry once the scored transcript exists")]:  # fmt: skip
        v, t = zip(*[cell(r[j]) for r in rows], strict=True)
        ax.bar(x + off, v, 0.26, color=col, label=lab)
        for xi, vi, ti in zip(x + off, v, t, strict=True):
            up = vi >= 0
            ax.text(xi, vi + (11 if up else -3), f"{vi:.0f}", ha="center", va="bottom" if up else "top", fontsize=6.4, color=INK)  # fmt: skip
            ax.text(xi, vi + (2 if up else -12), f"({ti:.1f})", ha="center", va="bottom" if up else "top", fontsize=5.6, color=GREY)  # fmt: skip
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x, [str(r[0]) for r in rows])
    ax.set_ylabel("long-short return, bps per day")
    ax.set_ylim(-25, 175)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=3, fontsize=6.8, columnspacing=1.2, handlelength=1.2)
    save(fig, "by_year")
    return periods


def other_tests(df: pd.DataFrame, periods: dict) -> None:
    """The association between the signal and the post-call return by methods other than the pooled
    regression: Fama-MacBeth (one cross-sectional regression per exit day), daily rank correlation, and a
    permutation test that shuffles the signal among the calls of the same exit day."""
    rng = np.random.default_rng(0)
    n_perm = 2000
    out: dict = {"permutations": n_perm}
    rows: dict = {k: [] for k in ("pool", "fm", "fmc", "ic", "perm_slope", "perm_ls")}
    for ret in ("r_Af", "r_P"):
        d = df[periods["all"]].dropna(subset=["sig", ret, "day1"]).copy()
        d = d[d.groupby("day1")[ret].transform("count") >= 5]
        d["x"] = (d["sig"] - d["sig"].mean()) / d["sig"].std()
        b, t, n = fe_ols(d, ret, ["x"])
        res: dict = {"calls": int(n), "pooled": [float(b["x"]), float(t["x"])]}

        def daily_slope(g: pd.DataFrame, cols: list[str], ret: str = ret) -> float:
            xm = np.column_stack([np.ones(len(g)), g[cols].to_numpy(float)])
            return float(np.linalg.lstsq(xm, g[ret].to_numpy(float), rcond=None)[0][1])

        big = d[d.groupby("day1")[ret].transform("count") >= 10]
        fm = big.groupby("day1").apply(lambda g: daily_slope(g, ["x"]))
        res["fama_macbeth"] = [float(fm.mean()), tstat(fm), len(fm)]
        c = d.dropna(subset=["sue_std", "pre_A"]).copy()
        for k in ("sue_std", "pre_A"):
            c[k] = (c[k] - c[k].mean()) / c[k].std()
        c = c[c.groupby("day1")[ret].transform("count") >= 15]
        fmc = c.groupby("day1").apply(lambda g: daily_slope(g, ["x", "sue_std", "pre_A"]))
        res["fama_macbeth_controls"] = [float(fmc.mean()), tstat(fmc), len(fmc)]
        ic = (
            big.groupby("day1")
            .apply(lambda g, ret=ret: g["x"].corr(g[ret], method="spearman"))
            .dropna()
        )
        res["rank_ic"] = [float(ic.mean()), tstat(ic), len(ic)]
        # permutation: the signal, and with it the positions, shuffled within the exit day
        days = [g for _, g in d.assign(pos=df["pos"]).groupby("day1")]
        xs = [g["x"].to_numpy() - g["x"].mean() for g in days]
        ys = [g[ret].to_numpy() - g[ret].mean() for g in days]
        ps, rs = [g["pos"].to_numpy() for g in days], [g[ret].to_numpy() for g in days]
        sxx = sum(float(x @ x) for x in xs)

        def long_short(pos: list, rs: list = rs) -> float:
            v = [r[q == 1].mean() - r[q == -1].mean() for q, r in zip(pos, rs, strict=True) if (q == 1).any() and (q == -1).any()]  # fmt: skip
            return 100 * float(np.mean(v))

        slope0, ls0 = sum(float(x @ y) for x, y in zip(xs, ys, strict=True)) / sxx, long_short(ps)
        slopes, lss = np.empty(n_perm), np.empty(n_perm)
        for k in range(n_perm):
            order = [rng.permutation(len(x)) for x in xs]
            slopes[k] = sum(float(x[o] @ y) for x, y, o in zip(xs, ys, order, strict=True)) / sxx
            lss[k] = long_short([q[o] for q, o in zip(ps, order, strict=True)])
        res["perm_slope"] = {
            "actual": slope0,
            "p": float((slopes >= slope0).mean()),
            "max": float(slopes.max()),
        }
        res["perm_ls"] = {"actual": ls0, "p": float((lss >= ls0).mean()), "max": float(lss.max()), "p95": float(np.quantile(lss, 0.95))}  # fmt: skip
        out[ret] = res
        pv = lambda p: f"$<{1 / n_perm:.4f}$" if p == 0 else f"{p:.4f}"  # noqa: E731
        rows["pool"].append(f"{b['x']:+.2f} ({t['x']:.1f})")
        rows["fm"].append(f"{fm.mean():+.2f} ({tstat(fm):.1f})")
        rows["fmc"].append(f"{fmc.mean():+.2f} ({tstat(fmc):.1f})")
        rows["ic"].append(f"{ic.mean():+.3f} ({tstat(ic):.1f})")
        rows["perm_slope"].append(pv(res["perm_slope"]["p"]))
        rows["perm_ls"].append(f"{ls0:.0f} bp; {pv(res['perm_ls']['p'])}")
    NUM["other_tests"] = out
    names = {"pool": "Pooled regression, day fixed effects: slope ($t$)", "fm": "Fama--MacBeth: mean daily slope ($t$)",
             "fmc": "Fama--MacBeth with surprise and reaction (to 2025)", "ic": "Daily rank correlation: mean ($t$)",
             "perm_slope": "Permutation test of the slope: $p$-value", "perm_ls": "Permutation test of the long-short return: value; $p$-value"}  # fmt: skip
    table(
        "other_tests",
        ["Method", "Strict clock", "First-transcript clock"],
        [[names[k], *v] for k, v in rows.items()],
        "lrr",
    )


# ---------------------------------------------------------------------------------- part 2
def explain(df: pd.DataFrame, periods: dict) -> None:
    m = periods["all"]
    pr = df["pos"]
    # (a) the piece of the return earned before the scored transcript exists
    c = df[m & df["r_A"].notna() & df["r_Af"].notna()].copy()
    c["wait"] = c["r_A"] - c["r_Af"]
    mm = pd.Series(True, index=c.index)
    parts = {k: daily_ls(c, mm, pr[c.index], k) for k in ["r_A", "wait", "r_Af"]}
    NUM["pieces"] = {
        k: {"bps": float(v.mean()), "t": tstat(v), "days": len(v)} for k, v in parts.items()
    }

    # (b) legs against the same-day average of all calls
    rows = []
    for ret, lab in [("r_A", "Entry $+15$ min"), ("r_Af", "Strict entry")]:
        x = df[m & df[ret].notna()].copy()
        x["x"] = x[ret] - x.groupby("day1")[ret].transform("mean")
        g = x[pr[x.index] != 0].assign(pos=pr).groupby(["day1", "pos"])["x"].mean().unstack() * 100
        rows.append(
            [
                lab,
                f"{g[1.0].mean():+.1f} ({tstat(g[1.0].dropna()):.1f})",
                f"{g[-1.0].mean():+.1f} ({tstat(g[-1.0].dropna()):.1f})",
            ]
        )
        NUM[f"legs_{ret}"] = {"long": float(g[1.0].mean()), "short": float(g[-1.0].mean()),
                              "t_long": tstat(g[1.0].dropna()), "t_short": tstat(g[-1.0].dropna())}  # fmt: skip
    table("legs", ["Clock", "Long leg", "Short leg"], rows, "lrr")

    # (c) one speaker group at a time, and leave-one-out
    rows = []
    for lab, k in GROUPS.items():
        p1 = trailing_positions(df, "z_" + k)
        others = [f"z_{o}" for o in GROUPS.values() if o != k]
        df["_loo"] = df[others].mean(axis=1, skipna=False)
        p2 = trailing_positions(df, "_loo")
        rows.append([lab.capitalize(), bt(stats(daily_ls(df, m, p1, "r_A"))), bt(stats(daily_ls(df, m, p1, "r_Af"))),
                     bt(stats(daily_ls(df, m, p2, "r_Af")))])  # fmt: skip
    rows += [
        "mid",
        [
            "Average of the three",
            bt(stats(daily_ls(df, m, pr, "r_A"))),
            bt(stats(daily_ls(df, m, pr, "r_Af"))),
            "--",
        ],
    ]
    table(
        "groups",
        ["Signal built from", "Entry $+15$ min", "Strict entry", "Strict, without this group"],
        rows,
        "lrrr",
        best=[1, 2],
    )
    zs = ["z_" + k for k in GROUPS.values()]
    b, t, n = fe_ols(df[m], "r_Af", zs)
    NUM["joint_groups"] = {k: [float(b[k]), float(t[k])] for k in zs} | {"n": n}

    # (d) quintiles of the signal: is the relation monotone?
    qs = [trailing(df, "sig", lambda x, p=p: np.quantile(x, p)) for p in (0.2, 0.4, 0.6, 0.8)]
    bucket = sum((df["sig"] > q).astype(float) for q in qs) + 1
    bucket[df["sig"].isna() | qs[0].isna()] = np.nan
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    out = {}
    for off, ret, col, lab in [
        (-0.19, "r_A", GREY, "entry 15 min after the call"),
        (0.19, "r_Af", BLUE, "entry once the scored transcript exists"),
    ]:
        x = df[m & df[ret].notna()].copy()
        x = x[x.groupby("day1")[ret].transform("count") >= 5]
        x["x"] = (x[ret] - x.groupby("day1")[ret].transform("mean")) * 100
        g = x.assign(b=bucket).dropna(subset=["b"]).groupby(["day1", "b"])["x"].mean().unstack()
        mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
        ax.bar(
            np.arange(1, 6) + off,
            mean.values,
            0.34,
            color=col,
            label=lab,
            yerr=se.values,
            error_kw={"lw": 0.8, "ecolor": INK, "capsize": 1.5},
        )
        out[ret] = {"mean": [float(v) for v in mean.values], "se": [float(v) for v in se.values]}
    NUM["quintiles"] = out
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(
        range(1, 6),
        [
            tr(v)
            for v in (
                "1\nmost negative\ntone change",
                "2",
                "3",
                "4",
                "5\nmost positive\ntone change",
            )
        ],
    )
    ax.set_ylabel("post-call return minus the\nsame-day average, bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "quintiles")

    # (e) is it the reaction so far in disguise? spread within terciles of the pre-entry reaction and of SUE
    rows = []
    for var, lab in [
        ("pre_A", "Reaction before entry"),
        ("sue_std", "Earnings surprise (to 2025)"),
    ]:
        terc = df.groupby("q")[var].transform(
            lambda s: (
                pd.qcut(s.rank(method="first"), 3, labels=False)
                if s.notna().sum() >= 30
                else np.nan
            )
        )
        cells = []
        for k in (0, 1, 2):
            ls = daily_ls(df, m & (terc == k), pr, "r_Af", min_calls=1)
            cells.append(f"{ls.mean():.0f} ({tstat(ls):.1f})")
        rows.append([lab, *cells])
    table(
        "double_sort", ["Sorted first on", "Low third", "Middle third", "High third"], rows, "lrrr"
    )
    # how much of the signal do numbers and the reaction explain?
    d = df[m].dropna(subset=["sig", "pre_A", "sue_std", "tone_prep"]).copy()
    for k in ["pre_A", "sue_std", "tone_prep"]:
        d[k + "_z"] = d.groupby("q")[k].transform(
            lambda s: (winsor(s) - winsor(s).mean()) / winsor(s).std(ddof=0)
        )
    xm = np.column_stack([np.ones(len(d)), d[["pre_A_z", "sue_std_z"]].to_numpy()])
    beta = np.linalg.lstsq(xm, d["sig"].to_numpy(), rcond=None)[0]
    resid = d["sig"].to_numpy() - xm @ beta
    NUM["signal_r2_numbers"] = float(1 - resid.var() / d["sig"].var(ddof=0))
    NUM["signal_corr"] = {
        k: float(d["sig"].corr(d[k], method="spearman")) for k in ["pre_A", "sue_std", "tone_prep"]
    }
    d["sig_resid"] = resid
    b, t, n = fe_ols(
        d.assign(s=(d["sig"] - d["sig"].mean()) / d["sig"].std(), r=resid / resid.std()),
        "r_Af",
        ["r"],
    )
    b0, t0, _ = fe_ols(d.assign(s=(d["sig"] - d["sig"].mean()) / d["sig"].std()), "r_Af", ["s"])
    NUM["resid_slope"] = {
        "raw": [float(b0.iloc[0]), float(t0.iloc[0])],
        "resid": [float(b.iloc[0]), float(t.iloc[0])],
        "n": n,
    }

    # (f) reasons per position: the last exit day with at least three positions on each side
    x = df[(pr != 0) & df["r_Af"].notna()]
    cnt = x.groupby(["day1", "pos"]).size().unstack().dropna()
    day = cnt[(cnt[1.0] >= 3) & (cnt[-1.0] >= 3)].index.max()
    g = x[x["day1"] == day].sort_values("sig")
    g = pd.concat([g.head(3), g.tail(3)])
    rows = [[r.symbol, "Short" if r.pos < 0 else "Long", f"{r.z_d_tone_prep:+.2f}", f"{r.z_d_tone_ans:+.2f}", f"{r.z_d_tone_q:+.2f}",
             f"{r.sig:+.2f}", f"{r.pre_A:+.1f}", f"{r.r_Af:+.2f}", f"{r.pos * r.r_Af:+.2f}"] for r in g.itertuples()]  # fmt: skip
    NUM["example_day"] = str(pd.Timestamp(day).date())
    table("reasons", ["Stock", "Side", "$z^{\\text{prep}}$", "$z^{\\text{ans}}$", "$z^{\\text{q}}$", "Signal $s$", "Reaction so far (\\%)",
                      "$r^{A_f}$ (\\%)", "Position return (\\%)"], rows, "llrrrrrrr")  # fmt: skip


# ---------------------------------------------------------------------------------- part 3
def readers(df: pd.DataFrame, qdir: Path) -> None:
    q = pd.read_parquet(next(qdir.glob("text_llm_*probes*.parquet")))
    lm = pd.read_parquet(qdir / "text_dictionary.parquet")
    c = df.merge(q, on="event_id").merge(lm[["event_id", "lm_tone"]], on="event_id")
    c["qwen_net"] = c["llm_p_good"] - c["llm_p_negative"]
    c["qwen_guid"] = c["llm_p_raise"] - c["llm_p_lower"]
    c = c.dropna(subset=["tone_prn", "tone_prq", "lm_tone", "qwen_net", "sue_std"])
    s = {"FinBERT, narrative": "tone_prn", "FinBERT, management quotes": "tone_prq", "Dictionary (LM) tone": "lm_tone",
         "Qwen, good minus negative": "qwen_net", "Qwen, P(beat)": "llm_p_beat", "Qwen, guidance raised minus lowered": "qwen_guid",
         "Earnings surprise (SUE)": "sue_std"}  # fmt: skip
    NUM["readers_n"] = {"all": len(c), "test": int((c["call_date"] >= TEST).sum()), "first": str(c["call_date"].min().date()),
                        "last": str(c["call_date"].max().date()), "press_before_entry": float(c["press_before_entry"].mean())}  # fmt: skip
    corr = c[list(s.values())].corr(method="spearman")
    NUM["agree"] = {"finbert_qwen": float(corr.loc["tone_prn", "qwen_net"]), "finbert_lm": float(corr.loc["tone_prn", "lm_tone"]),
                    "qwen_lm": float(corr.loc["qwen_net", "lm_tone"]), "quotes_qwen": float(corr.loc["tone_prq", "qwen_net"]),
                    "qwen_beat_sue": float(corr.loc["llm_p_beat", "sue_std"]), "finbert_sue": float(corr.loc["tone_prn", "sue_std"])}  # fmt: skip
    short = [
        "FinBERT\nnarrative",
        "FinBERT\nquotes",
        "Dictionary\ntone",
        "Qwen\ngood - neg.",
        "Qwen\nP(beat)",
        "Qwen\nguidance",
        "SUE",
    ]
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    im = ax.imshow(
        corr.values,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#ffffff", "#cfe8e8", "#4fb3b3", "#0b4f52"]
        ),
        vmin=0,
        vmax=1,
    )
    for i in range(len(s)):
        for j in range(len(s)):
            ax.text(
                j,
                i,
                f"{corr.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if corr.values[i, j] > 0.6 else INK,
            )
    ax.set_xticks(
        range(len(s)),
        [tr(x.replace("\n", " ")) for x in short],
        fontsize=7,
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticks(range(len(s)), [tr(x.replace("\n", " ")) for x in short], fontsize=7)
    ax.grid(visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    del im
    save(fig, "agreement")

    zq = lambda v: (v - v.mean()) / v.std(ddof=0)  # noqa: E731
    for k in [*s.values(), "pre_A", "d_tone_prep", "tone_prep"]:
        c[k + "_z"] = c.groupby("q")[k].transform(zq)
    rows, out = [], {}
    for lab, k in s.items():
        cells = []
        for nm, sub in [("all", c), ("test", c[c["call_date"] >= TEST])]:
            for y in ["d_LS", "r_A"]:
                b, t, n = fe_ols(sub, y, [k + "_z"])
                cells.append(f"{b.iloc[0]:+.2f} ({t.iloc[0]:.1f})")
                out[f"{k}|{nm}|{y}"] = [float(b.iloc[0]), float(t.iloc[0]), n]
        rows.append([lab, *cells])
        if lab.startswith("Qwen, guidance"):
            rows.append("mid")
    NUM["readers"] = out
    table(
        "readers",
        [
            "Score",
            "Before the call $d^{LS}$",
            "After the call $r^{A}$",
            "Before the call $d^{LS}$",
            "After the call $r^{A}$",
        ],
        rows,
        "lrrrr",
        pre="& \\multicolumn{2}{c}{All events, 2018--2025} & \\multicolumn{2}{c}{Test period, April 2024 on} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
    )
    # the two readers of the same release in one regression: does either add to the other?
    F, Q, S = "tone_prn_z", "qwen_net_z", "sue_std_z"
    specs = [[F], [Q], [F, Q], [F, Q, S]]
    rows, joint = [], {}
    for y, ylab in [("d_LS", "Before the call $d^{LS}$"), ("r_A", "After the call $r^{A}$")]:
        fits = [fe_ols(c, y, xs) for xs in specs]
        for i, (x, xlab) in enumerate(
            [
                (F, "FinBERT, narrative"),
                (Q, "Qwen, good minus negative"),
                (S, "Earnings surprise (SUE)"),
            ]
        ):
            rows.append(
                [
                    ylab if i == 0 else "",
                    xlab,
                    *[
                        f"{round(b[x], 2) + 0.0:+.2f} ({round(t[x], 1) + 0.0:.1f})"
                        if x in b.index
                        else ""
                        for b, t, _ in fits
                    ],
                ]
            )
        rows.append("mid")
        joint[y] = {
            "+".join(v[:-2] for v in xs): {v[:-2]: [float(b[v]), float(t[v])] for v in xs}
            | {"n": n}
            for xs, (b, t, n) in zip(specs, fits, strict=True)
        }
        bt_, tt_, nt_ = fe_ols(c[c["call_date"] >= TEST], y, [F, Q])
        joint[y]["test"] = {v[:-2]: [float(bt_[v]), float(tt_[v])] for v in [F, Q]} | {"n": nt_}
    NUM["readers_joint"] = joint
    table(
        "readers_joint", ["Return piece", "Score", "(1)", "(2)", "(3)", "(4)"], rows[:-1], "llrrrr"
    )
    b, t, n = fe_ols(
        c,
        "r_A",
        ["qwen_net_z", "tone_prq_z", "tone_prep_z", "d_tone_prep_z", "sue_std_z", "pre_A_z"],
    )
    NUM["press_vs_call"] = {k: [float(b[k]), float(t[k])] for k in b.index} | {"n": n}
    b, t, n = fe_ols(
        c[c["call_date"] >= TEST],
        "r_A",
        ["qwen_net_z", "tone_prq_z", "tone_prep_z", "d_tone_prep_z", "sue_std_z", "pre_A_z"],
    )
    NUM["press_vs_call_test"] = {k: [float(b[k]), float(t[k])] for k in b.index} | {"n": n}
    # two readers of two different texts: FinBERT on the call, Qwen on the press release
    cross = {"corr": float(c[["d_tone_prep", "qwen_net"]].corr(method="spearman").iloc[0, 1])}
    for nm, sub in [("all", c), ("test", c[c["call_date"] >= TEST])]:
        for y in ["r_A", "r_Af"]:
            b, t, n = fe_ols(sub, y, ["d_tone_prep_z", "qwen_net_z"])
            cross[f"{y}|{nm}"] = {k[:-2]: [float(b[k]), float(t[k])] for k in b.index} | {"n": n}
    NUM["call_vs_press"] = cross


# ---------------------------------------------------------------------------------- part 2b
def underreaction(df: pd.DataFrame, periods: dict) -> None:
    """The proposal's hypothesis: strong news with a weak price reaction drifts. Fixed before it was run:
    the reaction is everything the price did before the strict entry; cells are signal third by reaction
    third on trailing breakpoints; the gap signal is z(signal) - z(reaction)."""
    d = df.copy()
    d["pre_f"] = d["r_L"] - d["r_Af"]
    d["z_pre"], d["z_sig"] = trailing_z(d, "pre_f"), trailing_z(d, "sig")
    d["gap"] = d["z_sig"] - d["z_pre"]
    m = periods["all"] & d[["sig", "z_pre", "z_sig", "r_Af"]].notna().all(axis=1)
    r = d[m].copy()
    r["x"] = r["z_sig"] * r["z_pre"]
    out: dict = {
        "calls": int(m.sum()),
        "corr": float(r[["z_sig", "z_pre"]].corr(method="spearman").iloc[0, 1]),
        "reg": {},
    }
    for nm, sub in [("all", r), ("test", r[r["call_date"] >= TEST])]:
        for xs in [["z_sig"], ["z_sig", "z_pre"], ["z_sig", "z_pre", "x"]]:
            b, t, n = fe_ols(sub, "r_Af", xs)
            out["reg"][f"{nm}|{'+'.join(xs)}"] = {k: [float(b[k]), float(t[k])] for k in xs} | {
                "n": n
            }

    def third(col: str) -> pd.Series:
        lo = trailing(d, col, lambda x: np.quantile(x, 1 / 3))
        hi = trailing(d, col, lambda x: np.quantile(x, 2 / 3))
        return pd.Series(
            np.where(d[col] <= lo, 0, np.where(d[col] >= hi, 2, 1)), index=d.index
        ).where(d[col].notna() & lo.notna())

    d["ts"], d["tp"] = third("sig"), third("z_pre")
    c = d[m & d["ts"].notna() & d["tp"].notna()].copy()
    c["adj"] = (c["r_Af"] - c.groupby("day1")["r_Af"].transform("mean")) * 100
    cell = c.groupby(["ts", "tp"])["adj"].agg(["mean", "sem", "size"])
    out["cells"] = {
        f"{int(a)}{int(b)}": [float(v["mean"]), float(v["mean"] / v["sem"]), int(v["size"])]
        for (a, b), v in cell.iterrows()
    }
    labs = ["Tone change: lowest third", "Middle third", "Tone change: highest third"]
    table("underreaction", ["", "Weakest reaction", "Middle", "Strongest reaction"],
          [[labs[a], *[f"{cell.loc[(a, b), 'mean']:+.0f} ({cell.loc[(a, b), 'mean'] / cell.loc[(a, b), 'sem']:.1f})" for b in range(3)]] for a in range(3)], "lrrr")  # fmt: skip
    pg, ps = trailing_positions(d, "gap"), trailing_positions(d, "sig")
    out["gap"] = {p: stats(daily_ls(d, mm, pg, "r_Af")) for p, mm in periods.items()}
    j = pd.concat(
        [daily_ls(d, periods["all"], pg, "r_Af"), daily_ls(d, periods["all"], ps, "r_Af")],
        axis=1,
        keys=["g", "s"],
    ).dropna()
    out["gap_minus_signal"] = {
        "mean": float((j["g"] - j["s"]).mean()),
        "t": float(tstat(j["g"] - j["s"])),
        "days": len(j),
    }
    d["neg_pre"] = -d["z_pre"]
    out["against_reaction"] = {
        p: stats(daily_ls(d, mm, trailing_positions(d, "neg_pre"), "r_Af"))
        for p, mm in periods.items()
    }
    NUM["underreaction"] = out


# ---------------------------------------------------------------------------------- part 2c

SIGNALS = ["S0", "S1", "S2", "S3", "S4"]
SIGNAL_SHORT = {"S0": "1. FinBERT tone change (reported)", "S1": "2. Three readers $-$ reaction",
                "S2": "3. Weighted speaker groups", "S3": "4. Three readers, hedging $-$ reaction",
                "S4": "5. FinBERT and call $-$ release tone"}  # fmt: skip
RULES = [(a, b, r) for a in (False, True) for b in (False, True) for r in ("r_P", "r_P5")]


def design_grid(name: str, validation: dict | None = None) -> None:
    """The forty designs as a grid: five signals down, eight trading rules across. Without
    `validation` each cell holds the design's number; with it, the design's validation Sharpe ratio
    at 10 bp, the best in bold and the reported design marked."""
    best = max(validation, key=lambda k: validation[k]["sr"]) if validation else None
    h = lambda c: head_cell(str(tr(c)))  # noqa: E731
    mc = lambda n, c: head_cell(f"\\multicolumn{{{n}}}{{c}}{{{tr(c)}}}")  # noqa: E731
    lines = ["\\rowcolors{4}{band}{white}", "\\begin{tabular}{l" + "r" * 8 + "}", "% toprule",
             "\\rowcolor{navy} " + " & ".join([h("Trading rule")] + [mc(4, "All calls"), mc(4, "Without calls during the session")]) + " \\\\",
             "\\rowcolor{navy} " + " & ".join([""] + [mc(2, w) for w in ("Equal weights", "Inverse-volatility weights") * 2]) + " \\\\",
             "\\rowcolor{navy} " + " & ".join([h("Signal")] + [h(x) for x in ("To next close", "+5 days") * 4]) + " \\\\",
             "% midrule"]  # fmt: skip
    for i, sg in enumerate(SIGNALS):
        cells = [str(tr(SIGNAL_SHORT[sg]))]
        for j, (a, b, r) in enumerate(RULES):
            if validation is None:
                cells.append(str(8 * i + j + 1))
                continue
            key = f"{sg}|{a}|{b}|{r}"
            v = f"{validation[key]['sr']:.2f}".replace("-", "$-$")
            v = f"\\textbf{{{v}}}" if key == best else v
            cells.append(
                f"\\underline{{{v}}}" if (sg, a, b, r) == ("S0", False, False, "r_P") else v
            )
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["% bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def design_search(df: pd.DataFrame, handoff: Path) -> dict | None:
    """A fixed list of 40 designs under the first-transcript clock, ranked on 2021-01..2024-03 and
    scored once on the test period: signal x drop intraday calls x inverse-volatility weights x holding
    period. Needs the dictionary counts, the hedging-word shares and the call embeddings."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV

    from newsalpha.evaluation.metrics import deflated_sharpe
    from newsalpha.extraction.call_text import dictionary_tone

    need = [
        handoff / "data" / f
        for f in (
            "dictionary_call_counts.parquet",
            "call_uncertainty.parquet",
            "finbert_call_embeddings.parquet",
        )
    ]
    if not all(f.exists() for f in need):
        print("design search skipped: needs", [f.name for f in need if not f.exists()])
        return None
    d = df.merge(dictionary_tone(pd.read_parquet(need[0])), on="transcriptid", how="left").merge(
        pd.read_parquet(need[1]), on="transcriptid", how="left"
    )
    d.index = df.index
    g3 = ["prep", "ans", "q"]
    d["r_P5"], d["pre_p"] = d["r_P"] + d["car_5"], d["r_L"] - d["r_P"]
    for g in g3:
        d[f"zf_{g}"] = trailing_z(d, f"d_tone_{g}")
        d["_x"] = change_from_previous(d, f"lm_{g}")
        d[f"zl_{g}"] = trailing_z(d, "_x")
    d["s_fin"] = d[[f"zf_{g}" for g in g3]].mean(axis=1, skipna=False)
    d["s_lm"] = d[[f"zl_{g}" for g in g3]].mean(axis=1, skipna=False)
    emb = pd.read_parquet(need[2])
    emb = (
        emb[emb["group"] == "mgmt_prepared"]
        .drop(columns=["group", "n_sent"])
        .set_index("transcriptid")
    )
    x = emb.reindex(d["transcriptid"]).to_numpy(float)
    o = d.sort_values(["permno", "call_date"]).index
    xd = pd.DataFrame(x, index=d.index).loc[o]
    near = (
        d.loc[o, "call_date"] - d.loc[o].groupby("permno")["call_date"].shift(1)
    ) <= pd.Timedelta(days=200)
    dx = (
        (xd - xd.groupby(d.loc[o, "permno"]).shift(1))
        .where(near, np.nan)
        .reindex(d.index)
        .to_numpy(float)
    )
    y = (d["r_Af"] - d.groupby("day1")["r_Af"].transform("mean")).clip(-10, 10)
    ok = ~np.isnan(x).any(1) & ~np.isnan(dx).any(1) & y.notna().to_numpy()
    d["s_emb"], d["s_spk"] = np.nan, np.nan
    for qs in pd.period_range(
        "2021Q1", "2026Q4", freq="Q"
    ):  # everything fitted on calls that had ended before the quarter
        past = (d["day1"] < qs.start_time - pd.Timedelta(days=5)).to_numpy()
        te = (d["call_date"].dt.to_period("Q") == qs).to_numpy()
        tr_ = ok & past
        if tr_.sum() >= 3000 and (ok & te).sum():
            p1, p2 = PCA(40, random_state=0).fit(x[tr_]), PCA(40, random_state=0).fit(dx[tr_])
            feats = lambda m, p1=p1, p2=p2: np.hstack([p1.transform(x[m]), p2.transform(dx[m])])  # noqa: E731
            f = feats(tr_)
            mu, sd = f.mean(0), f.std(0)
            d.loc[ok & te, "s_emb"] = (
                RidgeCV(alphas=np.logspace(1, 5, 9))
                .fit((f - mu) / sd, y[tr_])
                .predict((feats(ok & te) - mu) / sd)
            )
        h = d[past & (d["call_date"] >= VAL)]
        if len(h) >= 2000:
            ic = np.array(
                [max(h[[f"zf_{g}", "r_Af"]].corr(method="spearman").iloc[0, 1], 0) for g in g3]
            )
            if ic.sum() > 0:
                d.loc[te, "s_spk"] = (
                    d.loc[te, [f"zf_{g}" for g in g3]].to_numpy() * (ic / ic.sum())
                ).sum(1)
    d["_u"] = (change_from_previous(d, "unc_prep") + change_from_previous(d, "unc_ans")) / 2
    zp, zu, zn = trailing_z(d, "pre_p"), trailing_z(d, "_u"), trailing_z(d, "gap_prep_minus_press")
    z = {k: trailing_z(d, k) for k in ["s_fin", "s_lm", "s_emb", "s_spk"]}
    d["S0"] = d["s_fin"]
    d["S1"] = (z["s_fin"] + z["s_lm"] + z["s_emb"]) / 3 - zp
    d["S2"] = d["s_spk"]
    d["S3"] = (z["s_fin"] + z["s_lm"] + z["s_emb"] - zu) / 4 - zp
    d["S4"] = (z["s_fin"] + zn) / 2
    names = {"S0": "FinBERT tone change (the reported design)", "S1": "Three readers, minus the reaction so far", "S2": "Speaker groups weighted by past rank correlation",
             "S3": "Three readers and hedging words, minus the reaction", "S4": "FinBERT and call-minus-press-release tone"}  # fmt: skip

    def pct(col: str) -> pd.Series:  # where the signal sits in the trailing 90-day distribution
        v = d[["call_date", col]].dropna().sort_values("call_date")
        dates, vals = v["call_date"].to_numpy(), v[col].to_numpy()
        out = pd.Series(np.nan, index=d.index)
        for day, idx in d[d[col].notna()].groupby("call_date").groups.items():
            lo = np.searchsorted(dates, np.datetime64(day) - np.timedelta64(90, "D"))
            hi = np.searchsorted(dates, np.datetime64(day))
            if hi - lo >= 200:
                out.loc[idx] = np.searchsorted(
                    np.sort(vals[lo:hi]), d.loc[idx, col].to_numpy(), side="right"
                ) / (hi - lo)
        return out

    u = {k: pct(k) for k in names}

    def daily(sig: str, ret: str, mask: pd.Series, no_intraday: bool, invvol: bool) -> pd.Series:
        pos = (u[sig] >= 0.8).astype(float) - (u[sig] <= 0.2).astype(float)
        s = d[mask & u[sig].notna() & d[ret].notna() & d["vol_20d"].notna()].assign(pos=pos)
        s = s[s["timing"] != "intraday"] if no_intraday else s
        s = s[s.groupby("day1")[ret].transform("count") >= 5]
        s = s[s["pos"] != 0].copy()
        s["w"] = 1 / s["vol_20d"].clip(lower=s["vol_20d"].quantile(0.05)) if invvol else 1.0
        s["_r"] = s[ret] - s["pos"] * s["c_P"] / 100  # each position pays its quoted spread

        def leg(a: pd.DataFrame) -> pd.Series:
            return (a["w"] * a["_r"]).groupby(a["day1"]).sum() / a["w"].groupby(a["day1"]).sum()

        return ((leg(s[s["pos"] > 0]) - leg(s[s["pos"] < 0])) * 100).dropna()

    def st(ls: pd.Series, n: int, cost: float = 0) -> dict:
        yrs = (ls.index.max() - ls.index.min()).days / 365.25
        return {"bp": float(ls.mean()), "t": float(tstat(ls)), "sr": float((ls - 2 * cost).mean() / ls.std(ddof=1) * np.sqrt(len(ls) / yrs)),
                "dsr": float(deflated_sharpe(ls - 2 * cost, n)), "days": len(ls)}  # fmt: skip

    val, test = (d["call_date"] >= "2021-01-01") & (d["call_date"] < TEST), d["call_date"] >= TEST
    grid = [
        (s, a, b, r)
        for s in names
        for a in (False, True)
        for b in (False, True)
        for r in ("r_P", "r_P5")
    ]
    n_trials = N_TRIALS
    ranked = sorted(
        ((st(daily(s, r, val, a, b), 1), (s, a, b, r)) for s, a, b, r in grid),
        key=lambda q: -q[0]["sr"],
    )
    v = {k: s for s, k in ranked}
    base, best = ("S0", False, False, "r_P"), ranked[0][1]
    out = {
        "designs": len(grid),
        "trials": n_trials,
        "chosen": list(best),
        "validation": {"|".join(map(str, k)): s for k, s in v.items()},
    }
    for tag, k in [("baseline", base), ("chosen", best)]:
        s, a, b, r = k
        out[tag] = {
            "test10": st(daily(s, r, test, a, b), n_trials),
            "all10": st(daily(s, r, val | test, a, b), n_trials),
        }
    NUM["design_search"] = out
    design_grid("design_ids")
    design_grid("design_search", out["validation"])
    return {"d": d, "u": u, "pct": pct, "daily": daily, "st": st, "test": test, "n": n_trials}


def trading_metrics(df: pd.DataFrame, periods: dict, qdir: Path) -> None:
    """The portfolio as a trader would book it, for each entry clock: per-trade return with no
    same-day information (fixed size per position), calendar-time return and Sharpe ratio (days
    without positions count as zero), maximum drawdown, positions per year, and the daily spread on
    the announcements that the press-release study also covers."""
    m = periods["all"]
    rel_ids = None
    f = qdir / "text_llm_Qwen1.5-7B-Chat-4bit_probes_v1.parquet"
    if f.exists():
        rel_ids = set(pd.read_parquet(f, columns=["event_id"])["event_id"])
    days = pd.bdate_range(df.loc[m, "day1"].min(), df.loc[m, "day1"].max())
    out, rows = {}, []
    for ret, lab in [
        ("r_Af", "Strict (main)"),
        ("r_P", "First transcript (assumes equal tone)"),
        ("r_A", "15 minutes after the call (upper bound)"),
    ]:
        d = df[m & (df["pos"] != 0) & df[ret].notna()]
        x = d["pos"] * d[ret] * 100  # bp per position, fixed size, no same-day information
        g = x.groupby(d["day1"]).sum()
        per_trade, t_trade = x.mean(), x.mean() / (g.std(ddof=1) * np.sqrt(len(g)) / len(x))
        ls = daily_ls(df, m, df["pos"], ret)
        cal = (
            ls.reindex(days, fill_value=0.0) / 100
        )  # % per trading day, $1 in each leg, before costs
        cst = {"r_A": "c_A", "r_P": "c_P", "r_Af": "c_Af"}[ret]
        net = (
            net_ls(df, m, df["pos"], ret, cst).reindex(days, fill_value=0.0) / 100
        )  # after quoted spreads
        ann_ret, ann_net = cal.mean() * 252, net.mean() * 252
        cal_sr = net.mean() / net.std(ddof=1) * np.sqrt(252)
        cum = net.cumsum()
        mdd = float((cum - cum.cummax()).min())
        yrs = len(days) / 252
        r = {"per_trade": float(per_trade), "t_trade": float(t_trade), "n_trades": len(x), "ls": float(ls.mean()),
             "t_ls": float(tstat(ls)), "ann_ret": float(ann_ret), "ann_net": float(ann_net), "cal_sr": float(cal_sr), "mdd": mdd,
             "pos_per_year": float(len(x) / yrs), "days_with_pos": float(len(ls) / len(days))}  # fmt: skip
        if rel_ids is not None:
            mm = m & df["event_id"].isin(rel_ids)
            lc = daily_ls(df, mm, df["pos"], ret)
            r |= {
                "common_ls": float(lc.mean()),
                "common_t": float(tstat(lc)),
                "common_calls": int(mm.sum()),
            }
        out[ret] = r
        rows.append([lab, f"{r['per_trade']:.1f} ({r['t_trade']:.1f})", f"{r['ls']:.0f} ({r['t_ls']:.1f})",
                     f"{r['ann_ret']:.1f}", f"{r['ann_net']:.1f}", f"{r['cal_sr']:.2f}", f"{r['mdd']:.1f}", f"{r['pos_per_year']:.0f}",
                     f"{r['common_ls']:.0f} ({r['common_t']:.1f})" if rel_ids is not None else "--"])  # fmt: skip
    NUM["trading_metrics"] = out
    table("metrics", ["Entry", "Per position, bp", "Long-short, bp/day", "Annual, gross, \\%", "Annual, net, \\%", "Sharpe, net",
                      "Max drawdown, \\%", "Positions/year", "Common sample"], rows, "lrrrrrrrr")  # fmt: skip


def cost_macros(df: pd.DataFrame, periods: dict) -> None:
    """LaTeX macros for every number in the text that depends on the measured costs, so that the text
    follows the quotes file: tables/costnums.tex (and tables_zh/costnums.tex)."""
    st, tm, cc = NUM["steps"], NUM["trading_metrics"], NUM["cost_curve"]
    x = df[periods["all"] & (df["pos"] != 0) & df["r_Af"].notna()]
    by = x.groupby("timing")["c_Af"].mean()
    v = {"cStrict": f"{st['3']['all']['cost']:.0f}", "cFirst": f"{st['P']['all']['cost']:.0f}",
         "netStrict": f"{st['3']['all']['net']:.0f}", "tNetStrict": f"{st['3']['all']['t_net']:.1f}",
         "srNetStrict": f"{st['3']['all']['sr_net']:.2f}", "dsrNetStrict": f"{st['3']['all']['dsr_net']:.2f}",
         "netFirst": f"{st['P']['all']['net']:.0f}", "tNetFirst": f"{st['P']['all']['t_net']:.1f}",
         "dsrNetFirst": f"{st['P']['all']['dsr_net']:.2f}", "netLoose": f"{st['2']['all']['net']:.0f}",
         "netMatched": f"{st['4']['all']['net']:.0f}", "tNetMatched": f"{st['4']['all']['t_net']:.1f}",
         "testNetFirst": f"{st['P']['test']['net']:.0f}", "srTestNetFirst": f"{st['P']['test']['sr_net']:.2f}",
         "hsMedian": f"{NUM.get('quotes', {}).get('median_half_spread', float('nan')):.1f}",
         "quotedShare": f"{100 * st['3']['all'].get('quoted_share', 0):.0f}",
         "cBefore": f"{by.get('before_open', np.nan):.0f}", "cIntra": f"{by.get('intraday', np.nan):.0f}",
         "cAfter": f"{by.get('after_close', np.nan):.0f}",
         "annNet": f"{tm['r_Af']['ann_net']:.1f}", "srCal": f"{tm['r_Af']['cal_sr']:.2f}", "mddNet": f"{-tm['r_Af']['mdd']:.0f}",
         "beStrict": f"{cc['r_Af']['breakeven']:.0f}"}  # fmt: skip
    NUM["cost_macros"] = v
    (TAB / "costnums.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in v.items())
    )


def model_macros() -> None:
    """Macros for the net numbers of the design search and the fitted models (Section 5.3), appended
    to costnums.tex so that the text follows the quotes file."""
    ds, ml = NUM.get("design_search"), NUM.get("ml_models")
    if not ds or not ml:
        return
    best = max(ds["validation"], key=lambda k: ds["validation"][k]["sr"]).split("|")
    sg, a, b, r = best[0], best[1] == "True", best[2] == "True", best[3]
    neg = "\\ensuremath{-}"  # works in text and in math

    def f0(x: float) -> str:
        return f"{x:.0f}".replace("-", neg)

    def f1(x: float) -> str:
        return f"{x:.1f}".replace("-", neg)

    def f2(x: float) -> str:
        return f"{x:.2f}".replace("-", neg)

    v = {"dsBest": str(8 * list(SIGNALS).index(sg) + RULES.index((a, b, r)) + 1),
         "dsBaseSR": f2(ds["baseline"]["test10"]["sr"]), "dsBestSR": f2(ds["chosen"]["test10"]["sr"]),
         "dsBaseDSR": f2(ds["baseline"]["test10"]["dsr"]),
         "valBase": f2(ds["validation"]["S0|False|False|r_P"]["sr"]), "valAlt": f2(ds["validation"]["S1|False|False|r_P"]["sr"]),
         "valBest": f2(ds["validation"]["|".join(best)]["sr"])}  # fmt: skip
    for tag, k in [("Avg", "s_fin"), ("Ridge", "s_ridge"), ("Gbm", "s_gbm"), ("Emb", "s_emb")]:
        m = ml[k]
        v |= {f"ml{tag}": f0(m["bp"]), f"ml{tag}T": f1(m["t"]), f"ml{tag}SR": f2(m["sr"]),
              f"ml{tag}DSR": f2(m["dsr"]), f"ml{tag}Pre": f0(m["before_test"]["bp"]),
              f"ml{tag}PreT": f1(m["before_test"]["t"]), f"ml{tag}PreSR": f2(m["before_test"]["sr"])}  # fmt: skip
        if "minus_average" in m:
            v |= {
                f"ml{tag}Diff": f0(m["minus_average"]["bp"]),
                f"ml{tag}DiffT": f1(m["minus_average"]["t"]),
            }
    NUM["cost_macros"] |= v
    with open(TAB / "costnums.tex", "a") as fh:
        fh.write("".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in v.items()))


def ml_models(ctx: dict | None) -> None:
    """Fitted combinations against the plain average, fixed before any was scored: ridge and
    gradient-boosted trees on nine call features, and the ridge probe on FinBERT embeddings built in
    design_search. Walk-forward by quarter; each is scored once on the test period."""
    if ctx is None:
        return
    import lightgbm as lgb
    from sklearn.linear_model import RidgeCV

    d, u, st, test = ctx["d"], ctx["u"], ctx["st"], ctx["test"]
    g3 = ["prep", "ans", "q"]
    for g in ("prep", "ans"):
        d["_x"] = change_from_previous(d, f"unc_{g}")
        d[f"zu_{g}"] = trailing_z(d, "_x")
    d["z_pre"] = trailing_z(d, "pre_p")
    feats = [f"zf_{g}" for g in g3] + [f"zl_{g}" for g in g3] + ["zu_prep", "zu_ans", "z_pre"]
    y = (d["r_P"] - d.groupby("day1")["r_P"].transform("mean")).clip(-10, 10)
    ok = (d[feats].notna().all(axis=1) & y.notna()).to_numpy()
    x = d[feats].to_numpy(float)
    d["s_ridge"], d["s_gbm"] = np.nan, np.nan
    for qs in pd.period_range("2021Q1", "2026Q4", freq="Q"):
        past = (d["day1"] < qs.start_time - pd.Timedelta(days=5)).to_numpy()
        te = ok & (d["call_date"].dt.to_period("Q") == qs).to_numpy()
        tr_ = ok & past
        if tr_.sum() < 3000 or not te.sum():
            continue
        mu, sd = x[tr_].mean(0), x[tr_].std(0)
        ridge = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((x[tr_] - mu) / sd, y[tr_])
        d.loc[te, "s_ridge"] = ridge.predict((x[te] - mu) / sd)
        coef = dict(zip(feats, map(float, ridge.coef_), strict=True))  # the last fold's is reported
        d.loc[te, "s_gbm"] = np.mean(
            [
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=8,
                    min_child_samples=100,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=10.0,
                    random_state=seed,
                    verbose=-1,
                )  # fmt: skip
                .fit(x[tr_], y[tr_])
                .predict(x[te])
                for seed in range(5)
            ],
            axis=0,
        )
    sigs = {"s_fin": "Plain average of three tone changes (the reported signal)", "s_emb": "Ridge on FinBERT sentence embeddings",
            "s_ridge": "Ridge on nine call features", "s_gbm": "Gradient-boosted trees on nine call features"}  # fmt: skip
    common = d[list(sigs)].notna().all(axis=1) & test
    n_trials = ctx["n"]
    out: dict = {"calls": int(common.sum()), "trials": n_trials, "ridge_coef_last_fold": coef}
    rows, base_ls = [], None
    earlier = d[list(sigs)].notna().all(axis=1) & ~test
    for k, name in sigs.items():
        u[k] = ctx["pct"](k)
        sub = d[common & d["r_P"].notna()]
        ic = sub.groupby("day1").apply(lambda g, k=k: g[k].corr(g["r_P"], method="spearman") if len(g) >= 10 else np.nan).dropna()  # fmt: skip
        ls = ctx["daily"](k, "r_P", common, False, False)
        r = {
            "ic": float(ic.mean()),
            "ic_t": float(tstat(ic)),
            **st(ls, n_trials),
        }
        r["before_test"] = st(ctx["daily"](k, "r_P", earlier, False, False), n_trials)
        joint = ["—", "—"]
        if k == "s_fin":
            base_ls = ls
        else:
            gap = (ls - base_ls).dropna()
            r["minus_average"] = {"bp": float(gap.mean()), "t": float(tstat(gap)), "days": len(gap)}
            z = sub.assign(a=(sub[k] - sub[k].mean()) / sub[k].std(), b=(sub["s_fin"] - sub["s_fin"].mean()) / sub["s_fin"].std())  # fmt: skip
            b, t, _ = fe_ols(z, "r_P", ["a", "b"])
            r["joint"] = {
                "model": [float(b["a"]), float(t["a"])],
                "average": [float(b["b"]), float(t["b"])],
            }
            joint = [f"{b['a']:+.2f} ({t['a']:.1f})", f"{b['b']:+.2f} ({t['b']:.1f})"]
        out[k] = r
        rows.append(
            [
                name,
                f"{r['ic']:+.3f} ({r['ic_t']:.1f})",
                f"{r['bp']:.0f} ({r['t']:.1f})",
                f"{r['sr']:.2f}",
                *joint,
            ]
        )
    NUM["ml_models"] = out
    table(
        "ml_models",
        [
            "Signal",
            "Daily rank IC",
            "Long-short, net bp/day",
            "Sharpe, net",
            "Slope: model",
            "Slope: average",
        ],
        rows,
        "lrrrrr",
        best=[1, 2, 3],
    )


def qwen_calls(df: pd.DataFrame, handoff: Path) -> None:
    """The language model's reading of the prepared remarks, as far as the Colab run has got.
    Use fixed before any call was read: change in P(good) - P(negative), test period only."""
    f = handoff / "data" / "qwen_calls_cache.jsonl"
    if not f.exists():
        return
    from newsalpha.extraction.call_text import dictionary_tone

    a = pd.DataFrame([json.loads(line) for line in f.open()])
    rel, c = a[a["kind"] == "release"], a[a["kind"] == "call"].copy()
    c["transcriptid"] = c["event_id"].astype(int)
    c["q_net"], c["q_guid"] = c["p_good"] - c["p_negative"], c["p_raise"] - c["p_lower"]
    d = df.merge(c[["transcriptid", "q_net", "q_guid"]], on="transcriptid", how="left").merge(
        dictionary_tone(pd.read_parquet(handoff / "data" / "dictionary_call_counts.parquet")),
        on="transcriptid",
        how="left",
    )
    d.index = df.index
    for k in ["q_net", "q_guid", "lm_prep"]:
        d["d_" + k] = change_from_previous(d, k)
    s = d[d["d_q_net"].notna() & (d["call_date"] >= TEST)].copy()
    out = {"calls_read": len(c), "releases_read": len(rel), "seconds_per_call": float(c["seconds"].median()), "test_calls": len(s), "firms": int(s["permno"].nunique()),
           "flat_share": float((s["d_q_net"].abs() < 0.01).mean()), "mean_p_good": float(c["p_good"].mean()),
           "corr_finbert": float(s[["d_q_net", "d_tone_prep"]].corr(method="spearman").iloc[0, 1]), "reg": {}}  # fmt: skip
    for k in ["d_q_net", "d_q_guid", "d_tone_prep", "d_lm_prep"]:
        s[k + "_z"] = (s[k] - s[k].mean()) / s[k].std()
    for yv in ["r_Af", "r_P"]:
        for xs in [
            ["d_q_net_z"],
            ["d_q_guid_z"],
            ["d_tone_prep_z"],
            ["d_lm_prep_z"],
            ["d_q_net_z", "d_tone_prep_z"],
        ]:
            b, t, n = fe_ols(s, yv, xs)
            out["reg"][f"{yv}|{'+'.join(x[:-2] for x in xs)}"] = {
                x[:-2]: [float(b[x]), float(t[x])] for x in xs
            } | {"n": n}
    NUM["qwen_calls"] = out

    def cell(key: str, x: str) -> str:
        v = out["reg"].get(key, {}).get(x)
        if v is None:
            return ""
        b, t = (0.0 if abs(x) < 0.005 else x for x in v)  # no "-0.00"
        return f"{b:+.2f} ({t:.1f})".replace("+0.00", "0.00").replace("-", "$-$")

    rows = [[lab, *(c for yv in ("r_Af", "r_P") for c in (cell(f"{yv}|{k}", k), cell(f"{yv}|d_q_net+d_tone_prep", k)))]
            for lab, k in [("Language model, net P(good)", "d_q_net"), ("FinBERT sentence tone", "d_tone_prep"),
                           ("Dictionary (LM) tone", "d_lm_prep")]]  # fmt: skip
    table("call_llm", ["Reader of the prepared remarks", "Alone", "Jointly", "Alone", "Jointly"], rows, "lrrrr", best=[1, 2, 3, 4],
          pre="& \\multicolumn{2}{c}{Strict clock, $r^{A_f}$} & \\multicolumn{2}{c}{First transcript, $r^{P}$} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")  # fmt: skip


# ---------------------------------------------------------------------------------- part 3b
def change_from_previous(df: pd.DataFrame, col: str, days: int = 200) -> pd.Series:
    """Level minus the level at the firm's previous call, if that call was at most `days` earlier.
    Reproduces the d_tone_* columns of the panel exactly from its tone_* columns."""
    d = df.sort_values(["permno", "call_date"])
    by = d.groupby("permno")
    return (d[col] - by[col].shift(1)).where(d["call_date"] - by["call_date"].shift(1) <= pd.Timedelta(days=days)).reindex(df.index)  # fmt: skip


def call_readers(df: pd.DataFrame, handoff: Path, periods: dict) -> None:
    """The dictionary as a second reader of the calls: same groups, same change, same portfolio rule."""
    f = handoff / "data" / "dictionary_call_counts.parquet"
    if not f.exists():
        print(f"no {f.name}: tables/call_readers.tex is left as it is")
        return
    from newsalpha.extraction.call_text import dictionary_tone

    g3 = ["prep", "ans", "q"]
    for g in g3:  # the function must give back the panel's own FinBERT changes before it is trusted
        mine = change_from_previous(df, f"tone_{g}")
        assert mine.notna().equals(df[f"d_tone_{g}"].notna()) and np.allclose(
            mine.dropna(), df[f"d_tone_{g}"].dropna()
        )
    d = df.merge(dictionary_tone(pd.read_parquet(f)), on="transcriptid", how="left")
    d.index = df.index
    out: dict = {"level_corr": {}, "change_corr": {}}
    for kind in ["lm", "lmw"]:
        for g in g3:
            d[f"d_{kind}_{g}"] = change_from_previous(d, f"{kind}_{g}")
            d[f"z_d_{kind}_{g}"] = trailing_z(d, f"d_{kind}_{g}")
        d[f"sig_{kind}"] = d[[f"z_d_{kind}_{g}" for g in g3]].mean(axis=1, skipna=False)
    for g in g3:
        out["level_corr"][g] = float(d[[f"tone_{g}", f"lm_{g}"]].corr(method="spearman").iloc[0, 1])
        out["change_corr"][g] = float(
            d[[f"d_tone_{g}", f"d_lm_{g}"]].corr(method="spearman").iloc[0, 1]
        )
    common = d[["sig", "sig_lm", "sig_lmw"]].notna().all(axis=1)
    d.loc[~common, ["sig", "sig_lm", "sig_lmw"]] = np.nan
    out["calls"] = int((common & periods["all"]).sum())
    out["signal_corr"] = float(d.loc[common, ["sig", "sig_lm"]].corr(method="spearman").iloc[0, 1])
    r = d[common & periods["all"]].copy()
    for k in ["sig", "sig_lm", "sig_lmw"]:
        r[k + "_s"] = (r[k] - r[k].mean()) / r[k].std()
    reg = {}
    for y in ["r_A", "r_Af"]:
        for nm, sub in [("all", r), ("test", r[r["call_date"] >= TEST])]:
            for xs in [["sig_s"], ["sig_lm_s"], ["sig_lmw_s"], ["sig_s", "sig_lm_s"]]:
                b, t, n = fe_ols(sub, y, xs)
                reg[f"{y}|{nm}|{'+'.join(x[:-2] for x in xs)}"] = {
                    x[:-2]: [float(b[x]), float(t[x])] for x in xs
                } | {"n": n}
    out["reg"] = reg
    pos = {k: trailing_positions(d, k) for k in ["sig", "sig_lm", "sig_lmw"]}
    pos["agree"] = pd.Series(0.0, index=d.index)
    pos["agree"][(pos["sig"] == 1) & (pos["sig_lm"] == 1)] = 1.0
    pos["agree"][(pos["sig"] == -1) & (pos["sig_lm"] == -1)] = -1.0
    port = {
        k: {
            ret: {p: stats(daily_ls(d, m, v, ret)) for p, m in periods.items()}
            for ret in ["r_A", "r_Af"]
        }
        for k, v in pos.items()
    }
    for k, v in pos.items():  # after each position's quoted cost, strict clock, full period
        port[k]["net"] = net_stats(net_ls(d, periods["all"], v, "r_Af", "c_Af"))
    out["portfolio"] = port
    m = common & periods["all"]
    out["overlap"] = {"long": float(((pos["sig"] == 1) & (pos["sig_lm"] == 1))[m].sum() / (pos["sig"] == 1)[m].sum()),
                      "short": float(((pos["sig"] == -1) & (pos["sig_lm"] == -1))[m].sum() / (pos["sig"] == -1)[m].sum()),
                      "opposite": float(((pos["sig"] * pos["sig_lm"]) == -1)[m].sum() / (pos["sig"] != 0)[m].sum())}  # fmt: skip
    for ret in ["r_A", "r_Af"]:
        j = pd.concat(
            [
                daily_ls(d, periods["all"], pos["sig"], ret),
                daily_ls(d, periods["all"], pos["sig_lm"], ret),
            ],
            axis=1,
            keys=["f", "l"],
        ).dropna()
        out[f"diff_{ret}"] = {
            "days": len(j),
            "corr": float(j.corr().iloc[0, 1]),
            "mean": float((j["l"] - j["f"]).mean()),
            "t": float(tstat(j["l"] - j["f"])),
        }
    NUM["call_readers"] = out

    def cell(key, x):
        v = reg[key][x]
        return f"{v[0]:+.2f} ({v[1]:.1f})"

    def port_cells(a: dict) -> list[str]:
        x = a["r_Af"]
        return [bt(a["r_A"]["all"]), bt(x["val"]), bt(x["test"]), bt(x["all"]), f"{a['net']['sr_net']:.2f}", f"{a['net']['dsr_net']:.2f}", f"{x['all']['breakeven']:.0f}"]  # fmt: skip

    rows = [[lab, cell(f"r_Af|all|{k}", k), cell("r_Af|all|sig+sig_lm", k), *port_cells(port[k])]
            for lab, k in [("FinBERT sentence tone", "sig"), ("Dictionary (LM) tone", "sig_lm")]]  # fmt: skip
    rows += ["mid", ["Both readers agree", "", "", *port_cells(port["agree"])]]
    table("call_readers", ["Reader of the calls", "Alone", "Jointly", "All", "To 2024-03", "From 2024-04", "All", "SR, net", "DSR, net", "Break-even"],
          rows, "lrrrrrrrrr", best=list(range(1, 10)),
          pre="& \\multicolumn{2}{c}{Slope on $r^{A_f}$} & Entry $+15$ min & \\multicolumn{6}{c}{Strict entry: bp per day ($t$), then full-period ratios} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-4}\\cmidrule(lr){5-10}")  # fmt: skip


# ---------------------------------------------------------------------------------- first write-up
def first_writeup(handoff: Path) -> None:
    """Sanket's association tables (results/assoc_*.csv), reformatted; no number is recomputed here."""

    def cell(v):
        if not isinstance(v, str):
            return "" if pd.isna(v) else str(v)
        b, t = v.replace("(", "").replace(")", "").split()
        return f"{float(b):+.2f} ({float(t):.1f})"

    loc = pd.read_csv(handoff / "results" / "assoc_localisation.csv").set_index("score")
    names = {"sue_std": "Earnings surprise (SUE)", "tone_prn": "Press release: narrative tone", "tone_prq": "Press release: quote tone",
             "tone_prep": "Call: prepared-remarks tone", "tone_ans": "Call: answers tone", "tone_q": "Call: analyst-question tone",
             "d_tone_prep": "Change in prepared-remarks tone", "d_tone_ans": "Change in answers tone", "d_tone_q": "Change in question tone",
             "gap_prep_minus_press": "Call minus press-release tone"}  # fmt: skip
    rows = []
    for k, lab in names.items():
        rows.append(
            [lab, *[cell(loc.loc[k, c]) for c in ["d_LS", "d_SA", "r_A", "car_5", "car_20"]]]
        )
        if k in ("sue_std", "tone_prq", "tone_q", "d_tone_q"):
            rows.append("mid")
    table(
        "localisation",
        [
            "Score",
            "$d^{LS}$: before the call",
            "$d^{SA}$: call start to entry",
            "$r^{A}$: after call",
            "$+5$ days",
            "$+20$ days",
        ],
        rows,
        "lrrrrr",
    )
    NUM["localisation"] = {
        k: {c: loc.loc[k, c] for c in ["d_LS", "d_SA", "r_A", "car_5", "car_20"]}
        | {"n": int(loc.loc[k, "n"])}
        for k in names
    }
    lad = pd.read_csv(handoff / "results" / "assoc_ladder.csv")
    lad = lad[lad["target"] == "r_A"]
    labs = [
        "M1: numbers, reaction, controls",
        "M2: + press-release tone",
        "M3: + call tone",
        "M4: + change in call tone",
    ]
    rows = [[lab, f"{r['within_R2_%']:.2f}", *[cell(r[c]) for c in ["tone_prn", "tone_prq", "tone_prep", "d_tone_prep", "d_tone_ans", "d_tone_q"]]]
            for lab, (_, r) in zip(labs, lad.iterrows(), strict=True)]  # fmt: skip
    NUM["ladder_n"] = int(lad["n"].iloc[0])
    table(
        "ladder",
        [
            "Model",
            "$R^2$ (\\%)",
            "Press narrative",
            "Press quotes",
            "Prepared tone",
            "$\\Delta$ prepared",
            "$\\Delta$ answers",
            "$\\Delta$ questions",
        ],
        rows,
        "lrrrrrrr",
    )
    rob = pd.read_csv(handoff / "results" / "assoc_robustness.csv").set_index("sample")
    keep = {"all, r_A": "All events", "strict clock (after final transcript), r_Af": "Strict clock: entry after the final transcript",
            "press filed before entry only, r_A": "Press release filed before entry", "2020+, r_A": "2020 onward",
            "test period >= 2024-04, r_A": "April 2024 onward", "pre-open calls, r_A": "Calls before the open",
            "after-close calls, r_A": "Calls after the close"}  # fmt: skip
    table(
        "robust",
        ["Sample", "Events", "$\\Delta$ prepared-remarks tone"],
        [
            [lab, f"{int(rob.loc[k, 'n']):,}", cell(rob.loc[k, "d_tone_prep"])]
            for k, lab in keep.items()
        ],
        "lrr",
    )


# ---------------------------------------------------------------------------------- part 4
def release_study(run: Path) -> None:
    r = json.loads((run / "ablation.json").read_text())
    d = pd.DataFrame([{"block": b["block"], **x} for b in r["blocks"] for x in b["decay"]])
    order = [b["block"] for b in r["blocks"]]
    sh = d[d["variant"] == "short_only_hedged"].pivot(
        index="delay_min", columns="block", values="gross_bps"
    )[order]
    ns = d[d["variant"] == "short_only_hedged"].pivot(
        index="delay_min", columns="block", values="n_trades"
    )[order]
    ls = d[d["variant"] == "long_short_hedged"].pivot(
        index="delay_min", columns="block", values="gross_bps"
    )[order]
    nl = d[d["variant"] == "long_short_hedged"].pivot(
        index="delay_min", columns="block", values="n_trades"
    )[order]
    lg = ((ls * nl) - (sh * ns)) / (
        nl - ns
    )  # the long leg, implied by the two variants sharing their shorts
    lg = lg.drop(columns=order[0])
    NUM["release"] = {"short_mean": {k: float(v) for k, v in sh.mean().items()}, "long_mean": {k: float(v) for k, v in lg.mean().items()},
                      "long_min": float(lg.min().min()), "long_max": float(lg.max().max()), "long_cells": int(lg.size), "long_neg": int((lg < 0).sum().sum())}  # fmt: skip
    names = {"B_drift": "No information\n(drift only)", "B0_price": "B0\nprices", "B1_price_numbers": "B1\n+ surprise",
             "B2_text_dictionary": "B2\n+ dictionary", "B3_llm": "B3\n+ LLM"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    for i, k in enumerate(order):
        ax.plot([i - 0.12] * 2, [sh[k].min(), sh[k].max()], color=BLUE, lw=1.2, alpha=0.45)
        ax.plot(
            i - 0.12,
            sh[k].mean(),
            "o",
            color=BLUE,
            ms=6,
            mec="white",
            mew=1.2,
            label="shorts" if i == 0 else None,
        )
        ax.text(
            i - 0.12,
            sh[k].max() + 5,
            f"{sh[k].mean():+.0f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        if k in lg:
            ax.plot([i + 0.12] * 2, [lg[k].min(), lg[k].max()], color=ORANGE, lw=1.2, alpha=0.45)
            ax.plot(
                i + 0.12,
                lg[k].mean(),
                "s",
                color=ORANGE,
                ms=5.5,
                mec="white",
                mew=1.2,
                label="longs (implied)" if i == 1 else None,
            )
            ax.text(
                i + 0.2, lg[k].mean(), f"{lg[k].mean():+.0f}", ha="left", va="center", fontsize=7.5
            )
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylim(top=62)
    ax.set_xticks(range(len(order)), [tr(names.get(k, k)) for k in order])
    ax.set_ylabel("return per trade at bid/ask, bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "release_legs")


def main() -> None:
    global LANG, TAB, FIG
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a != "zh"]
    if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "zh":
        LANG, TAB, FIG = "zh", HERE / "tables_zh", HERE / "figures_zh"
        plt.rcParams["font.family"] = [
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "PingFang SC",
            "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False
    handoff = Path(args[0])
    qdir = Path(args[1]) if len(args) > 1 else HERE.parent / "results" / "data"
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    df = pd.read_parquet(handoff / "data" / "event_panel.parquet")
    add_costs(df, handoff)
    df["q"] = pd.PeriodIndex(df["call_date"], freq="Q")
    NUM["panel"] = {"calls": len(df), "firms": int(df["permno"].nunique()), "with_rA": int(df["r_A"].notna().sum()),
                    "with_signal": int(df[list(GROUPS.values())].notna().all(axis=1).sum()),
                    "first": str(df["call_date"].min().date()), "last": str(df["call_date"].max().date()),
                    "sd": {k: float(df[k].std()) for k in ["d_LS", "d_SA", "r_A", "r_Af"]}}  # fmt: skip
    periods = portfolio(df)
    other_tests(df, periods)
    trading_metrics(df, periods, qdir)
    cost_macros(df, periods)
    NUM["positions"] = {
        "all": int((df.loc[periods["all"], "pos"] != 0).sum()),
        "test": int((df.loc[periods["test"], "pos"] != 0).sum()),
    }
    explain(df, periods)
    underreaction(df, periods)
    ml_models(design_search(df, handoff))
    model_macros()
    qwen_calls(df, handoff)
    readers(df, qdir)
    call_readers(df, handoff, periods)
    first_writeup(handoff)
    runs = sorted((HERE.parent / "results" / "runs").glob("wrds_earnings_baseline_*"))
    if runs:
        release_study(runs[-1])
    if LANG == "en":
        (HERE / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(f"wrote {TAB.name}/ and {FIG.name}/")


if __name__ == "__main__":
    main()
