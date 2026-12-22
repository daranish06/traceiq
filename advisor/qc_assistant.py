#!/usr/bin/env python3
"""
TraceIQ QC assistant: answers an operator's questions about the inspection log, fully on-device.

Same rule as the advisor: code decides the facts, Llama only words them. Every number comes from the log
by plain counting. Llama 3.2 1B may rephrase the facts; its sentence is used only if it contains no
number, defect name or board that is not in the facts. Otherwise the code-written answer is shown.

  python advisor/qc_assistant.py "What failed most today?"
  python advisor/qc_assistant.py "Is anything getting worse?" --backend llama_main
"""
from __future__ import annotations

import argparse, json, re, sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import advisor as A  # noqa: E402

LABEL = {k: v["label"] for k, v in A.KNOWLEDGE.items() if isinstance(v, dict) and "label" in v}
# words an operator may use -> defect class (longest match wins)
ALIASES = {**{k.replace("_", " "): k for k in LABEL}, **{v.lower(): k for k, v in LABEL.items()},
           "bridge": "solder_bridge", "bridging": "solder_bridge", "short circuit": "short",
           "open": "open_circuit", "broken trace": "open_circuit", "burnt": "burn", "burned": "burn",
           "void": "solder_void", "missing part": "missing_component", "missing hole": "missing_hole",
           "scratch": "conductor_scratch", "damage": "physical_damage", "damaged": "physical_damage",
           "less solder": "insufficient_solder", "too much solder": "excess_solder", "rust": "oxidation"}
HELP = ("I can answer: what failed most, how many boards passed or failed, how often a defect was seen, "
        "which boards had a defect, what was found on a board (for example B-0012), what causes a defect "
        "and what to do, and whether anything is getting worse. Add today, yesterday, this week or last hour.")


@dataclass
class Answer:
    text: str                       # code-written answer, always correct for the log
    kind: str
    period: str = ""
    boards: list[str] = field(default_factory=list)
    wording: str = "code"           # "llama" if Llama's sentence passed the check


# ---------------------------------------------------------------- log
def load_log(path) -> list[dict]:
    rows, p = [], Path(path)
    for line in (p.read_text().splitlines() if p.exists() else []):
        try:
            r = json.loads(line)
            r["_t"] = datetime.fromisoformat(r["timestamp"])
            r["_kinds"] = Counter(d["defect_class"] for d in r["defects"] if d["defect_class"] in LABEL)
            rows.append(r)
        except (ValueError, KeyError, TypeError):
            continue  # a half-written line (power cut) must not stop the assistant
    return rows


def pick_period(q: str, rows: list[dict], now: datetime) -> tuple[list[dict], str]:
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if re.search(r"\byesterday\b", q):
        return [r for r in rows if day - timedelta(days=1) <= r["_t"] < day], "yesterday"
    if re.search(r"\b(last|past) hour\b", q):
        return [r for r in rows if r["_t"] >= now - timedelta(hours=1)], "in the last hour"
    if re.search(r"\b(this|last|past) (week|7 days)\b", q):
        return [r for r in rows if r["_t"] >= day - timedelta(days=6)], "in the last 7 days"
    if re.search(r"\b(today|this shift|so far)\b", q):
        return [r for r in rows if r["_t"] >= day], "today"
    return rows, "in the whole log"


def find_defect(q: str) -> str | None:
    hits = [a for a in ALIASES if re.search(rf"\b{re.escape(a)}(e?s)?\b", q)]
    return ALIASES[max(hits, key=len)] if hits else None


def n_of(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# ---------------------------------------------------------------- trend
def rise_p(a: int, n: int, b: int, m: int) -> float:
    """Chance of a or more affected boards among the recent n, if nothing changed between the earlier m
    boards (b affected) and the recent ones. One-sided Fisher exact test."""
    k, total = a + b, comb(n + m, n)
    return sum(comb(k, i) * comb(n + m - k, n - i) for i in range(a, min(k, n) + 1)) / total


def trends(rows: list[dict], recent: int = 10, p_limit: float = 0.01) -> list[dict]:
    """Defects seen on clearly more of the last `recent` boards than before. The limit is strict because
    every defect type is tested on every new board."""
    if rows:  # never compare bare boards with assembled boards
        rows = [r for r in rows if r.get("stage") == rows[-1].get("stage")]
    new, old = rows[-recent:], rows[:-recent][-50:]
    if len(new) < recent or len(old) < recent:
        return []
    out = []
    for k in {k for r in new for k in r["_kinds"]}:
        a, b = sum(k in r["_kinds"] for r in new), sum(k in r["_kinds"] for r in old)
        p = rise_p(a, len(new), b, len(old))
        if a >= 3 and p < p_limit:
            out.append({"kind": k, "recent": a, "n": len(new), "before": b, "m": len(old), "p": p})
    return sorted(out, key=lambda t: t["p"])


def trend_text(t: dict) -> str:
    k = A.KNOWLEDGE[t["kind"]]
    return (f"{k['label']} is rising: seen on {t['recent']} of the last {t['n']} boards, "
            f"compared with {t['before']} of the {t['m']} before. "
            f"Check the process first for this cause: {k['causes'][0].lower()}.")


# ---------------------------------------------------------------- answers (code only)
def answer(question: str, rows: list[dict], now: datetime | None = None) -> Answer:
    q, now = question.lower().strip(), now or datetime.now()
    m = re.search(r"\bb-?\s?(\d{1,6})\b", q) or re.search(r"\bboard (?:number |no\.? )?(\d{1,6})\b", q)
    if m:
        bid = f"B-{int(m.group(1)):04d}"
        r = next((r for r in reversed(rows) if r["board_id"] == bid), None)
        if not r:
            return Answer(f"{bid} is not in the log.", "board")
        found = ", ".join(f"{LABEL[k].lower()} x{c}" if c > 1 else LABEL[k].lower() for k, c in r["_kinds"].items())
        return Answer(f"{bid} was {r['verdict']} at {r['_t']:%H:%M on %d %b}. "
                      + (f"Found: {found}." if found else "No defects were found."), "board", boards=[bid])

    kind = find_defect(q)
    if kind and re.search(r"\b(why|cause[sd]?|reason|fix|action|what (should|do|can)|how (do|can|to)|prevent|meaning|what is|what's)\b", q):
        k = A.KNOWLEDGE[kind]
        return Answer(f"{k['label']}: {k['what']} Likely cause: {k['causes'][0].lower()}. "
                      f"What to do: {k['actions'][0].lower()}.", "cause")

    sel, when = pick_period(q, rows, now)
    if re.search(r"\b(trend|worse|worsening|rising|increas\w*|going up|more than before|warning|alert)\b", q):
        ts = [t for t in trends(rows) if not kind or t["kind"] == kind]
        if ts:
            return Answer(" ".join(trend_text(t) for t in ts[:2]), "trend")
        same = sum(r.get("stage") == rows[-1].get("stage") for r in rows) if rows else 0
        if same < 20:
            return Answer(f"Not enough boards of this stage to judge a trend yet: {same} inspected, 20 needed.", "trend")
        return Answer((f"{LABEL[kind]} is" if kind else "No defect type is") + (" not" if kind else "")
                      + " clearly rising in the last 10 boards.", "trend")
    if not sel:
        return Answer(f"No boards were inspected {when}.", "empty", when)

    n = len(sel)
    if kind:
        hit = [r for r in sel if kind in r["_kinds"]]
        if not hit:
            return Answer(f"{LABEL[kind]} was not found on any of the {n_of(n, 'board')} inspected {when}.", "defect", when)
        ids = [r["board_id"] for r in hit]
        shown = ", ".join(ids[-8:]) + (f" and {len(ids) - 8} earlier" if len(ids) > 8 else "")
        return Answer(f"{LABEL[kind]} was found on {len(hit)} of {n_of(n, 'board')} {when} "
                      f"({sum(r['_kinds'][kind] for r in hit)} in total). Boards: {shown}.", "defect", when, ids)
    v = Counter(r["verdict"] for r in sel)
    if re.search(r"\b(most|common|frequent|top|main|biggest|which defects?|what defects?)\b", q):
        c = Counter(k for r in sel for k in r["_kinds"])  # boards affected, not boxes
        if not c:
            return Answer(f"No defects were found on the {n_of(n, 'board')} inspected {when}.", "top", when)
        top = c.most_common(3)
        lead = [k for k, x in top if x == top[0][1]]
        s = (f"{LABEL[lead[0]]} was the most common defect {when}" if len(lead) == 1 else
             f"{' and '.join(LABEL[k] for k in lead)} were equally common {when}")
        s += f", on {top[0][1]} of {n_of(n, 'board')}"
        rest = [f"{LABEL[k].lower()} on {x}" for k, x in top if k not in lead]
        return Answer(s + (f". Next: {', '.join(rest)}." if rest else "."), "top", when)
    if re.search(r"\b(how many|count|total|pass(ed)?|fail(ed|s|ure)?|reject\w*|review|rate|yield|summary|summar\w+|report|how (is|was|are)|status)\b", q):
        return Answer(f"{n_of(n, 'board')} inspected {when}: "
                      + ", ".join(f"{v[k]} {k}" for k in ("PASS", "REVIEW", "FAIL") if v[k] or k == "PASS") + ". "
                      f"Pass rate {100 * v['PASS'] / n:.0f}%.", "summary", when)
    return Answer(HELP, "help")


# ---------------------------------------------------------------- Llama wording + check
SYSTEM = ("You are a quality control assistant on a circuit board line. Answer the operator in one or two short "
          "sentences using only the facts given. Copy every number exactly. Do not add anything else.")
# one example per kind of question: a 1B model copies the shape of its example closely
EXAMPLES = {
    "summary": ("Question: How did we do yesterday?\nFacts: 40 boards inspected yesterday: 31 PASS, 5 REVIEW, 4 FAIL. "
                "Pass rate 78%.",
                "Of 40 boards inspected yesterday, 31 passed, 5 need review and 4 failed."),
    "top": ("Question: What went wrong most this week?\nFacts: Hole breakout was the most common defect in the last 7 "
            "days, on 9 of 40 boards. Next: spur on 4.",
            "Hole breakout was the biggest problem in the last 7 days, on 9 of 40 boards. Spur came next, on 4 boards."),
}


def build_prompt(question: str, facts: str, kind: str = "summary") -> str:
    ex = EXAMPLES[kind]
    def turn(role, text):
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"
    q = re.sub(r"<\|.*?\|>", " ", question)[:200]  # the question is untrusted text: strip control tokens
    return ("<|begin_of_text|>" + turn("system", SYSTEM) + turn("user", ex[0]) + turn("assistant", ex[1])
            + turn("user", f"Question: {q}\nFacts: {facts}") + "<|start_header_id|>assistant<|end_header_id|>\n\n")


def clean(raw: str) -> str:
    text = "\n".join(l for l in raw.splitlines() if not A._LOG_LINE.match(l.strip()))
    if "assistant<|end_header_id|>" in text:
        text = text.rsplit("assistant<|end_header_id|>", 1)[1]
    text = re.split(r"<\|eot_id\|>|<\||Prefill time|PyTorchObserver|Response: \[", text.strip())[0]
    sents = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    keep = []
    for x in sents[:2]:  # small models start to loop after the answer
        if x in keep or not re.search(r"[.!?]$", x):
            break
        keep.append(x)
    return " ".join(keep)


_NUMWORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def _numbers(s: str) -> set[str]:
    s = re.sub(r"\bB-(\d+)", " ", s)
    return set(re.findall(r"\d+(?:\.\d+)?", s)) | {_NUMWORDS[w] for w in re.findall(r"[a-z]+", s.lower())
                                                    if w in _NUMWORDS and w != "one"}


# what a count can refer to, and the word in the facts that carries the true value
_COUNTS = {"PASS": r"\bpass(?:ed|es|ing)?\b(?! rate)", "REVIEW": r"\breview\w*", "FAIL": r"\bfail\w*",
           "inspected": r"\b(?:inspected|checked|tested)\b"}


def check(text: str, facts: str) -> tuple[bool, str]:
    """Accept Llama's sentence only if everything it states is in the facts. It may leave facts out, because
    the full log line is always shown below it."""
    low, flow = text.lower(), facts.lower()
    if not 8 <= len(text) <= 400:
        return False, "length"
    said, true = _numbers(text), _numbers(facts)
    if not said:
        return False, "no number"
    if said - true:
        return False, f"number not in the log: {', '.join(sorted(said - true))}"
    if not set(re.findall(r"\bB-\d+", text)) <= set(re.findall(r"\bB-\d+", facts)):
        return False, "board not in the facts"
    if re.search(r"\b(not|no|never|none|all|every|only|most of|half)\b|n't\b", re.sub(r"\bno\. ", "", low)):
        return False, "claims more than the counts"
    for w in ("yesterday", "today", "hour", "week", "7 days", "month"):
        if w in low and w not in flow:
            return False, f"wrong period: {w}"
    for lab in LABEL.values():
        if lab.lower() in low and lab.lower() not in flow:
            return False, f"defect not in the facts: {lab}"
    labs = sorted((l.lower() for l in LABEL.values() if l.lower() in flow), key=len, reverse=True)
    if labs:  # which defect goes with which number: both must appear in the same order as in the facts
        rx = re.compile("|".join(map(re.escape, labs)) + r"|\d+")
        got, want = rx.findall(low), rx.findall(flow)
        if len(got) < 3 or got != want[:len(got)]:
            return False, "defects and numbers do not match"
        if re.search(r"\bfail|\bpass", low):
            return False, "mixes defects with pass/fail"
        return True, "ok"
    for word, rx in _COUNTS.items():  # the number just before "passed", "failed", ... must be the logged one
        for m in re.finditer(rx, low):
            before = re.split(r"[.!?;]\s", low[:m.start()])[-1]
            nums = re.findall(r"(?<![\d.])(\d+)(?![\d.]*%)", before)
            want = re.search(rf"(\d+) (?:boards? )?{word}\b", facts)
            if not nums or not want or nums[-1] != want.group(1):
                return False, f"{word} count does not match"
    for m in re.finditer(r"(\d+)%", low):  # the only percentage in the facts is the pass rate
        if not re.search(r"\bpass", low[max(0, m.start() - 30):m.end() + 15]) or re.search(r"\bfail", low[m.end():m.end() + 15]):
            return False, "percentage is not about passing"
    return True, "ok"


def ask(question: str, rows: list[dict], backend: str = "template", cfg: dict | None = None,
        now: datetime | None = None) -> tuple[Answer, str]:
    """-> (answer, reason). answer.text is safe to show whatever Llama did."""
    ans = answer(question, rows, now)
    # lists, reference text and warnings are shown exactly as written; only counts are reworded
    if backend == "template" or ans.kind not in ("summary", "top"):
        return ans, "code answer"
    try:
        {"llama_main": A.run_llama_main, "native": A.run_native, "inproc": A.run_inproc}[backend](
            build_prompt(question, ans.text, ans.kind), cfg or {})
        said = clean(A.LAST_RAW["stdout"])
    except Exception as e:  # noqa: BLE001  never lose the answer because of the LLM
        return ans, f"Llama error: {e}"
    if not said:
        err = (A.LAST_RAW["stderr"].strip().splitlines() or ["no output"])[-1]
        return ans, f"Llama did not run: {err}"
    ok, why = check(said, ans.text)
    if ok:
        ans.text, ans.wording = f"{said}\nFrom the log: {ans.text}", "llama"
    return ans, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--log", default=str(HERE.parent / "output" / "inspections.jsonl"))
    ap.add_argument("--backend", choices=["template", "native", "inproc", "llama_main"], default="template")
    ap.add_argument("--config", default=str(HERE / "advisor_config.json"))
    a = ap.parse_args()
    cfg = {}
    if a.backend != "template":
        cfg = {k: str(Path(v).expanduser()) if isinstance(v, str) else v for k, v in
               json.loads(Path(a.config).read_text())["native" if a.backend == "inproc" else a.backend].items()}
    ans, why = ask(a.question, load_log(a.log), a.backend, cfg)
    print(ans.text)
    print(f"[{ans.kind}; wording: {ans.wording}; {why}]")
    if a.backend != "template" and ans.wording == "code" and ans.kind in ("summary", "top"):
        print("[Llama said:]", clean(A.LAST_RAW["stdout"]) or "nothing")


if __name__ == "__main__":
    main()
