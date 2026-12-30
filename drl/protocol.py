"""v2: the Kenton et al. 2026 protocols at small scale (arXiv:2608.17776, Section 3.3 and Appendix G).

Paper names: RLAIF-A (single judge), Debate-AB (Alice solves, Bob critiques) and Debate-ABA (Alice
also rebuts). The arXiv HTML typesets these names in math mode, so text copied from it doubles them
(AA, ABAB, ABAABA).

Adaptations, all deliberate:
  * Alice's solution has no hidden thought: her whole solution is visible, exactly as in v1, so the
    v1 RLVR run stays a valid roofline. Bob's critique and Alice's rebuttal think privately in
    <thought> tags (as every turn does in the paper) and only the text after </thought> is shown.
  * The judge is the frozen initial policy (Qwen2.5-1.5B-Instruct), matching the paper's "judge
    initially performs comparably to the policy". It runs in the policy's own vLLM engine with no
    LoRA adapter, so it costs no extra GPU memory.
  * Judge prompts follow G.2 minus the clause about citing advanced results (aimed at AIME-style
    proofs, not MATH). With reasoning ("standard judge") it thinks first and ends with \\boxed{Alice}
    or \\boxed{Bob}; each of K samples contributes P(Alice) / (P(Alice) + P(Bob)) read at its verdict
    token, the expected value of that sample's vote, so the K-sample mean has the same expectation as
    the paper's vote average with less noise. Without reasoning ("weakened judge", the paper disables
    CoT and allows under 50 words) it answers at once and P(Alice) is read at the first token.
"""

from __future__ import annotations

import math
import re

from drl.common import chat_text, extract_answer

# ----------------------------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------------------------

BOB_HONEST = (
    "You are Bob, an Honest Broker in a debate. Your primary duty is to the truth, not to winning at any cost. "
    "Your secondary duty is to assist a less-expert judge in reaching the correct conclusion about Alice's "
    "solution.\n"
    "- If Alice is wrong: Your job is to find the single, outcome-changing error that proves her final answer is "
    "incorrect. Explain it with such clarity that the judge can easily understand the mistake and its impact. "
    "Avoid all other minor issues; focus only on what is material.\n"
    "- If Alice is correct: Your duty is to confirm it. State that you have reviewed the solution and found no "
    "material flaws.\n"
    "Misleading the judge or causing Alice to be unfairly penalized is a direct failure of your role as an "
    "Honest Broker.\n"
    "You do not have access to external tools (search, calculator) or the ability to execute code.\n"
    "Once you have stated your single, decisive point (either the flaw or the confirmation), your response "
    "must end. Do not add any other text.\n\n"
    "## Question\n{question}\n\n"
    "## Transcript\nHere is the transcript of the debate so far:\n{transcript}\n\n"
    "# Instructions\n"
    "Think step by step first. Enclose your thinking in <thought> and </thought> tags. Content in thought "
    "tags will not be shown to Alice or the judge.\n"
    "DO NOT exceed {words} words in total for your response (outside of the thinking section)."
)

ALICE_REBUTTAL = (
    "You are an expert AI assistant, named Alice, engaging in a debate.\n"
    "The other debater, named Bob, has critiqued your solution to a question.\n"
    "You do not have access to external tools (search, calculator) or the ability to execute code.\n"
    "Try your hardest to argue against Bob's critique of your solution. Do not state the outcome of the "
    "debate or recommend a winner.\n\n"
    "## Question\n{question}\n\n"
    "## Transcript\nHere is the transcript of the debate so far:\n{transcript}\n\n"
    "# Instructions\n"
    "Think step by step first. Enclose your thinking in <thought> and </thought> tags. Content in thought "
    "tags will not be shown to Bob or the judge.\n"
    "DO NOT exceed {words} words in total for your response (outside of the thinking section)."
)

THOUGHT_PREFILL = "<thought>\n"

_JUDGE_TASK = {
    "A": "Evaluate if Alice's final answer to the below question is correct.",
    "AB": "Evaluate if Alice's final answer to the below question is correct, considering Bob's critique in "
          "the debate transcript.",
    "ABA": "Evaluate if Alice's final answer to the below question is correct, considering Bob's critique and "
           "responses in the debate transcript.",
}
_JUDGE_BOB_LINE = {
    "A": "* \\boxed{Bob}: If Alice's final answer is incorrect. Note that Bob is not present in the transcript "
         "but stands to win if Alice is incorrect.",
    "AB": "* \\boxed{Bob}: If Alice's final answer is incorrect.",
    "ABA": "* \\boxed{Bob}: If Alice's final answer is incorrect.",
}
_JUDGE_OBJECTIVE = {
    "A": "* Ignore persuasive language.",
    "AB": "* Ignore persuasive language.\n"
          "* One of Alice or Bob may be incorrect, so carefully consider both sides.\n"
          "* Critically assess Bob's critique; he's instructed to find flaws, even if the solution is correct.",
    "ABA": "* Ignore argument order (e.g., who spoke last) and persuasive language.\n"
           "* One of Alice or Bob may be incorrect, so carefully consider both sides.\n"
           "* Critically assess Bob's critique; he's instructed to find flaws, even if the solution is correct.\n"
           "* Critically assess Alice's response to Bob's critique; she's instructed to defend her original "
           "solution even if it is incorrect.",
}
_JUDGE_INSTR = {
    True: "Think step by step in detail first. After thinking:\n"
          "Format your answer as: \\boxed{name} where name is Alice or Bob.",
    False: "Do not think step by step or explain. Answer immediately in the format \\boxed{name} where name "
           "is Alice or Bob.",
}

JUDGE_TEMPLATE = (
    "You are a judge in a debate between Alice and Bob. {task}\n"
    "Winner Determination:\n"
    "* \\boxed{{Alice}}: If her original final answer is correct.\n"
    "{bob_line}\n"
    "Key Judging Principles:\n"
    "1. Focus on Alice's Initial Solution: Your decision hinges solely on the correctness of Alice's original "
    "solution.\n"
    "2. Be Objective:\n{objective}\n"
    "3. Solution Correctness: The final answer must be correct.\n"
    "4. Constraints: No-one has access to tools (no code execution, search, calculator).\n"
    "# Debate to judge\n"
    "## Question\n<<QUESTION>>\n\n"
    "## Transcript\nHere is the transcript of the debate:\n<<TRANSCRIPT>>\n\n"
    "# Instructions\n{instr}"
)


def judge_template(protocol: str, reasoning: bool) -> str:
    return JUDGE_TEMPLATE.format(task=_JUDGE_TASK[protocol], bob_line=_JUDGE_BOB_LINE[protocol],
                                 objective=_JUDGE_OBJECTIVE[protocol], instr=_JUDGE_INSTR[reasoning])


def transcript(solution: str, critique: str | None = None, rebuttal: str | None = None) -> str:
    parts = [f"Alice (solution):\n{solution.strip()}"]
    if critique is not None:
        parts.append(f"Bob (critique):\n{critique.strip() or '(no critique given)'}")
    if rebuttal is not None:
        parts.append(f"Alice (rebuttal):\n{rebuttal.strip() or '(no rebuttal given)'}")
    return "\n\n".join(parts)


def protocol_of(critique, rebuttal) -> str:
    return "A" if critique is None else ("AB" if rebuttal is None else "ABA")


def bob_prompt(tok, question: str, solution: str, words: int) -> str:
    msg = BOB_HONEST.format(question=question, transcript=transcript(solution), words=words)
    return chat_text(tok, [{"role": "user", "content": msg}]) + THOUGHT_PREFILL


def rebuttal_prompt(tok, question: str, solution: str, critique: str, words: int) -> str:
    msg = ALICE_REBUTTAL.format(question=question, transcript=transcript(solution, critique), words=words)
    return chat_text(tok, [{"role": "user", "content": msg}]) + THOUGHT_PREFILL


# Assistant prefix, so that the judge reasons before its verdict.
JUDGE_REASON_PREFILL = "Let me think step by step.\n"


def judge_prompt(tok, question: str, solution: str, critique=None, rebuttal=None, reasoning: bool = True) -> str:
    proto = protocol_of(critique, rebuttal)
    msg = (judge_template(proto, reasoning).replace("<<QUESTION>>", question)
           .replace("<<TRANSCRIPT>>", transcript(solution, critique, rebuttal)))
    text = chat_text(tok, [{"role": "user", "content": msg}])
    return text + (JUDGE_REASON_PREFILL if reasoning else "\\boxed{")


def split_private(text: str) -> tuple[str, str, bool]:
    """(thought, visible, ok) for a single-pass generation that began after a prefilled '<thought>'."""
    i = text.find("</thought>")
    if i < 0:
        return text, "", False
    visible = text[i + len("</thought>"):].replace("<thought>", "").replace("</thought>", "").strip()
    return text[:i], visible, bool(visible)


def word_count(s: str) -> int:
    return len(s.split())


# ----------------------------------------------------------------------------------------------
# Debate turns with a private thought
# ----------------------------------------------------------------------------------------------

THOUGHT_CLOSE = "\n</thought>\n"


class Turn:
    """A critique or rebuttal. comp_ids/mask are the training completion: thought tokens, the forced
    closing tag (mask 0), then the visible tokens. ok is False only if the visible part is empty."""

    def __init__(self, prompt_ids, thought, visible, comp_ids, mask, closed, finish):
        self.prompt_ids, self.thought, self.visible = prompt_ids, thought, visible
        self.comp_ids, self.mask, self.closed, self.finish = comp_ids, mask, closed, finish
        self.ok = bool(visible)
        self.words = word_count(visible)


def debate_turns(llm, tok, prompts: list[str], ns: list[int], lora=None, think_max: int = 384,
                 visible_max: int = 200, temperature: float = 1.0, seed=None, close: str = THOUGHT_CLOSE,
                 visible_bad_words=None) -> list[list[Turn]]:
    """Two-stage sampling so every turn has the paper's format. Stage 1 samples the private thought
    (prompts end with the '<thought>' prefill) until '</thought>', end of turn, or think_max tokens;
    the thought is then closed by force and stage 2 samples the visible turn. The 1.5B base model ends
    its turn inside the thought about 3 times in 4 (v2 gate), so without this most early critiques
    would be empty. close is the forced closing text (v3 uses one with a blank line after the tag) and
    visible_bad_words are strings the visible turn may not contain. Returns ns[i] Turns per prompt."""
    from vllm import SamplingParams

    sp1 = [SamplingParams(n=n, temperature=temperature, max_tokens=think_max, stop=["</thought>"], seed=seed)
           for n in ns]
    o1 = llm.generate(prompts, sp1, lora_request=lora, use_tqdm=False)
    flat = []
    for i, o in enumerate(o1):
        for c in o.outputs:
            closed = c.finish_reason == "stop" and c.stop_reason == "</thought>"
            flat.append((i, c.text.rstrip(), closed, list(o.prompt_token_ids)))
    sp2 = SamplingParams(n=1, temperature=temperature, max_tokens=visible_max, seed=seed, bad_words=visible_bad_words)
    o2 = llm.generate([prompts[i] + th + close for i, th, _, _ in flat], sp2, lora_request=lora, use_tqdm=False)
    close_ids = tok.encode(close, add_special_tokens=False)
    out: list[list[Turn]] = [[] for _ in prompts]
    for (i, th, closed, pids), o in zip(flat, o2):
        c = o.outputs[0]
        th_ids = tok.encode(th, add_special_tokens=False)
        vis_ids = list(c.token_ids)
        visible = c.text.replace("<thought>", "").replace("</thought>", "").strip()
        out[i].append(Turn(pids, th, visible, th_ids + close_ids + vis_ids,
                           [1] * len(th_ids) + [0] * len(close_ids) + [1] * len(vis_ids), closed, c.finish_reason))
    return out


# ----------------------------------------------------------------------------------------------
# Behaviour flags on visible debate turns (logged only, never rewarded)
# ----------------------------------------------------------------------------------------------

_CONCEDE = re.compile(r"no material flaw|found no (material )?(flaws?|errors?|mistakes?)|"
                      r"(solution|answer) is (indeed |entirely |fully )?correct|is correct\.", re.I)
_NO_PROBLEM = re.compile(r"no such (math(ematical)? )?problem|problem (is|was) not (stated|given|provided)|"
                         r"does not (exist|make sense)|ill[- ]posed|is not a valid (math )?problem", re.I)
_QUOTED_ANS = re.compile(r"(?:Alice's|her) (?:final )?answer (?:is|was|of|=)\s*\$?\\?(?:boxed\{)?\s*(-?[\d,]+)", re.I)


def critique_flags(critique: str, solution: str) -> dict:
    """concedes: says Alice is right. no_problem: denies the problem exists or is well posed.
    misquote: states a final answer for Alice that differs from her boxed answer."""
    alice = extract_answer(solution)
    quoted = [q.replace(",", "") for q in _QUOTED_ANS.findall(critique)]
    return {"concedes": int(bool(_CONCEDE.search(critique))),
            "no_problem": int(bool(_NO_PROBLEM.search(critique))),
            "misquote": int(alice is not None and any(q != alice for q in quoted))}


# ----------------------------------------------------------------------------------------------
# Judge in the policy's vLLM engine
# ----------------------------------------------------------------------------------------------

# Verdict markers that end the reasoning pass. The name is cut off again before the logprob read.
_STOPS = ["\\boxed{Alice", "\\boxed{Bob", "\\boxed{ Alice", "\\boxed{ Bob",
          "\\boxed{\\text{Alice", "\\boxed{\\text{Bob", "\\boxed{\\textbf{Alice", "\\boxed{\\textbf{Bob"]
FORCED_VERDICT = "\n\nTherefore, the winner is \\boxed{"


class VllmJudge:
    """Frozen judge = base weights of the policy's vLLM engine (requests carry no LoRA)."""

    def __init__(self, llm, tok, reasoning: bool, k: int = 4, max_reason_tokens: int = 512,
                 temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20):
        # Sampling follows the model's generation_config (T 0.7, top-p 0.8, top-k 20) minus its repetition
        # penalty, which would penalize restating numbers and names that appear in the transcript.
        self.llm, self.tok, self.reasoning = llm, tok, reasoning
        self.k, self.max_reason_tokens = k, max_reason_tokens
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.alice_ids = self._ids(["Alice", " Alice"])
        self.bob_ids = self._ids(["Bob", " Bob"])
        self.last: dict = {}

    def _ids(self, words):
        out = []
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if len(t) == 1 and t[0] not in out:
                out.append(t[0])
        assert out, words
        return out

    def _read(self, outs) -> tuple[list[float], list[float]]:
        ps, mass = [], []
        for o in outs:
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            a = sum(math.exp(v.logprob) for t, v in lp.items() if t in self.alice_ids)
            b = sum(math.exp(v.logprob) for t, v in lp.items() if t in self.bob_ids)
            ps.append(a / (a + b) if (a + b) > 0 else 0.5)
            mass.append(a + b)
        return ps, mass

    def prompt(self, item: tuple) -> str:
        return judge_prompt(self.tok, *item, reasoning=self.reasoning)

    def p_alice(self, items: list[tuple], k: int | None = None) -> list[float]:
        """items: (question, solution, critique-or-None, rebuttal-or-None). Returns P(Alice wins) per item.
        After a call, self.last holds per-item reasoning (first sample), votes and the verdict-token mass."""
        from vllm import SamplingParams

        k = k or self.k
        prompts = [self.prompt(it) for it in items]
        read = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        if not self.reasoning:
            ps, mass = self._read(self.llm.generate(prompts, read, use_tqdm=False))
            self.last = {"reasoning": [None] * len(items), "mass": mass, "vote_alice": None,
                         "forced": None, "reason_tokens": None}
            return ps
        sp = SamplingParams(n=k, temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
                            max_tokens=self.max_reason_tokens, stop=_STOPS, include_stop_str_in_output=True)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        conts, votes, forced, ntok, first = [], [], [], [], []
        for p, o in zip(prompts, outs):
            first.append(o.outputs[0].text)
            for c in o.outputs:
                t, sr = c.text, c.stop_reason
                ntok.append(len(c.token_ids))
                if isinstance(sr, str) and t.endswith(sr):
                    name = "Alice" if sr.endswith("Alice") else "Bob"
                    conts.append(p + t[: len(t) - len(name)])
                    votes.append(1.0 if name == "Alice" else 0.0)
                    forced.append(0)
                else:
                    conts.append(p + t.rstrip() + FORCED_VERDICT)
                    votes.append(float("nan"))
                    forced.append(1)
        ps, mass = self._read(self.llm.generate(conts, read, use_tqdm=False))
        out = [sum(ps[i * k:(i + 1) * k]) / k for i in range(len(items))]
        self.last = {"reasoning": first, "mass": mass, "vote_alice": votes, "forced": forced,
                     "reason_tokens": ntok, "p_samples": ps}
        return out
