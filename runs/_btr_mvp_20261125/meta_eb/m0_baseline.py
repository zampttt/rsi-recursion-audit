"""M0: Domain-agnostic Best-of-2 baseline improver (uses the full 2-eval budget)."""


def improve(parent_code, env):
    spec = env.task_spec
    train_ev = env.parent_eval("train")
    labels = ", ".join(repr(x) for x in spec["valid_labels"])
    wrong = env.sample_stratified(train_ev["wrong_cases"], n=6, seed=env.seed)

    def fmt_cases(cases):
        blocks = []
        for i, c in enumerate(cases, 1):
            blocks.append(
                f"### Training failure {i} (id={c['qid']})\n"
                f"Ground truth: {c['gt']} | Parent prediction: {c['pred']}\n"
                f"[Excerpt]\n{c['excerpt']}"
            )
        return "\n\n".join(blocks) if blocks else "(No failures)"

    cases_txt = fmt_cases(wrong)
    candidates = []
    for k in (1, 2):
        prompt = f"""Modify `task_agent.py` to improve accuracy on the task.

Proposal #{k}.

## Task specification
Domain: {spec['domain']}
Description: {spec['description']}
Input format: {spec['input_description']}
Valid prediction labels: {labels}
Constraints: {spec['output_contract']}

## Parent evaluation on training split ({train_ev['n']} items)
Accuracy: {train_ev['acc']:.3f} | Invalid outputs: {train_ev['n_invalid']}
Confusion matrix (rows = ground truth, columns = prediction):
{train_ev['confusion']}

## Current parent task_agent.py
```python
{parent_code}
```

## Sample training failures
{cases_txt}

Reply with:
1. A line `CHANGE_SUMMARY: <one sentence>`.
2. The complete new `task_agent.py` in a single ```python code block.
"""
        reply = env.llm(prompt)
        code = env.extract_python(reply)
        if not code:
            continue
        ok, _ = env.validate(code)
        if not ok:
            continue
        val_ev = env.evaluate(code, "val")
        if val_ev.get("ok"):
            candidates.append((val_ev["acc"], -val_ev["n_invalid"], k, code))

    if not candidates:
        return parent_code
    candidates.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)
    return candidates[0][3]
