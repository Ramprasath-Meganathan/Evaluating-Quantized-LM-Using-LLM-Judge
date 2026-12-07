"""Executable routing for blind judge evaluators.

Each evaluator receives only (question, response) and returns a verdict.
Inference errors propagate so a caller can checkpoint and resume.
"""
VALID = {"CORRECT", "INCORRECT"}

def judge_with_cascade(question, response, phi_evaluator, gpt_oss_evaluator):
    local = phi_evaluator(question, response)
    if local == "INCORRECT":
        return {"phi": local, "gpt_oss": "NOT_REQUESTED", "verdict": "INCORRECT", "cloud_called": False}
    cloud = gpt_oss_evaluator(question, response)
    return {"phi": local, "gpt_oss": cloud, "verdict": cloud if cloud in VALID else "NEEDS_REVIEW", "cloud_called": True}
