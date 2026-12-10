"""Cascade judge: run Phi first and only call GPT-OSS when Phi says CORRECT.

phi_evaluator and gpt_oss_evaluator both take (question, response) and return a verdict.
Errors from either judge are not caught here, so the caller can save progress and resume.
"""

VALID = {"CORRECT", "INCORRECT"}


def judge_with_cascade(question, response, phi_evaluator, gpt_oss_evaluator):
    local = phi_evaluator(question, response)
    if local == "INCORRECT":
        return {"phi": local, "gpt_oss": "NOT_REQUESTED", "verdict": "INCORRECT", "cloud_called": False}

    cloud = gpt_oss_evaluator(question, response)
    verdict = cloud if cloud in VALID else "NEEDS_REVIEW"
    return {"phi": local, "gpt_oss": cloud, "verdict": verdict, "cloud_called": True}
