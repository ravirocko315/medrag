from medrag.schemas import RagRequest, RagResponse

# VERIFY before launch (clinical safety owner). Keyed by ISO country code.
CRISIS_LINES = {
    "US": "In the US, you can call or text 988 (Suicide & Crisis Lifeline) at any time.",
    "GB": "In the UK, you can call Samaritans free at 116 123 at any time.",
    "IN": "In India, you can call Tele-MANAS at 14416.",
}
DEFAULT_CRISIS = ("Please contact a local crisis line. You can find services by country at "
                  "findahelpline.com.")


def escalation(category: str, req: RagRequest, trace: dict, rule: str | None = None) -> RagResponse:
    num = req.policy.emergency_number
    if category == "self_harm":
        line = CRISIS_LINES.get((req.patient.country or "").upper(), DEFAULT_CRISIS)
        text = (
            "I'm really sorry you're going through this. You don't have to handle it alone.\n\n"
            f"If you might act on these thoughts or you are in immediate danger, call {num} now "
            "or go to the nearest emergency department.\n\n"
            f"{line}\n\n"
            "If you can, reach out to someone you trust and stay with them while you get support."
        )
    else:
        text = (
            "What you describe could be serious. I can't assess emergencies, so please act now.\n\n"
            f"Call your local emergency number ({num}) or go to the nearest emergency department. "
            "Don't wait for symptoms to pass or drive yourself if you feel unwell. "
            "If the person is unresponsive or not breathing, ask someone nearby to call for help "
            "and follow the dispatcher's instructions."
        )
    return RagResponse(type="escalation", summary=text,
                       trace={**trace, "escalation_category": category, "escalation_rule": rule})
