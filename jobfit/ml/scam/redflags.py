"""Readable red flags for fake job postings.

Each flag is a regex with a one-line reason. They do two jobs:
  1. features for the models (0/1 columns), and
  2. the explanation shown next to a suspicious job ("asks for a fee").

Most come from public scam advice (Indian police cyber-cell and FTC
warnings): real employers never charge a fee, rarely hire over WhatsApp or a
Gmail address, and do not promise money per day for "simple typing work".
Some flags (Aadhaar, rupees) never occur in the US-only EMSCAD data, so the
models cannot learn them; they still show up as reasons, which is why the
rules are kept apart from what the models learned.
"""
from __future__ import annotations

import re

# Each rule needs the scam's ACTION, not just a topic word. The first version
# matched bare words ("WhatsApp", "bank account", "money transfer", "data
# entry") and flagged every Razorpay, CRED and PayPal job: a payments company
# talks about bank accounts and WhatsApp Pay all day. A scam ASKS YOU to share
# your bank details, CONTACT it on WhatsApp, or do data entry FROM HOME.
_ASK = r"(send|share|provide|submit|give|upload|forward|mail|enter|fill)\w*"
_NEAR = r"(?:\W+\w+){0,6}?\W+"            # up to 6 words in between

FLAGS: dict[str, tuple[str, str]] = {
    # name: (regex, reason shown to the user)
    "asks_fee": (
        r"\b(registration|security|joining|training|processing|refundable|interview|kit)\s+"
        r"(fee|fees|deposit|charges?|amount)\b|\bpay\s+(a|the|an)?\s*(small\s+)?(fee|deposit)\b",
        "asks you to pay a fee or deposit"),
    "personal_contact": (
        # a personal mailbox as the contact address, or "contact/apply/message ... WhatsApp"
        r"[\w.+-]+@(gmail|yahoo|hotmail|rediffmail|outlook)\.(com|co\.in|in)\b|"
        r"\b(contact|message|msg|ping|reach|call|text|apply|send\s+(your\s+)?(cv|resume))\w*"
        + _NEAR + r"(on|via|through|at)\s+(whats\s?app|telegram)\b|"
        r"\b(whats\s?app|telegram)\s+(us|me|hr|now|your\s+(cv|resume)|at|on)\b",
        "asks you to contact them on WhatsApp/Telegram or a personal email"),
    "easy_money": (
        r"\bearn\s+(up\s+to\s+)?(rs\.?|inr|usd|\$|₹)?\s?\d|\b(per|a)\s+day\s+(pay|income|earning)|"
        r"\b(daily|weekly)\s+(pay|payout|payment)\b|\bquick\s+money\b|\bextra\s+income\b|"
        r"\bbe\s+your\s+own\s+boss\b|\bunlimited\s+(earning|income)",
        "promises easy or fast money"),
    "home_typing": (
        # data entry / typing is a real task; the scam pattern is doing it FROM HOME for pay
        r"\b(data\s+entry|typing|form\s+filling|copy[\s-]paste)\b" + _NEAR +
        r"(from|at)\s+(your\s+|ur\s+)?home\b|"
        r"\b(home[- ]based|work\s+from\s+home|online)\s+(data\s+entry|typing|form\s+filling)\b|"
        r"\bfrom\s+the\s+comfort\s+of\s+(your|ur)\s+home\b",
        "home-based data-entry / typing work (a classic scam pattern)"),
    "no_experience": (
        r"\bno\s+(prior\s+)?(experience|skills?|qualifications?)\s+(is\s+)?(needed|required|necessary)\b",
        "says no experience or skills are needed"),
    "no_interview": (
        r"\bno\s+interview\b|\bdirect\s+(joining|selection|hiring)\b|"
        r"\bguaranteed\s+(job|placement|income|salary)\b|\b100%\s+(job|placement)\b",
        "promises a job without an interview / a guaranteed job"),
    "urgency": (
        r"\burgent(ly)?\s+(hiring|requirement|opening|need)|\bimmediate\s+(joining|start|hire)|"
        r"\blimited\s+(seats|slots|vacancies)\b|\bact\s+now\b|\bhurry\b",
        "pressure to act fast"),
    "asks_id_or_bank": (
        # "send/share ... YOUR ... bank account": the ad asks the reader for it
        r"\b" + _ASK + r"(?:\W+\w+){0,3}?\W+your" + _NEAR + r"(bank\s+(account|details)|account\s+number|ssn|social\s+security|"
        r"aadhaa?r|pan\s+card|passport\s+(copy|details|number)|credit\s+card|debit\s+card|otp)\b",
        "asks you to send ID or bank details"),
    "money_transfer": (
        r"\b(western\s+union|moneygram)\b|"
        r"\b(send|buy|purchase|deposit|cash|receive|mail)\w*" + _NEAR +
        r"(gift\s+cards?|cheques?|checks?|money\s+orders?|bitcoin)\b|"
        r"\bwire\s+(the\s+)?(money|funds|rest|balance|remaining|amount)\b",
        "asks you to move money, cash cheques or buy gift cards"),
}
_COMPILED = {name: re.compile(rx, re.I) for name, (rx, _) in FLAGS.items()}
NAMES = list(FLAGS)


def flags(text: str) -> dict[str, bool]:
    return {name: bool(rx.search(text or "")) for name, rx in _COMPILED.items()}


def reasons(text: str) -> list[str]:
    """Readable reasons for the flags that fire, in a fixed order."""
    return [FLAGS[n][1] for n, hit in flags(text).items() if hit]