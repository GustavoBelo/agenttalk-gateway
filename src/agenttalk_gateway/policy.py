"""Intent classification, read-only personal guardrails, and authorized context injection."""

from __future__ import annotations

import re
from typing import Sequence
import unicodedata

from agenttalk_gateway.auth import AuthError, require_scope
from agenttalk_gateway.config import TokenPrincipal

VALID_INTENTS = frozenset({"auto", "general", "personal_read"})

# Normalized (lowercase, accent-stripped) patterns that indicate a personal-data query.
_PERSONAL_PATTERNS = (
    re.compile(r"\b(minha agenda|meus compromissos|na agenda|tenho (reuniao|compromisso)|calendario|meu calendario)\b"),
    re.compile(r"\b(minhas tarefas|meus lembretes|tarefas pendentes|meus afazeres|minha lista)\b"),
    re.compile(r"\b(meus emails|meu email|minhas mensagens|meu whatsapp|meu telegram|minhas notas|minhas anotacoes)\b"),
    re.compile(r"\b(minha memoria|o que voce lembra|o que voce sabe sobre mim|meu perfil|minhas preferencias)\b"),
    re.compile(r"\b(o que|algo|alguma coisa)\s+(eu )?(tenho|preciso)\s+(hoje|amanha|essa semana|esta semana|fazer)\b"),
    re.compile(r"\b(my calendar|my schedule|my agenda|my tasks|my reminders|my emails|my messages|my notes)\b"),
    re.compile(r"\b(what do i have|do i have any meetings|what do you remember about me|my preferences)\b"),
)

READ_ONLY_PERSONAL_GUARDRAIL = (
    "[AgentTalk Gateway Policy: Authenticated read-only personal query from an isolated prototype channel. "
    "Answer concisely for voice playback. You may read authorized personal context/memory/tools, "
    "but MUST NOT modify files, create/edit/delete calendar events, tasks, reminders, messages, "
    "memory entries, or trigger external side effects.]"
)

GENERAL_ISOLATION_GUARDRAIL = (
    "[AgentTalk Gateway Policy: General non-personal turn from an isolated prototype channel. "
    "Answer concisely for voice playback. Do NOT access personal data, private memory, or perform side effects.]"
)


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def is_personal_query(text: str) -> bool:
    """Return True when the utterance asks for personal/private user data."""
    normalized = _normalize(text)
    return any(pattern.search(normalized) for pattern in _PERSONAL_PATTERNS)


def authorize_turn_intent(
    principal: TokenPrincipal,
    text: str,
    requested_intent: str = "auto",
) -> str:
    """Resolve effective sensitivity ('general' | 'personal') and enforce scopes.

    Raises AuthError(403) when personal data is requested without `personal:read`.
    """
    intent = (requested_intent or "auto").strip().lower()
    if intent not in VALID_INTENTS:
        raise AuthError(400, "bad_request", f"Unsupported intent: {requested_intent!r}")

    needs_personal = intent == "personal_read" or (intent == "auto" and is_personal_query(text))
    if needs_personal:
        require_scope(
            principal,
            "personal:read",
            "Personal read access is not authorized for this token.",
        )
        return "personal"
    return "general"


def build_adapter_prompt(
    user_text: str,
    *,
    sensitivity: str,
    read_only_guardrail: bool,
    shared_context_entries: Sequence[tuple[str, str]] = (),
) -> str:
    """Wrap the user utterance with gateway policy and authorized shared context."""
    sections: list[str] = []
    if read_only_guardrail:
        sections.append(
            READ_ONLY_PERSONAL_GUARDRAIL if sensitivity == "personal" else GENERAL_ISOLATION_GUARDRAIL
        )
    if shared_context_entries:
        lines = ["[Authorized Shared Context — read-only excerpts from approved channels]"]
        for source_channel, summary in shared_context_entries:
            lines.append(f"- ({source_channel}): {summary}")
        sections.append("\n".join(lines))
    sections.append(user_text.strip())
    return "\n\n".join(sections)
