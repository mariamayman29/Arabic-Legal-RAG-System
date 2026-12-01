import re
from collections.abc import AsyncIterator

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"(?:\+20|0)?1[0125]\d{8}")
_LAST_WHITESPACE_RE = re.compile(r"\s(?=\S*\Z)")


def redact_pii(text:str) -> str:
    text = _EMAIL_RE.sub("[REDACTED EMAIL]", text)
    text = _PHONE_RE.sub("[REDACTED PHONE]", text)
    return text


async def redact_stream(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    buffer = ""
    async for chunk in chunks:
        buffer+=chunk
        matches = list(_LAST_WHITESPACE_RE.finditer(buffer))
        if not matches:
            continue
        cut = matches[-1].end()
        to_yield = buffer[:cut]
        buffer = buffer[cut:]
        yield redact_pii(to_yield)

    if buffer:
        yield redact_pii(buffer)


