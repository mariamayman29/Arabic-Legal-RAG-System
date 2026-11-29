import re

AR_ARTICLE_HEADER_1 = re.compile(r"^\s*مادة\s*[\(\d٠-٩\)]*\s*$", flags=re.MULTILINE)
AR_ARTICLE_HEADER_2 = re.compile(r"^\s*مادة\s+[\(\d٠-٩\)]+\s*", flags=re.MULTILINE)
AR_DIACRITICS = re.compile(r"[\u0640\u064B-\u065F\u0670'`´‘’]")
AR_ALIF = re.compile(r"[إأآٱ]")
AR_ALIF_MAKSURA = re.compile(r"ى")
AR_TA_MARBUTA = re.compile(r"ة")
AR_SPACES = re.compile(r"\s+")
AR_BULLETS = re.compile(r"^[\(\[]?[\d٠-٩]+[\)\]\.\-]?\s+")
AR_PUNCTUATION_SPACE = re.compile(r"\s+([.،؛:؟!])")
AR_ENUMERATION = re.compile(r"(الاحوال الاتية|الشروط الاتية|الحالات الاتية|ما ياتي|ما يلي|كالاتي)\s*[\.]")

EN_ARTICLE_HEADER = re.compile(r"^\s*Article\s*\d+\b\s*[\.\-:–—]?\s*", flags=re.IGNORECASE | re.MULTILINE)


def normalize_arabic(text: str) -> str:
    if not text:
        return ""

    text = AR_ARTICLE_HEADER_1.sub("", text)
    text = AR_ARTICLE_HEADER_2.sub("", text)

    text = AR_DIACRITICS.sub("", text)
    text = AR_ALIF.sub("ا", text)
    text = AR_ALIF_MAKSURA.sub("ي", text) 
    text = AR_TA_MARBUTA.sub("ه", text)  

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = AR_SPACES.sub(" ", raw_line).strip()
        line = AR_BULLETS.sub("", line)
        if line:
            cleaned_lines.append(line)

    joined = " ".join(cleaned_lines)
    joined = AR_PUNCTUATION_SPACE.sub(r"\1", joined)
    joined = AR_ENUMERATION.sub(r"\1:", joined)

    if joined and not joined.endswith((".", "!", "؟")):
        joined += "."

    return joined


def normalize_english(text: str) -> str:
    if not text:
        return ""
    
    text = EN_ARTICLE_HEADER.sub("", text)

    cleaned_lines = [
        AR_SPACES.sub(" ", line).strip() for line in text.splitlines() if line.strip()
    ]
    joined = " ".join(cleaned_lines)
    
    if joined and not joined.endswith((".", "!", "?")):
        joined += "."
        
    return joined