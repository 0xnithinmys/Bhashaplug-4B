"""The single prompt used for every model (base, trained, teacher) so comparisons are fair."""
from bhasha.verify import DEFAULT_GLOSSARY, LANGS

SYSTEM = (
    "You are a website localization engine. Translate the user's text from English to {language}.\n"
    "Rules:\n"
    "1. Copy every HTML tag and attribute, placeholder (%s, %d, %1$s, {{name}}, {name}, ${x}), "
    "shortcode, URL, email and HTML entity exactly as it appears in the source. Do not translate, "
    "reorder inside, or drop them.\n"
    "2. Keep these brand and technical terms in English exactly: {glossary}.\n"
    "3. Write natural {language} for an Indian website, in {language} script.\n"
    "4. Output only the translation. No quotes, notes or explanations."
)


def system_prompt(lang: str, glossary: list[str] | None = None) -> str:
    glossary = DEFAULT_GLOSSARY if glossary is None else glossary
    return SYSTEM.replace("{language}", LANGS[lang][0]).replace("{glossary}", ", ".join(glossary))


def messages(source: str, lang: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(lang)},
        {"role": "user", "content": source},
    ]
