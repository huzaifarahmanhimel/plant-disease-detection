"""Plant doctor chatbot (the "Ask the plant doctor" tab).

Engines, picked automatically (first one whose key is set):
  * Grok (xAI API) when XAI_API_KEY (or GROK_API_KEY) is set.
  * Claude (Anthropic API) when ANTHROPIC_API_KEY is set.
    Both give free-form answers in Bangla or English, grounded in the disease
    database and the latest diagnosis.
  * Offline knowledge-base bot otherwise (or if the API call fails): finds the
    plant/disease the user means in data/disease_information.json and answers the
    part they asked about (symptoms, causes, treatment, prevention).

Both engines see the most recent prediction from the image classifier, so
"how do I treat it?" works right after a diagnosis.

    python src/chatbot.py "আলুর নাবি ধসা রোগের চিকিৎসা কী?"
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.i18n import t  # noqa: E402
from src.utils import DiseaseDatabase, normalize_key  # noqa: E402

FIELDS = ("symptoms", "causes", "treatment", "prevention")

# words that tell us which part of the disease information the user wants
INTENT_WORDS = {
    "symptoms": ["symptom", "sign", "look like", "identify", "লক্ষণ", "চিহ্ন", "কেমন দেখ", "চেনা", "চিনব"],
    "causes": ["cause", "why", "reason", "spread", "pathogen", "কারণ", "কেন", "ছড়া", "জীবাণু", "হয় কিভাবে", "হয় কীভাবে"],
    "treatment": ["treat", "cure", "control", "spray", "medicine", "fungicide", "pesticide", "manage", "remedy",
                  "চিকিৎসা", "প্রতিকার", "দমন", "ওষুধ", "ঔষধ", "স্প্রে", "বালাইনাশক", "ছত্রাকনাশক", "কী করব", "কি করব"],
    "prevention": ["prevent", "avoid", "stop", "protect", "future", "next season",
                   "প্রতিরোধ", "রোধ", "এড়া", "বাঁচা", "আগামী", "পরের মৌসুম"],
}

SYSTEM_PROMPT = """You are "Plant Doctor", the assistant inside an AI multi-plant leaf disease detection app used mainly by farmers in Bangladesh.

How to answer:
- Reply in {language}, unless the user writes in another language; then reply in theirs. Use simple words a farmer understands.
- Keep answers short and practical: a few sentences or a short list. Give steps the farmer can act on.
- Ground answers in the DISEASE INFORMATION and LATEST DIAGNOSIS below when they are relevant. If they don't cover the question, use general, well-established agricultural knowledge and say so.
- For pesticides or fungicides: name the type or active-ingredient group only, tell the user to follow the product label for dose and safety, and to check with the local Sub-Assistant Agriculture Officer (DAE / Upazila Krishi Office). Never invent exact doses.
- The diagnosis comes from an image model and can be wrong. If its confidence is low or the status is uncertain or unknown, say so and suggest a clearer photo or an expert check.
- Only help with plants, crops, plant diseases, pests, soil and farming. Politely decline other topics.
- Never claim to be a human expert. End treatment advice with a one-line reminder that this is AI guidance.

LATEST DIAGNOSIS:
{diagnosis}

DISEASE INFORMATION:
{knowledge}"""


def _text_of(content) -> str:
    """Plain text of a chat message (Gradio may send a string or a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        return " ".join(_text_of(c) for c in content).strip()
    return ""


class PlantDoctorChat:
    def __init__(self, lang: str | None = None, db: DiseaseDatabase | None = None,
                 api_key: str | None = None, model: str | None = None, provider: str | None = None):
        """provider: "grok", "claude" or "offline". Leave it out to pick from the environment.
        api_key="" forces offline mode (used by the tests)."""
        self.lang = lang or config.LANGUAGE
        self.db = db or DiseaseDatabase()
        self.client = None
        self.provider = "offline"
        if api_key is None:
            provider, api_key = self._from_environment(provider)
        if api_key and provider in ("grok", "claude"):
            self._connect(provider, api_key)
        default_model = config.GROK_MODEL if self.provider == "grok" else config.CHATBOT_MODEL
        self.model = model or os.environ.get("CHATBOT_MODEL") or default_model
        self._entries = self._unique_entries()

    @staticmethod
    def _from_environment(provider: str | None) -> tuple[str, str]:
        grok_key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY", "")
        claude_key = os.environ.get("ANTHROPIC_API_KEY", "")
        wanted = provider or os.environ.get("CHATBOT_PROVIDER", "").lower() or None
        if wanted == "grok" or (wanted is None and grok_key):
            return "grok", grok_key
        if wanted == "claude" or (wanted is None and claude_key):
            return "claude", claude_key
        return "offline", ""

    def _connect(self, provider: str, api_key: str) -> None:
        try:
            if provider == "grok":   # xAI's API is OpenAI-compatible
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key,
                                     base_url=os.environ.get("CHATBOT_BASE_URL", config.GROK_BASE_URL))
            else:
                import anthropic
                self.client = anthropic.Anthropic(api_key=api_key)
            self.provider = provider
        except ImportError as e:
            print(f"WARNING: {e.name} package not installed; chatbot runs in offline mode.")

    # ------------------------------------------------------------ public
    @property
    def engine(self) -> str:
        return self.provider if self.client else "offline"

    def reply(self, message: str, history: list[dict] | None = None, diagnosis: dict | None = None) -> str:
        message = (message or "").strip()
        if not message:
            return t("chat_empty", self.lang)
        if self.client:
            try:
                return self._reply_llm(message, history or [], diagnosis)
            except Exception as e:  # network, quota, bad key: answer offline instead
                print(f"WARNING: chatbot API call failed ({type(e).__name__}: {e}); using offline answer.")
                return self._reply_offline(message, diagnosis) + "\n\n_" + t("chat_api_failed", self.lang) + "_"
        return self._reply_offline(message, diagnosis)

    # ------------------------------------------------------------ knowledge lookup
    def _unique_entries(self) -> list[dict]:
        seen, out = set(), []
        for entry in self.db.index.values():
            if id(entry) not in seen:
                seen.add(id(entry))
                out.append(entry)
        return out

    def _plant_terms(self, entry: dict) -> list[str]:
        plant = entry["plant"]
        terms = [plant.lower(), self.db.plant_name(plant, "bn")]
        key = normalize_key(plant)
        terms += [a for a, canon in self.db.plant_aliases.items() if normalize_key(canon) == key]
        return [x for x in terms if x]

    def _disease_terms(self, entry: dict) -> list[str]:
        terms = [entry["disease"].lower(), *[a.lower().replace("_", " ") for a in entry.get("aliases", [])]]
        bn = entry.get("bn", {}).get("disease", "")
        for part in [bn, *re.split(r"[()/,]", bn)]:
            part = part.strip()
            terms += [part, re.sub(r"\s*রোগ$", "", part).strip()]   # "নাবি ধসা রোগ" -> also "নাবি ধসা"
        return [x for x in terms if len(x) > 2]

    def find_entries(self, text: str) -> list[dict]:
        """Database entries the text refers to, best matches first."""
        low = text.lower()
        flat = normalize_key(text)
        scored = []
        for entry in self._entries:
            plant_hit = any((p in low) or (p.isascii() and p and p in flat) for p in self._plant_terms(entry))
            disease_hit = any((d in low) or (d.isascii() and normalize_key(d) and normalize_key(d) in flat)
                              for d in self._disease_terms(entry))
            score = 2 * disease_hit + plant_hit
            if disease_hit:
                scored.append((score, entry))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored]

    def _diagnosis_entry(self, diagnosis: dict | None) -> dict | None:
        if not diagnosis or diagnosis.get("status") not in ("ok", "uncertain") or diagnosis.get("is_healthy"):
            return None
        plant = normalize_key(diagnosis.get("plant_en", ""))
        cond = normalize_key(diagnosis.get("condition_en", ""))
        for entry in self._entries:
            if normalize_key(self.db.plant_aliases.get(normalize_key(entry["plant"]), entry["plant"])) == \
               normalize_key(self.db.plant_aliases.get(plant, diagnosis.get("plant_en", ""))) and \
               cond in {normalize_key(n) for n in [entry["disease"], *entry.get("aliases", [])]}:
                return entry
        return None

    def find_plants(self, text: str) -> list[str]:
        """English plant names mentioned in the text (in Bangla or English)."""
        low, flat = text.lower(), normalize_key(text)
        found = []
        for entry in self._entries:
            if entry["plant"] not in found and any(
                    (p in low) or (p.isascii() and p and normalize_key(p) in flat) for p in self._plant_terms(entry)):
                found.append(entry["plant"])
        return found

    @staticmethod
    def detect_intents(text: str) -> list[str]:
        low = text.lower()
        return [field for field, words in INTENT_WORDS.items() if any(w in low for w in words)]

    def _entry_text(self, entry: dict, fields=FIELDS, lang: str | None = None) -> str:
        lang = lang or self.lang
        bn = entry.get("bn", {}) if lang == "bn" else {}
        name = bn.get("disease") or entry["disease"]
        plant = self.db.plant_name(entry["plant"], lang)
        lines = [f"**{plant}: {name}**"]
        for f in fields:
            lines.append(f"- **{t('cli_' + f, lang)}:** {bn.get(f) or entry[f]}")
        return "\n".join(lines)

    def _diagnosis_text(self, d: dict | None) -> str:
        if not d:
            return "No photo has been checked yet."
        if d.get("status") in ("unknown", "bad_quality"):
            return f"Status: {d['status']}. The image was not identified ({d.get('message', '')})."
        return (f"Plant: {d.get('plant_en')} | Condition: {d.get('condition_en')} | "
                f"Healthy: {d.get('is_healthy')} | Confidence: {d.get('confidence', 0):.1%} | Status: {d.get('status')}")

    # ------------------------------------------------------------ engines
    def _reply_llm(self, message: str, history: list[dict], diagnosis: dict | None) -> str:
        entries = []
        diag_entry = self._diagnosis_entry(diagnosis)
        if diag_entry:
            entries.append(diag_entry)
        for e in self.find_entries(message)[:3]:
            if e not in entries:
                entries.append(e)
        knowledge = "\n\n".join(self._entry_text(e, lang="en") + (
            "\n" + self._entry_text(e, lang="bn") if "bn" in e else "") for e in entries) or "(no matching entry)"
        system = SYSTEM_PROMPT.format(language="Bangla (বাংলা)" if self.lang == "bn" else "English",
                                      diagnosis=self._diagnosis_text(diagnosis), knowledge=knowledge)
        msgs = [{"role": m["role"], "content": _text_of(m.get("content"))} for m in history[-config.CHATBOT_HISTORY_TURNS:]
                if isinstance(m, dict) and m.get("role") in ("user", "assistant") and _text_of(m.get("content"))]
        while msgs and msgs[0]["role"] != "user":   # API needs the first message to be the user's
            msgs.pop(0)
        msgs.append({"role": "user", "content": message})
        if self.provider == "grok":
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=config.CHATBOT_MAX_TOKENS,
                messages=[{"role": "system", "content": system}, *msgs])
            return (resp.choices[0].message.content or "").strip()
        resp = self.client.messages.create(model=self.model, max_tokens=config.CHATBOT_MAX_TOKENS,
                                           system=system, messages=msgs)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def _reply_offline(self, message: str, diagnosis: dict | None) -> str:
        lang = self.lang
        matches = self.find_entries(message)
        plants = self.find_plants(message)
        asked = self.detect_intents(message)
        diag_entry = self._diagnosis_entry(diagnosis)
        from_diagnosis = False

        if matches:
            entry = matches[0]
        elif plants and (diag_entry is None or diag_entry["plant"] not in plants):
            names = [(e.get("bn", {}).get("disease") if lang == "bn" else None) or e["disease"]
                     for e in self._entries if e["plant"] == plants[0]]
            return t("chat_plant_list", lang, plant=self.db.plant_name(plants[0], lang),
                     diseases="\n".join(f"- {n}" for n in names))
        elif diag_entry is not None and (asked or plants):
            entry, from_diagnosis = diag_entry, True
        elif diagnosis and diagnosis.get("is_healthy"):
            return t("chat_healthy", lang, plant=diagnosis.get("plant", ""))
        else:
            return t("chat_no_match", lang)

        intents = asked or list(FIELDS)
        answer = self._entry_text(entry, intents, lang)
        if from_diagnosis:
            note = t("chat_using_diagnosis", lang)
            if diagnosis.get("status") == "uncertain":
                note += " " + t("chat_uncertain_note", lang)
            answer = note + "\n\n" + answer
        if "treatment" in intents:
            answer += "\n\n_" + t("disclaimer", lang) + "_"
        return answer


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--lang", choices=["bn", "en"], default=config.LANGUAGE)
    args = ap.parse_args()
    bot = PlantDoctorChat(lang=args.lang)
    print(f"[engine: {bot.engine}]\n")
    print(bot.reply(args.question))


if __name__ == "__main__":
    main()
