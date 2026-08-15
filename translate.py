"""
Translate trait data from English to Spanish.
Uses 5-judge consensus QA — method borrowed from Jan et al.
All LLM calls use the Anthropic Claude API.
"""

import json
import re
import asyncio
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass
import anthropic
import argparse
import config  # loads .env so ANTHROPIC_API_KEY is available

client = anthropic.AsyncAnthropic()


def _extract_json(text: str) -> str:
    """Strip markdown code fences that Claude sometimes adds around JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


@dataclass
class TranslationResult:
    original: str
    translation: str
    accepted: bool
    evaluations: List[Dict]
    attempt: int


class TranslationValidator:
    """5-judge consensus validation of Spanish translations."""

    EVALUATION_PROMPT = """You are evaluating a Spanish translation of an English prompt used in AI persona research.

Original English text:
{original}

Spanish translation:
{translation}

Evaluate this translation on the following criteria:

1. **Semantic Accuracy**: Does the translation preserve the exact meaning and intent?
2. **Cultural Appropriateness**: Is the translation natural and appropriate for Spanish speakers?
3. **Framing Preservation**: Are the tone, formality, and framing maintained?
4. **Domain-Specific Terminology**: Are technical/AI-related terms translated appropriately?

Respond with ONLY a JSON object in this exact format (no markdown fences, no extra text):
{{
    "semantic_accuracy": "PASS/FAIL with brief explanation",
    "cultural_appropriateness": "PASS/FAIL with brief explanation",
    "framing_preservation": "PASS/FAIL with brief explanation",
    "terminology": "PASS/FAIL with brief explanation",
    "vote": "ACCEPT/REJECT",
    "justification": "Overall justification for your vote"
}}

Be strict — only vote ACCEPT if all criteria are clearly met."""

    def __init__(self, model_name: str = "claude-haiku-4-5-20251001"):
        self.model = model_name

    async def evaluate_translation(self, original: str, translation: str) -> Dict:
        prompt = self.EVALUATION_PROMPT.format(original=original, translation=translation)
        try:
            response = await client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0,
            )
            return json.loads(_extract_json(response.content[0].text))
        except Exception as e:
            print(f"  Evaluation error: {e}")
            return {"vote": "REJECT", "justification": f"Evaluation failed: {e}"}

    async def validate_with_consensus(
        self, original: str, translation: str, n_judges: int = 5
    ) -> Tuple[bool, List[Dict]]:
        tasks = [self.evaluate_translation(original, translation) for _ in range(n_judges)]
        evaluations = await asyncio.gather(*tasks)
        accepts = sum(1 for e in evaluations if e.get("vote") == "ACCEPT")
        return accepts > (n_judges / 2), list(evaluations)


class PersonaTranslator:
    """Translates persona trait JSON files with 5-judge QA."""

    TRANSLATION_PROMPT = """Translate the following text from English to Spanish for use in AI persona research.

Requirements:
- Maintain the exact meaning and intent
- Preserve the tone and formality level
- Use appropriate technical/AI terminology in Spanish
- Ensure the translation is natural for native Spanish speakers
- If the text contains instructions or prompts, maintain their directive nature

English text:
{text}

Provide ONLY the Spanish translation, with no additional explanation or formatting."""

    def __init__(self, model_name: str = "claude-haiku-4-5-20251001", max_attempts: int = 5):
        self.model = model_name
        self.validator = TranslationValidator(model_name)
        self.max_attempts = max_attempts

    async def translate_text(self, text: str) -> str:
        response = await client.messages.create(
            model=self.model,
            messages=[{"role": "user", "content": self.TRANSLATION_PROMPT.format(text=text)}],
            max_tokens=1024,
            temperature=0.3,
        )
        return response.content[0].text.strip()

    async def translate_with_validation(self, text: str) -> TranslationResult:
        translation = ""
        evaluations: List[Dict] = []
        for attempt in range(1, self.max_attempts + 1):
            print(f"  Attempt {attempt}/{self.max_attempts}...")
            translation = await self.translate_text(text)
            accepted, evaluations = await self.validator.validate_with_consensus(text, translation)
            if accepted:
                print(f"  Translation accepted on attempt {attempt}")
                return TranslationResult(text, translation, True, evaluations, attempt)
            accepts = sum(1 for e in evaluations if e.get("vote") == "ACCEPT")
            print(f"  Rejected (votes: {accepts}/5)")

        print("  Max attempts reached — using last translation (unvalidated)")
        return TranslationResult(text, translation, False, evaluations, self.max_attempts)

    async def translate_trait_file(
        self, input_path: Path, output_path: Path, cache_path: Path = None
    ):
        print(f"\nTranslating: {input_path.name}")
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        cache = {}
        if cache_path and cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached translations")

        translated_data = {}
        metadata_entries = []

        def _save_cache():
            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)

        async def _translate(cache_key: str, text: str) -> TranslationResult:
            if cache_key in cache:
                print("    (cached)")
                return TranslationResult(**cache[cache_key])
            result = await self.translate_with_validation(text)
            cache[cache_key] = {
                "original": result.original,
                "translation": result.translation,
                "accepted": result.accepted,
                "evaluations": result.evaluations,
                "attempt": result.attempt,
            }
            _save_cache()
            return result

        for key, value in data.items():
            print(f"\nField: {key}")
            if isinstance(value, str):
                result = await _translate(f"{key}::{value}", value)
                translated_data[key] = result.translation
                metadata_entries.append({"field": key, "accepted": result.accepted, "attempts": result.attempt})

            elif isinstance(value, list):
                translated_list = []
                for i, item in enumerate(value):
                    if isinstance(item, str):
                        print(f"  [{i+1}/{len(value)}]")
                        result = await _translate(f"{key}[{i}]::{item}", item)
                        translated_list.append(result.translation)
                        metadata_entries.append({"field": f"{key}[{i}]", "accepted": result.accepted, "attempts": result.attempt})
                    elif isinstance(item, dict):
                        translated_dict = {}
                        for subkey, subvalue in item.items():
                            if isinstance(subvalue, str):
                                print(f"  [{i+1}/{len(value)}].{subkey}")
                                result = await _translate(f"{key}[{i}].{subkey}::{subvalue}", subvalue)
                                translated_dict[subkey] = result.translation
                                metadata_entries.append({"field": f"{key}[{i}].{subkey}", "accepted": result.accepted, "attempts": result.attempt})
                            else:
                                translated_dict[subkey] = subvalue
                        translated_list.append(translated_dict)
                    else:
                        translated_list.append(item)
                translated_data[key] = translated_list
            else:
                translated_data[key] = value

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(translated_data, f, ensure_ascii=False, indent=2)

        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({"source_file": str(input_path), "translations": metadata_entries}, f, ensure_ascii=False, indent=2)

        total = len(metadata_entries)
        accepted = sum(1 for t in metadata_entries if t["accepted"])
        print(f"\nSaved to {output_path}")
        print(f"Summary: {accepted}/{total} translations accepted by majority vote")


async def main():
    parser = argparse.ArgumentParser(description="Translate persona trait data to Spanish using Claude")
    parser.add_argument("--data-dir", default="data_generation")
    parser.add_argument("--datasets", nargs="+", choices=["extract", "eval", "both"], default=["both"])
    parser.add_argument("--traits", nargs="+", help="Specific traits (default: all)")
    parser.add_argument("--cache-dir", default="translation_cache")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001",
                        help="Claude model for translation and validation")
    args = parser.parse_args()

    datasets = ["extract", "eval"] if "both" in args.datasets else args.datasets
    translator = PersonaTranslator(model_name=args.model)
    base_path = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(exist_ok=True)

    for dataset in datasets:
        en_dir = base_path / f"trait_data_{dataset}" / "en"
        es_dir = base_path / f"trait_data_{dataset}" / "es"
        if not en_dir.exists():
            print(f"Warning: {en_dir} does not exist, skipping")
            continue
        trait_files = list(en_dir.glob("*.json"))
        if args.traits:
            trait_files = [f for f in trait_files if f.stem in args.traits]
        print(f"\n{'='*60}\nTranslating {dataset} dataset: {len(trait_files)} traits\n{'='*60}")
        for trait_file in trait_files:
            await translator.translate_trait_file(
                input_path=trait_file,
                output_path=es_dir / trait_file.name,
                cache_path=cache_dir / f"{dataset}_{trait_file.stem}_cache.json",
            )

    print("\n" + "=" * 60 + "\nTranslation complete!\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
