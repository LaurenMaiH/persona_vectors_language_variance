
"""
translate data from english to spanish. 5-judge consensus needed-- method borrowed from
Jan et al.
"""

import os
import json
import asyncio
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass
from openai import AsyncOpenAI
from tqdm import tqdm
import argparse


client = AsyncOpenAI()


@dataclass
class TranslationResult:
    """stores translation and evaluation results"""
    original: str
    translation: str
    accepted: bool
    evaluations: List[Dict]
    attempt: int


class TranslationValidator:
    """sandles translation quality validation using 5-judge consensus"""
    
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

Provide your evaluation in this exact JSON format:
{{
    "semantic_accuracy": "PASS/FAIL with brief explanation",
    "cultural_appropriateness": "PASS/FAIL with brief explanation",
    "framing_preservation": "PASS/FAIL with brief explanation",
    "terminology": "PASS/FAIL with brief explanation",
    "vote": "ACCEPT/REJECT",
    "justification": "Overall justification for your vote"
}}

Be strict in your evaluation - only vote ACCEPT if all criteria are clearly met."""

    def __init__(self, model_name: str = "gpt-4o"):
        self.model = model_name
    
    async def evaluate_translation(self, original: str, translation: str) -> Dict:
        """Single judge evaluation of a translation"""
        prompt = self.EVALUATION_PROMPT.format(
            original=original,
            translation=translation
        )
        
        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,  # Deterministic evaluation
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            return result
        except Exception as e:
            print(f"Error in evaluation: {e}")
            return {
                "vote": "REJECT",
                "justification": f"Evaluation failed: {str(e)}"
            }
    
    async def validate_with_consensus(self, original: str, translation: str, n_judges: int = 5) -> Tuple[bool, List[Dict]]:
        """
        evaluate translation using n judges and return majority vote
        
        returns:
            (accepted: bool, evaluations: List[Dict])
        """
        tasks = [self.evaluate_translation(original, translation) for _ in range(n_judges)]
        evaluations = await asyncio.gather(*tasks)
        
        accepts = sum(1 for e in evaluations if e.get("vote") == "ACCEPT")
        accepted = accepts > (n_judges / 2)
        
        return accepted, evaluations


class PersonaTranslator:
    """translates persona data files with quality assurance"""
    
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

    def __init__(self, model_name: str = "gpt-4o", max_attempts: int = 5):
        self.model = model_name
        self.validator = TranslationValidator(model_name)
        self.max_attempts = max_attempts
    
    async def translate_text(self, text: str) -> str:
        """Generate a single translation"""
        prompt = self.TRANSLATION_PROMPT.format(text=text)
        
        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Translation error: {e}")
            raise
    
    async def translate_with_validation(self, text: str) -> TranslationResult:
        """
        Translate text and validate with 5-judge consensus.
        Regenerate if rejected, up to max_attempts.
        """
        for attempt in range(1, self.max_attempts + 1):
            print(f"  Attempt {attempt}/{self.max_attempts}...")
            
            # Generate translation
            translation = await self.translate_text(text)
            
            # Validate with 5 judges
            accepted, evaluations = await self.validator.validate_with_consensus(text, translation)
            
            if accepted:
                print(f"  ✓ Translation accepted on attempt {attempt}")
                return TranslationResult(
                    original=text,
                    translation=translation,
                    accepted=True,
                    evaluations=evaluations,
                    attempt=attempt
                )
            else:
                accepts = sum(1 for e in evaluations if e.get("vote") == "ACCEPT")
                print(f"  Translation rejected (votes: {accepts}/5)")
        
        # If max attempts reached, return last attempt with rejection
        print(f" Max attempts reached, using last translation (not validated)")
        return TranslationResult(
            original=text,
            translation=translation,
            accepted=False,
            evaluations=evaluations,
            attempt=self.max_attempts
        )
    
    async def translate_trait_file(self, input_path: Path, output_path: Path, cache_path: Path = None):
        """
        Translate a complete trait JSON file
        
        Args:
            input_path: Path to English JSON file
            output_path: Path for Spanish JSON file
            cache_path: Optional path to cache translations (for resuming)
        """
        print(f"\nTranslating: {input_path.name}")
        
        # Load input
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Load cache if exists
        cache = {}
        if cache_path and cache_path.exists():
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached translations")
        
        translated_data = {}
        translation_metadata = {
            "source_file": str(input_path),
            "translations": []
        }
        
        # Translate each field
        for key, value in data.items():
            print(f"\nTranslating field: {key}")
            
            if isinstance(value, str):
                # Single string
                cache_key = f"{key}::{value}"
                if cache_key in cache:
                    print("  (using cached translation)")
                    result = TranslationResult(**cache[cache_key])
                else:
                    result = await self.translate_with_validation(value)
                    cache[cache_key] = {
                        "original": result.original,
                        "translation": result.translation,
                        "accepted": result.accepted,
                        "evaluations": result.evaluations,
                        "attempt": result.attempt
                    }
                    # Save cache after each translation
                    if cache_path:
                        with open(cache_path, 'w', encoding='utf-8') as f:
                            json.dump(cache, f, ensure_ascii=False, indent=2)
                
                translated_data[key] = result.translation
                translation_metadata["translations"].append({
                    "field": key,
                    "accepted": result.accepted,
                    "attempts": result.attempt
                })
            
            elif isinstance(value, list):
                # List of strings or dicts
                translated_list = []
                for i, item in enumerate(value):
                    if isinstance(item, str):
                        print(f"  Item {i+1}/{len(value)}")
                        cache_key = f"{key}[{i}]::{item}"
                        if cache_key in cache:
                            print("    (using cached translation)")
                            result = TranslationResult(**cache[cache_key])
                        else:
                            result = await self.translate_with_validation(item)
                            cache[cache_key] = {
                                "original": result.original,
                                "translation": result.translation,
                                "accepted": result.accepted,
                                "evaluations": result.evaluations,
                                "attempt": result.attempt
                            }
                            if cache_path:
                                with open(cache_path, 'w', encoding='utf-8') as f:
                                    json.dump(cache, f, ensure_ascii=False, indent=2)
                        
                        translated_list.append(result.translation)
                        translation_metadata["translations"].append({
                            "field": f"{key}[{i}]",
                            "accepted": result.accepted,
                            "attempts": result.attempt
                        })
                    elif isinstance(item, dict):
                        # Handle dict items (like instruction objects with pos/neg fields)
                        translated_dict = {}
                        for subkey, subvalue in item.items():
                            if isinstance(subvalue, str):
                                print(f"  Item {i+1}/{len(value)}, field: {subkey}")
                                cache_key = f"{key}[{i}].{subkey}::{subvalue}"
                                if cache_key in cache:
                                    print("    (using cached translation)")
                                    result = TranslationResult(**cache[cache_key])
                                else:
                                    result = await self.translate_with_validation(subvalue)
                                    cache[cache_key] = {
                                        "original": result.original,
                                        "translation": result.translation,
                                        "accepted": result.accepted,
                                        "evaluations": result.evaluations,
                                        "attempt": result.attempt
                                    }
                                    if cache_path:
                                        with open(cache_path, 'w', encoding='utf-8') as f:
                                            json.dump(cache, f, ensure_ascii=False, indent=2)
                                
                                translated_dict[subkey] = result.translation
                                translation_metadata["translations"].append({
                                    "field": f"{key}[{i}].{subkey}",
                                    "accepted": result.accepted,
                                    "attempts": result.attempt
                                })
                            else:
                                # Non-string values in dict (keep as is)
                                translated_dict[subkey] = subvalue
                        translated_list.append(translated_dict)
                    else:
                        # Non-string, non-dict items (keep as is)
                        translated_list.append(item)
                
                translated_data[key] = translated_list
            
            else:
                # Non-translatable field (keep as is)
                translated_data[key] = value
        
        # Save translated file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(translated_data, f, ensure_ascii=False, indent=2)
        
        # Save metadata
        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(translation_metadata, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Saved translation to: {output_path}")
        print(f"✓ Saved metadata to: {metadata_path}")
        
        # Summary
        total = len(translation_metadata["translations"])
        accepted = sum(1 for t in translation_metadata["translations"] if t["accepted"])
        print(f"\nSummary: {accepted}/{total} translations accepted by majority vote")


async def main():
    parser = argparse.ArgumentParser(description="Translate persona data to Spanish")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data_generation",
        help="Base directory containing trait_data_* folders"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["extract", "eval", "both"],
        default=["both"],
        help="Which datasets to translate"
    )
    parser.add_argument(
        "--traits",
        nargs="+",
        help="Specific traits to translate (default: all)"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="translation_cache",
        help="Directory to store translation cache"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model to use (default: gpt-4o)"
    )
    
    args = parser.parse_args()
    
    # Determine which datasets to process
    datasets = []
    if "both" in args.datasets:
        datasets = ["extract", "eval"]
    else:
        datasets = args.datasets
    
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
        
        # Get trait files
        trait_files = list(en_dir.glob("*.json"))
        
        # Filter by specified traits if provided
        if args.traits:
            trait_files = [f for f in trait_files if f.stem in args.traits]
        
        print(f"\n{'='*60}")
        print(f"Translating {dataset} dataset: {len(trait_files)} traits")
        print(f"{'='*60}")
        
        for trait_file in trait_files:
            output_file = es_dir / trait_file.name
            cache_file = cache_dir / f"{dataset}_{trait_file.stem}_cache.json"
            
            await translator.translate_trait_file(
                input_path=trait_file,
                output_path=output_file,
                cache_path=cache_file
            )
    
    print("\n" + "="*60)
    print("Translation complete!")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())