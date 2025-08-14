# 1_create_rules.py
import requests
import json
import re
from pathlib import Path

# --- Configuration ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
TEXT_MODEL = "llama3" # Model to interpret the criteria text

def process_criteria(criteria_text: str):
    """
    Generates structured rules from plain text using an LLM.
    The prompt instructs the model to create a JSON array with specific keys.
    """
    prompt = f"""
You are a precise data extraction engine. Your task is to analyze the following criteria and convert it into a JSON array of objects.

**CRITICAL INSTRUCTIONS:**
1. You **MUST** identify and extract ALL distinct rules from the text.
2. Your response **MUST** be a valid JSON array, starting with `[` and ending with `]`.
3. **DO NOT** include any preamble, explanations, or markdown. Your response should contain ONLY the JSON.
4. For each rule, provide these exact keys: "id", "rule_text", "data_to_find".
5. The "data_to_find" value should be a concise and clear label for the piece of information to be extracted from the document.

**Criteria Text:**
---
{criteria_text}
---
"""

    print(f"✍️  Processing criteria with '{TEXT_MODEL}' to generate rules...")

    try:
        response = requests.post(OLLAMA_API_URL, json={
            "model": TEXT_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0} # Zero temperature for deterministic output
        })
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"❌ Error communicating with Ollama: {e}")
        return None

    raw_output = response.json().get("response", "")
    if not raw_output:
        print("❌ LLM returned an empty response.")
        return None

    # Robustly find the JSON array within the model's response.
    json_payload = None
    match = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", raw_output, re.DOTALL)
    if match:
        json_payload = match.group(1).strip()
    else:
        try:
            start = raw_output.index("[")
            end = raw_output.rindex("]") + 1
            json_payload = raw_output[start:end]
        except ValueError:
            print("❌ Could not find a JSON array in the LLM output.")
            print(f"   Raw response was:\n{raw_output}")
            return None
    
    # Parse the extracted JSON string and validate it.
    try:
        rules = json.loads(json_payload)
        if not isinstance(rules, list):
            print("❌ Parsed JSON is not a list as expected.")
            return None
        
        # Ensure IDs are sequential for consistency, starting from 1.
        for i, rule in enumerate(rules):
            rule['id'] = i + 1

        print(f"✅ Successfully extracted and parsed {len(rules)} rules.")
        return rules
    except json.JSONDecodeError:
        print("❌ Failed to parse the extracted JSON payload.")
        print(f"   Extracted payload was:\n{json_payload}")
        return None

def main():
    """Main function to run the process."""
    print("--- Step 1: Rule Generation ---")
    
    criteria_file = Path("criteria.txt")
    output_file = Path("rules.json")

    try:
        print(f"\n📄 Reading raw criteria from '{criteria_file}'...")
        criteria_text = criteria_file.read_text(encoding='utf-8').strip()
        if not criteria_text:
            print(f"❌ Error: Criteria file '{criteria_file}' is empty.")
            return
    except FileNotFoundError:
        print(f"❌ Error: Criteria file not found. Please create '{criteria_file}' and define your extraction criteria in it.")
        return

    extracted_rules = process_criteria(criteria_text)

    if extracted_rules:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(extracted_rules, f, indent=2)
            print(f"\n💾 Successfully saved structured rules to '{output_file}'.")
            print("You can now proceed to Step 2.")
        except Exception as e:
            print(f"\n❌ Error saving rules to file: {e}")

if __name__ == '__main__':
    main()