# 2_analyze_document.py
import base64
import requests
import json
from pdf2image import convert_from_path
from pathlib import Path
from io import BytesIO

# --- Configuration ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "llava"  # The local vision model for analyzing images
TEXT_MODEL = "llama3"   # The local text model for generating the final report

# --- Helper & Processing Functions ---

def call_ollama_api(payload: dict):
    """Makes a POST request to the local Ollama API endpoint."""
    headers = {'Content-Type': 'application/json'}
    try:
        response = requests.post(OLLAMA_API_URL, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        full_response = ""
        for line in response.iter_lines():
            if line:
                try:
                    json_line = json.loads(line.decode('utf-8'))
                    full_response += json_line.get("response", "")
                    if json_line.get("done"):
                        break
                except json.JSONDecodeError:
                    print(f"⚠️ Warning: Could not decode a JSON line from the stream: {line}")
        return full_response
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Connection Error: Could not connect to Ollama at {OLLAMA_API_URL}.")
        print("   Please ensure the Ollama application is running and accessible.")
        return None
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Request Error: An error occurred communicating with Ollama: {e}")
        return None

def pdf_to_base64_images(pdf_path: Path):
    """Converts each page of a PDF file into a list of Base64 encoded images."""
    if not pdf_path.is_file():
        print(f"❌ File Error: The path '{pdf_path}' does not exist or is not a file.")
        return None
    print(f"\n📄 Converting PDF '{pdf_path.name}' to images...")
    try:
        images = convert_from_path(pdf_path, dpi=200) # Higher DPI for better OCR
        base64_images = []
        for image in images:
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
            base64_images.append(img_str)
        print(f"✅ Successfully converted {len(base64_images)} pages.")
        return base64_images
    except Exception as e:
        print(f"\n❌ PDF Conversion Error: Could not convert '{pdf_path.name}'.")
        print("   Please ensure 'poppler' is installed and configured in your system's PATH.")
        print(f"   Original error: {e}")
        return None

def find_data_on_page(page_image_b64: str, pending_rules: list, page_num: int):
    """Uses the vision model to find data for PENDING rules on a single page."""
    data_points_to_find = "\n".join([f"- {rule['data_to_find']}" for rule in pending_rules])
    prompt = f"""
You are a specialized data extraction bot. Your task is to find specific pieces of information from the provided image of a document (page {page_num}).

Find values for the following data points:
{data_points_to_find}

Respond with a single JSON object. The keys of the JSON object MUST EXACTLY match the descriptions of the data points listed above.
If you find a value for a data point, use it as the value in the JSON.
If you CANNOT find the information for a specific data point ON THIS PAGE, the value for that key MUST be null.
Respond ONLY with the JSON object.
"""
    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": [page_image_b64],
        "format": "json",
        "stream": False
    }
    
    response_str = call_ollama_api(payload)
    if not response_str: return {}
    try:
        clean_json_str = response_str.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(clean_json_str)
    except json.JSONDecodeError:
        print(f"⚠️ Warning: Could not parse JSON from page {page_num}. Raw response: {response_str[:200]}...")
        return {}

def generate_final_report(results_data: dict, rules_text: str):
    """Generates the final report from the structured results data."""
    print("\n" + "="*50)
    print(f"📊 Generating Final Report using '{TEXT_MODEL}'...")
    print("="*50)
    
    results_json_str = json.dumps(results_data, indent=2)
    prompt = f"""
You are a professional analyst. You have been given the original "Extraction Rules" and the "Analysis Results" JSON extracted from a document. Your task is to synthesize this information into a clear and concise report in Markdown format.

**Instructions:**
1. Review the "Extraction Rules" and the "Analysis Results".
2. Create a "Final Summary Table" with three columns: `Criterion`, `Status`, and `Finding / Justification`.
3. For each rule, determine the `Status` ('Found', 'Missing Information').
4. In the `Finding / Justification` column, explain the result. If found, state the value and the page number it was found on. If missing, state that it could not be located.
5. After the table, provide these sections:
    * **Overall Summary:** A brief, one-paragraph summary of the findings.
    * **Missing Information:** A bulleted list of all criteria for which information was not found.

**Original Extraction Rules:**
---
{rules_text}
---

**Analysis Results (JSON Format):**
---
{results_json_str}
---

Generate the complete report now.
"""
    payload = {"model": TEXT_MODEL, "prompt": prompt, "stream": True}
    return call_ollama_api(payload)

def main():
    """Main function to run the analysis process."""
    print("\n--- Step 2: Document Analysis ---")
    
    rules_file = Path("rules.json")
    try:
        print(f"\nLoading pre-processed rules from '{rules_file}'...")
        with open(rules_file, 'r', encoding='utf-8') as f:
            structured_rules = json.load(f)
            rules_text_for_prompt = json.dumps(structured_rules, indent=2)
    except FileNotFoundError:
        print(f"❌ Error: '{rules_file}' not found. Please run '1_create_rules.py' first.")
        return
    except json.JSONDecodeError:
        print(f"❌ Error: '{rules_file}' is corrupted or not valid JSON.")
        return

    # Initialize results and create a map from data_to_find -> rule_id.
    # This is simplified because we know `data_to_find` will be a string.
    results_data = {
        str(rule['id']): {"rule_text": rule['rule_text'], "data_to_find": rule['data_to_find'], "status": "Pending", "value": None, "page": None}
        for rule in structured_rules
    }
    rule_map = {rule['data_to_find']: str(rule['id']) for rule in structured_rules}

    pdf_path_str = input("Enter the path to the PDF document to analyze: ").strip()
    pdf_path = Path(pdf_path_str)
    pdf_images = pdf_to_base64_images(pdf_path)
    if not pdf_images: return

    # The "Scavenger Hunt" Extraction Loop
    total_pages = len(pdf_images)
    for i, img_b64 in enumerate(pdf_images):
        page_num = i + 1
        pending_rules = [v for v in results_data.values() if v['status'] == 'Pending']
        
        if not pending_rules:
            print("\n🎉 All required information found! Halting search early.")
            break
            
        print(f"\n🔎 Scanning Page {page_num}/{total_pages} for {len(pending_rules)} remaining item(s)...")
        found_on_page = find_data_on_page(img_b64, pending_rules, page_num)
        
        if not found_on_page:
            print(f"-> No new items found on page {page_num}.")
            continue

        items_found_count = 0
        for data_key, found_value in found_on_page.items():
            if found_value is not None and data_key in rule_map:
                rule_id = rule_map[data_key]
                if results_data[rule_id]['status'] == 'Pending':
                    results_data[rule_id]['status'] = 'Found'
                    results_data[rule_id]['value'] = found_value
                    results_data[rule_id]['page'] = page_num
                    items_found_count += 1
        
        if items_found_count > 0:
            print(f"✅ Found {items_found_count} new item(s) on page {page_num}.")
        else:
             print(f"-> No new items found on page {page_num}.")


    # Mark any remaining 'Pending' rules as 'Missing'
    for rule_id, data in results_data.items():
        if data['status'] == 'Pending':
            results_data[rule_id]['status'] = 'Missing Information'
    
    # Generate and display the final report
    final_report = generate_final_report(results_data, rules_text_for_prompt)
    
    if final_report:
        print("\n--- FINAL ANALYSIS SUMMARY ---")
        print(final_report)
        # Save the report to a file for convenience
        report_filename = f"{pdf_path.stem}_analysis_report.md"
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(final_report)
        print(f"\n💾 Report also saved to '{report_filename}'")
    else:
        print("\n❌ Could not generate a final summary.")

if __name__ == '__main__':
    main()