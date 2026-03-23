import base64
import io
import fitz
import subprocess
import re
import json
import time
from pathlib import Path
from typing import List, Dict
from PIL import Image
from groq import Groq
from prompts.prompts import KV_EXTRACTION_FROM_IMAGE_PROMPT
from utils.form_deconstructor import convert_to_png


def encode_image_as_data_url(image_bytes: bytes) -> str:
    """Encode image bytes as base64 data URL."""
    return f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}"


def strip_json_fence(text: str) -> str:
    """Remove markdown code block wrappers."""
    fenced_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    return text.strip()


def get_expected_structure_for_prompt(schema):
    """Convert schema to JSON string for prompt."""
    return json.dumps(schema, indent=2)


def extract_kv_from_image_url(groq_client: Groq, image_url: str, expected_fields: dict, model_name: str, retries: int = 3, delay: float = 2.0) -> Dict:
    """Extract key-value pairs from image using LLM."""
    schema_json = get_expected_structure_for_prompt(expected_fields)

    prompt = KV_EXTRACTION_FROM_IMAGE_PROMPT.format(schema_json=schema_json)

    for attempt in range(retries):
        try:
            response = groq_client.chat.completions.create(
                model=model_name,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }],
                temperature=0
            )
            raw_content = response.choices[0].message.content.strip()
            cleaned_content = strip_json_fence(raw_content)

            try:
                parsed_json = json.loads(cleaned_content)
                print(f"✓ Page extracted successfully")
                return parsed_json
            except json.JSONDecodeError as json_e:
                print(f"Attempt {attempt + 1} failed JSON decoding: {json_e}")
                time.sleep(delay)
        except Exception as e:
            print(f"Attempt {attempt + 1} failed during LLM call: {e}")
            time.sleep(delay)

    print("All retry attempts failed. Returning empty dictionary.")
    return {}


def process_any_file(groq_client: Groq, file_path: str, schema: List[Dict], model_name: str) -> List[Dict]:
    """
    Main processing pipeline for a document using a multi-page schema.
    
    Args:
        groq_client: Groq client instance
        file_path: Path to the file to process
        schema: List of dicts with page number and fields
        model_name: LLM model name
        
    Returns:
        List of processed results per page
    """
    png_images: List[bytes] = convert_to_png(file_path, dpi=100)
    results = []
    print(f"Processing document with {len(schema)} page schemas")

    for idx, img_bytes in enumerate(png_images):
        page_num = idx + 1
        print(f"Processing page {page_num}...")

        page_schema = next((item for item in schema if item["page"] == page_num), None)

        if not page_schema:
            print(f"No schema defined for Page {page_num}, skipping.")
            continue

        image_url = encode_image_as_data_url(img_bytes)

        processed_fields = extract_kv_from_image_url(
            groq_client,
            image_url,
            page_schema["fields"],
            model_name
        )

        results.append({
            "page": page_num,
            "fields": processed_fields
        })

    return results