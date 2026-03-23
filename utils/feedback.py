import tempfile
import base64
import fitz
from PIL import Image
import io
import subprocess
from pathlib import Path
from typing import Dict, Any, List
from groq import Groq
from langchain_core.output_parsers import JsonOutputParser
from prompts.prompts import EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT
from utils.form_deconstructor import convert_to_png, _pdf_to_png, _png_to_png, _doc_to_png, encode_image

async def summarize_feedback(
    prompt: str,
    client: Groq,
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
) -> str:
    """Summarize multiple feedbacks into single instruction using LLM."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are an expert summariser."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()


def _save_png_to_temp(png_bytes: bytes, temp_dir: str, filename: str) -> str:
    """Save PNG bytes to temp file."""
    file_path = Path(temp_dir) / filename
    with open(file_path, 'wb') as f:
        f.write(png_bytes)
    return str(file_path)


async def process_image_with_llm(
    image_path: str,
    system_prompt: str,
    user_prompt: str,
    client: Groq,
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
) -> Dict[str, Any]:
    """Process image with LLM to extract/update fields."""
    base64_image = await encode_image(image_path)
    json_output_parser = JsonOutputParser()

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system", 
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            model=model,
            temperature=0,
            max_completion_tokens=1024,
            top_p=0,
            stream=False,
            stop=None,
            seed=5
        )
        
        return await json_output_parser.ainvoke(chat_completion.choices[0].message.content)
    except Exception as e:
        print(f"Error processing image - {e}")


async def process_page_feedback(
    doc_path: str,
    page_number: int,
    current_fields: Dict[str, Any],
    feedback_text: str,
    client: Groq,
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
) -> Dict[str, Any]:
    """
    Process feedback for a single page.
    
    Args:
        doc_path: Path to PDF/image file
        page_number: Page number to process (1-indexed)
        current_fields: Current field structure for the page
        feedback_text: Feedback instructions
        client: Groq client instance
        model: LLM model to use
        
    Returns:
        Updated fields for the page
    """
    # Convert document to PNG
    png_images = convert_to_png(doc_path)
    
    if page_number < 1 or page_number > len(png_images):
        raise ValueError(f"Page number {page_number} out of range (1-{len(png_images)})")
    
    # Save specific page to temp directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = _save_png_to_temp(
            png_images[page_number - 1],
            temp_dir,
            f"page_{page_number}.png"
        )
        
        # Construct prompt with current fields and feedback
        user_prompt = f"""
These are the existing fields:
{current_fields}

SPECIFIC FEEDBACK TO APPLY:
{feedback_text}

Instructions:
1. Make ONLY the requested changes.
2. Return the complete updated structure.
3. Never add new fields or remove unmentioned fields.
"""
        
        # Process with LLM
        updated_fields = await process_image_with_llm(
            image_path=image_path,
            system_prompt=EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT,
            user_prompt=user_prompt,
            client=client,
            model=model
        )
        
        return updated_fields