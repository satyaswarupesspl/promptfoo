import tempfile
import base64
import io
import fitz
import subprocess
import asyncio
import traceback
import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any
from PIL import Image
from groq import Groq
from prompts.prompts import EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT, FILED_FORMATTER_PROMPT

trial_count = 0


def convert_to_png(file_path: str, dpi: int = 300, save_folder: str = None) -> List[bytes]:
    """Convert PDF/DOCX/DOC/PNG to PNG images at specified DPI."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == '.pdf':
        png_list = _pdf_to_png(path, dpi)
    elif ext == '.png':
        png_list = _png_to_png(path, dpi)
    elif ext in ['.docx', '.doc']:
        png_list = _doc_to_png(path, dpi)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    return png_list


def _pdf_to_png(pdf_path: Path, dpi: int) -> List[bytes]:
    """Convert PDF to PNG list."""
    doc = fitz.open(pdf_path)
    png_list = []
    zoom = dpi / 72.0

    for page_num in range(doc.page_count):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        png_list.append(pix.tobytes("png"))

    doc.close()
    return png_list


def _png_to_png(png_path: Path, dpi: int) -> List[bytes]:
    """Process PNG to ensure correct DPI."""
    with Image.open(png_path) as img:
        buffer = io.BytesIO()
        img.save(buffer, format='PNG', dpi=(dpi, dpi))
        return [buffer.getvalue()]


def _doc_to_png(doc_path: Path, dpi: int) -> List[bytes]:
    """Convert DOC/DOCX to PNG via LibreOffice."""
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            subprocess.run([
                "soffice", "--headless", "--convert-to", "pdf",
                "--outdir", temp_dir, str(doc_path)
            ], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise Exception("LibreOffice not found")

        pdf_path = Path(temp_dir) / f"{doc_path.stem}.pdf"
        if not pdf_path.exists():
            raise Exception("Failed to convert document to PDF")

        return _pdf_to_png(pdf_path, dpi)


def _save_png_list(png_list: List[bytes], save_folder: str, base_name: str) -> List[str]:
    """Save PNG byte arrays to files."""
    folder = Path(save_folder)
    folder.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for i, png_bytes in enumerate(png_list):
        file_path = folder / f"{base_name}_page_{i+1:03d}.png"
        with open(file_path, 'wb') as f:
            f.write(png_bytes)
        saved_paths.append(str(file_path))

    return saved_paths


def _parse_json_response(content: str) -> Dict:
    """Parse JSON from LLM response, stripping markdown fences if present."""
    content = content.strip()
    # Strip ```json ... ``` or ``` ... ``` fences
    content = re.sub(r'^```(?:json)?\s*', '', content)
    content = re.sub(r'\s*```$', '', content)
    try:
        return json.loads(content.strip())
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON response: {e}\nContent: {content[:200]}")
        return {}


async def encode_image(image_path: str) -> str:
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


async def process_fields_with_llm(
    system_prompt: str,
    user_prompt: str,
    client: Groq,
    model: str = "llama-3.3-70b-versatile"
) -> Dict:
    """
    Process a single page fields through the LLM to format its fields.
        
    Returns:
        str: Raw version of formatted fields
    """
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=model,
            temperature=0,
            max_completion_tokens=1024,
            top_p=0,
            stream=False,
            response_format={"type": "json_object"},
            stop=None,
            seed=5
        )

        return _parse_json_response(chat_completion.choices[0].message.content)

    except Exception as e:
        print(f"Error processing fields - {e}")
        print(traceback.format_exc())
        return {}


async def process_image_with_llm(
    image_path: str,
    system_prompt: str,
    user_prompt: str,
    client: Groq,
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
) -> Dict:
    """
    Process a single image through the LLM to extract its fields.
    
    Args:
        image_path: Path to image file
        client: Groq client instance
        model: The LLM model to use
        
    Returns:
        str: Raw version of extracted fields
    """
    global trial_count

    try:
        base64_image = await encode_image(image_path)

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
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

        raw_content = chat_completion.choices[0].message.content
        extracted_fields = _parse_json_response(raw_content)

        if extracted_fields:
            formatter_prompt = raw_content + f"\n{user_prompt}"
            response = await process_fields_with_llm(FILED_FORMATTER_PROMPT, formatter_prompt, client)
            return response
        else:
            return extracted_fields

    except Exception as e:
        trial_count += 1
        print(f"Error processing image {image_path}: {str(e)}")

        if trial_count < 3:
            return await process_image_with_llm(image_path, system_prompt, user_prompt, client, model)
        else:
            print("Failed to process image - Trials finished.")
            return {}


async def process_text_with_llm(prompt: str, client: Groq, model: str) -> str:
    """
    Generic LLM call to summarise text prompts using the given Groq client and model.
    
    Args:
        prompt: The user prompt to summarise.
        client: Groq client instance.
        model: LLM model name.

    Returns:
        The LLM-generated summarised string.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are an expert summariser."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()


async def process_single_page_feedback_with_summary(
    doc_path: str,
    client: Groq,
    feedback_data: Dict[str, Any],
    feedback_json_path: str = "docs/feedback.json",
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
) -> Dict[str, Any]:
    """
    Process feedback for a single page with summarization of all historical feedbacks.
    """
    page_num = feedback_data['page']
    current_fields = feedback_data.get('fields', {})
    latest_feedback = feedback_data['feedback']
    file_path = str(Path(doc_path).resolve())
    file_name = Path(doc_path).name

    if not os.path.exists(feedback_json_path):
        with open(feedback_json_path, "w") as f:
            json.dump([], f, indent=2)

    with open(feedback_json_path, "r") as f:
        feedback_data_all = json.load(f)

    doc_entry = next((d for d in feedback_data_all if d['file_path'] == file_path), None)
    if not doc_entry:
        doc_entry = {"file_name": file_name, "file_path": file_path}
        feedback_data_all.append(doc_entry)

    page_key = f"page_{page_num}"
    if page_key not in doc_entry:
        doc_entry[page_key] = {"feedback": []}

    doc_entry[page_key]['feedback'].append(latest_feedback)

    summarised_feedback = await process_text_with_llm(
        f"Summarise these feedbacks into a single, clear instruction:\n{json.dumps(doc_entry[page_key]['feedback'], indent=2)}",
        client,
        model
    )

    with open(feedback_json_path, "w") as f:
        json.dump(feedback_data_all, f, indent=2)

    png_images = convert_to_png(doc_path)
    if page_num < 1 or page_num > len(png_images):
        raise ValueError(f"Page number {page_num} out of range")

    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = _save_png_list(
            [png_images[page_num - 1]], temp_dir, f"{Path(doc_path).stem}_page{page_num}"
        )[0]

        extraction_prompt = (
            f"Existing fields:\n{current_fields}\n\n"
            f"Feedback:\n{summarised_feedback}\n\n"
            "Instructions:\n1. Make ONLY requested changes\n"
            "2. Return complete updated structure\n"
            "3. Never add/remove unmentioned fields"
        )

        updated_fields = await process_image_with_llm(
            image_path, EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT, extraction_prompt, client, model
        )

    return {'page': page_num, 'fields': updated_fields, 'feedback': latest_feedback}


async def process_doc_with_llm(
    doc_path: str,
    client: Groq,
    model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
    feedback_json_path: str = "docs/feedback.json"
) -> List[Dict[str, Any]]:
    """
    Process document through the LLM page by page with summarised feedback instructions.
    
    Args:
        doc_path: Path of the document
        client: Groq client instance
        model: The LLM model to use
        feedback_json_path: Path to feedback.json

    Returns:
        List of responses from the LLM for each page with summarised feedback applied.
    """
    png_images = convert_to_png(doc_path)

    feedback_data_all = []
    if os.path.exists(feedback_json_path):
        with open(feedback_json_path, "r") as f:
            feedback_data_all = json.load(f)

    file_name = Path(doc_path).name
    file_entry = next((d for d in feedback_data_all if d['file_name'] == file_name), None)

    extracted_fields = []

    with tempfile.TemporaryDirectory() as temp_dir:
        image_paths = _save_png_list(png_images, temp_dir, Path(doc_path).stem)
        llm_tasks = []

        for page_number, image_path in enumerate(image_paths, 1):
            summarised_feedback = ""
            if file_entry:
                feedback_list = file_entry.get(f"page_{page_number}", {}).get('feedback', [])
                if feedback_list:
                    try:
                        summarised_feedback = await process_text_with_llm(
                            f"Summarise these feedbacks:\n{json.dumps(feedback_list, indent=2)}",
                            client,
                            model
                        )
                    except Exception as e:
                        print(f"Error summarising feedback: {e}")

            user_prompt = (
                f"{summarised_feedback}\n\n"
                "Instructions:\n1. Extract all fields\n"
                "2. Make ONLY requested changes\n"
                "3. Return complete structure"
            )

            llm_tasks.append(
                process_image_with_llm(
                    image_path, EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT, user_prompt, client, model
                )
            )

        try:
            pages = await asyncio.gather(*llm_tasks)
            for page_number, page in enumerate(pages, 1):
                extracted_fields.append({"page": page_number, "fields": page})
        except Exception as e:
            print(f"Error processing document: {str(e)}")

    return extracted_fields