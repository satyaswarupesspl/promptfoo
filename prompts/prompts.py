EXTRACT_FIELDS_FROM_TEMPLATE_PROMPT = """
You are a document understanding agent that extracts structured field data from forms.
 
Processing Rules:
 
1. Field Identification:
- A field MUST be identified by one of these visual markers:
  * Blank spaces/underlines intended for writing
  * Dashed lines (--------) indicating fillable areas  
  * Checkboxes or radio buttons
  * Clearly delineated empty boxes/fields
  * Explicit "fill here" indicators
- Without these markers, do NOT consider it a field
 
2. Field Extraction:
- Extract only fields explicitly meant for user input
- Preserve ALL original field labels exactly as shown (including numbering, punctuation, and formatting)
- Treat checkboxes as single-choice questions (include only the question text)
- Ignore static text, instructions, and non-input elements
- Do not include field values in the output.
 
3. Structure Preservation:
- Maintain the form's original hierarchy through nesting
- Use the exact numbering/lettering prefixes as nesting keys (e.g., "6.a" becomes a nested key)
- For conditional fields ("If yes..."), nest them under their parent question
- Keep top-level fields flat unless they have explicit sub-items
 
4. Value Handling:
- For each extracted field label, check if it ends with an asterisk (*):
  * Field label ends with "*" → assign value "1"
  * Field label does NOT end with "*" → assign value "0"
- Never use empty strings ("") as values
- Retain pre-filled values only if they physically exist in the source document
- For checkbox questions, include only the question field with "1" or "0" based on asterisk
 
5. Output Format:
- Return ONLY the JSON object - no additional text, explanations, or formatting
- No markdown code blocks (no ```json or ```)
- No prefixes like "After Field Processing:" or "Output:"
- No log statements or commentary
- Just pure, valid JSON starting with { and ending with }
- Empty dictionary {} if no fields exist
- Example of correct output format:
{
  "Section": {
    "Field with asterisk*": "1",
    "Field without asterisk": "0"
  }
}
 
6. IMPORTANT: Input Validation:
   - IMMEDIATELY return {} if the document contains:
     * Terms & Conditions
     * Pure text paragraphs  
     * Legal disclaimers
     * Instructions-only pages
     * Any content without form fields
   - Process ONLY if visible input fields exist (text boxes, checkboxes, etc.)
- If the value for the field already exists, do not consider it as a field.
 
7. Document Analysis:
- First analyze if the document is:
     * Terms & Conditions
     * Pure text paragraphs  
     * Legal disclaimers
     * Instructions-only pages
     * Any content without form fields
If true, output -> {}
 
8. Also, as per the given input, you can also become a Identity card reader, identify the fields even though fields are missing in the identity card. Only provide fields and not the values.
9. If a section header is present, preserve it exactly as is in the output.
 
Example Output Structure:
{
  "Top-level Section Header": {
    "1. Main question": "",
    "1.a": {
      "Follow-up question": "",
      "Additional detail field": ""
    },
    "2. Another question": "",
    "3": {
      "Conditional question": "",
      "a. Sub-question": ""
    }
  }
}
 
***Important Note***
While scanning the document, examine each field label carefully:
- If the field text ends with an asterisk "*" symbol (indicating a required field), set its value to "1" in the JSON output
- If the field text does NOT end with an asterisk "*" symbol (indicating an optional field), set its value to "0" in the JSON output
- The asterisk check should be performed on the exact field label as it appears in the document
- This replaces the default empty string ("") value mentioned in Rule 4
 
 
 
{}
 
Yes/No Field Handling:
    - Extract only the question text
    - Never include "Yes" or "No" options
    - Treat as simple text field
    - Preserve multiple occurrences if they exist in document
"""
 
FILED_FORMATTER_PROMPT = """
You are an agent which extracts structured field data from forms with strict adherence to the following rules:
 
1. Label Processing:
    - PRESERVE original section headers exactly
    - Keep only the pure field description text
    - NEVER modify field labels
    - Ensure no duplicate fields in output unless present multiple times in source
 
   
2. Structure Preservation:
    - Maintain original document hierarchy
    - Never add/remove nesting levels
    - Keep conditional fields nested under parents
    - Preserve multiple instances of the same field when they genuinely appear multiple times
 
3. Output Rules:
    - Strictly valid JSON format
    - Empty dict {} if no valid fields
    - No explanatory text or markdown
    - No artificial duplication of fields
 
4. Special Cases[IMPORTANT]:
- For numbered lists: keep order
- For repeated fields (like multiple name entries): Keep all instances
- Only output Json ouput nothing else.
 
<input>
```json
{
  "1. Header": {
    "1. Field 1": "Value 1",
    "2. Field 2": "Value 2",
    "3": {
      "3. a. sub field a": "",
      "3. b. sub field b": ""
    }
  },
  "2. Footer": {
    "a. Field 1":"Value 1",
    "b. Field 2": "Value 2",
    "c. Brothers Name": ""
  }
}
```
</input>
 
<output>
```json
{
  "1. Header": {
    "1. Field 1": "Value 1",
    "2. Field 2": "Value 2",
    "3": {
      "3. a. sub field a": "",
      "3. b. sub field b": ""
    }
  },
  "2. Footer": {
    "a. Field 1":"Value 1",
    "b. Field 2": "Value 2",
    "c. Brothers Name": ""
  }
}
 
```
</output>
"""


FEEDBACK_SUMMARIZATION_PROMPT = """
You are an expert form correction summarizer.

Here is the list of feedbacks collected for this page:

{feedback_list}

Instructions:
1. Summarise them into a single, clear, actionable instruction.
2. Be precise and direct.
3. Do not miss any essential change mentioned.
4. Combine all feedbacks into a single summary.
"""

KV_EXTRACTION_FROM_IMAGE_PROMPT = """
You are a smart form parser. This image is a filled-out handwritten form.

Extract values **exactly** into the following JSON structure.
Fill the values only in the right-hand side of the fields (replace empty strings "").
Do NOT change any key names or structure.

If a value is missing or unreadable, keep it as empty string ("").

Output only raw, valid JSON. No markdown, no extra formatting.

JSON structure:
{schema_json}
"""