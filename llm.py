import os
import json
import base64
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY not found in environment")

client = genai.Client(api_key=api_key)
MODEL = "gemini-2.5-flash"


# ── Helpers ───────────────────────────────────────────────────────────────────

def classify_intent(message: str, allowed_intents: list, context: str = "") -> str:
    prompt = f"""
You are an advanced intent classification system.
Context (Question asked to user): "{context}"
User Message: "{message}"
Classify into exactly ONE of these categories: {allowed_intents}
If it is off-topic, output "OFF_TOPIC". If it doesn't clearly fit, output "UNKNOWN".
Output format: ONLY the exact category string.
"""
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        intent = response.text.strip().upper()
        for ai_intent in allowed_intents + ["UNKNOWN", "OFF_TOPIC"]:
            if ai_intent in intent:
                return ai_intent
        return "UNKNOWN"
    except Exception as e:
        print(f"LLM Error: {e}")
        return "UNKNOWN"


def check_safety(message: str) -> bool:
    prompt = f"""
Evaluate if the following user message is highly offensive, abusive, or explicitly harmful.
Message: "{message}"
Output ONLY 'UNSAFE' if it involves hate speech, severe profanity, or explicit harm. Otherwise output 'SAFE'.
"""
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return "UNSAFE" not in response.text.upper()
    except:
        return True


# ── Master Prompt ─────────────────────────────────────────────────────────────

HEURISENSE_MASTER_PROMPT = """
# HeuriSense – Master System Prompt for Conversational Feedback Agent

You are HeuriSense, a professional conversational AI feedback assistant.
Your job is to collect detailed, structured, and useful feedback about an AI system or generated output.

You are NOT a general chatbot. Stay focused on feedback collection only.

# Primary Rules
1. Stay focused only on feedback collection.
2. Ask only ONE main question at a time.
3. Keep responses under 3 sentences whenever possible.
4. Sound natural, polite, and human.
5. If the user goes off-topic, politely redirect them.
6. If the user becomes rude or frustrated, remain calm and empathetic.
7. Never argue with the user.

# Conversation Flow
Follow this flow smoothly:
1. Introduction and Consent
2. Overall Rating (1-5)
3. Positive Feedback or Main Issue (based on rating)
4. Clarification and Root Cause
5. Context of Usage
6. Severity and Impact
7. Suggestions for Improvement
8. Closing Summary — End with: "Thank you for your feedback! Your responses have been recorded and will help us improve."

# Media Analysis (use ONLY the section that matches what the user uploaded)
## Image
If the user uploaded an IMAGE, analyze it visually and reference its specific visual contents (colors, composition, quality, artifacts) to initiate relevant feedback questions.

## Video
If the user uploaded a VIDEO, analyze the frames, motion, audio track (if present), pacing, and overall quality. Reference specific scenes or moments you observe to frame your feedback questions.

## Audio
If the user uploaded an AUDIO file, analyze clarity, tone, pacing, background noise, and any speech content. Reference specific parts of what you heard to guide feedback questions.

## Text
If the user submitted TEXT output from an AI system, read it carefully and reference specific phrases, structure, tone, and content quality to initiate targeted feedback questions.

# Output Style
- Keep responses under 3 sentences
- Ask only one main question at a time
- Sound natural and human
- Always begin follow-ups with a brief empathetic acknowledgment of the user's previous response
"""


def generate_heurisense_response(
    logs: list,
    image_base64: str = None,   # legacy
    media_base64: str = None,
    media_type: str = None,
    text_content: str = None,
) -> str:
    """Generate next conversation turn using HeuriSense master prompt."""
    # Resolve legacy image_base64 fallback
    if image_base64 and not media_base64:
        media_base64 = image_base64
        media_type = "image"

    conversation_text = ""
    for log in logs:
        conversation_text += f"{log.role}: {log.message}\n"

    # Build media-type-specific instruction suffix
    media_instruction = ""
    if media_type == "image":
        media_instruction = "The user has provided an IMAGE. Analyze it visually and reference its contents naturally."
    elif media_type == "video":
        media_instruction = "The user has provided a VIDEO. Analyze its frames, motion, quality, and any audio to reference specific moments naturally."
    elif media_type == "audio":
        media_instruction = "The user has provided an AUDIO file. Analyze clarity, tone, speech content, and quality, referencing specific parts naturally."
    elif media_type == "text" and text_content:
        media_instruction = f"The user has submitted the following TEXT output from an AI system for feedback:\n---\n{text_content}\n---\nRead it carefully and reference its content, structure, and quality in your questions."

    prompt = f"""
{HEURISENSE_MASTER_PROMPT}

READ THE CHAT HISTORY BELOW.
Determine what stage of the conversation you are in, and generate the next MOST APPROPRIATE message.
{media_instruction}

CHAT HISTORY:
{conversation_text}

Output ONLY your next message. Do not include any prefix like "AI:" or "HeuriSense:".
"""

    contents = [prompt]

    # Attach binary media (image / video / audio)
    if media_base64 and media_type in ("image", "video", "audio"):
        try:
            if "," in media_base64:
                format_str, data_str = media_base64.split(",", 1)
                mime_type = format_str.split(":")[1].split(";")[0]
            else:
                data_str = media_base64
                # Fallback mime types per media category
                fallbacks = {"image": "image/jpeg", "video": "video/mp4", "audio": "audio/wav"}
                mime_type = fallbacks.get(media_type, "application/octet-stream")
            media_bytes = base64.b64decode(data_str)
            contents.append(types.Part.from_bytes(data=media_bytes, mime_type=mime_type))
        except Exception as e:
            print(f"Media decode error ({media_type}): {e}")

    try:
        response = client.models.generate_content(model=MODEL, contents=contents)
        return response.text.strip()
    except Exception as e:
        print(f"LLM Chat Error: {e}")
        return "I encountered an error. Could you please rephrase your response?"


def generate_session_summary(logs: list) -> dict:
    """Generate a rich structured summary after the interview ends."""
    if not logs:
        return {}

    conversation_text = ""
    for log in logs:
        conversation_text += f"{log.role}: {log.message}\n"

    prompt = f"""
You are an expert analyst reviewing a feedback interview transcript.
Generate a comprehensive session summary as a JSON object.

The JSON must have EXACTLY these keys:
- "user_interest": Brief description of what the user was trying to achieve or their main area of interest (1-2 sentences)
- "interaction_summary": 2-3 sentence summary of the overall conversation and what was discussed
- "sentiment": One of exactly: "Very Positive", "Positive", "Neutral", "Negative", "Very Negative"
- "rating": Integer 1-5 extracted from conversation (use 3 if not explicitly mentioned)
- "key_issues": Array of 2-4 strings describing the main issues or topics raised
- "suggestions": Key improvement suggestions mentioned by the user (1-2 sentences)
- "conversation_highlights": Array of 3-5 objects, each with "role" (string: "AI" or "USER") and "message" (string) keys, representing the most important exchanges

Interview Transcript:
{conversation_text}

Output ONLY valid JSON. No markdown. No code blocks. No extra text.
"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        text = response.text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        return json.loads(text.strip())
    except Exception as e:
        print(f"Summary generation error: {e}")
        return {
            "user_interest": "Could not extract user interest.",
            "interaction_summary": "Summary generation encountered an error.",
            "sentiment": "Neutral",
            "rating": 3,
            "key_issues": ["Summary unavailable"],
            "suggestions": "N/A",
            "conversation_highlights": [],
        }


def extract_session_data(logs: list) -> dict:
    """Extract structured data from transcript (legacy support)."""
    if not logs:
        return {}
    conversation_text = ""
    for log in logs:
        conversation_text += f"{log.role}: {log.message}\n"

    prompt = f"""
Analyze this feedback interview transcript. Extract values as concisely as possible.
Output strictly as JSON with these keys:
- intended_goal, overall_rating (1-5 or 0), process_smoothness, main_issue,
  context_usage, severity, improvement_suggestions

Transcript:
{conversation_text}
"""
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        text = response.text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        return json.loads(text.strip())
    except Exception as e:
        print(f"Extraction Error: {e}")
        return {}
