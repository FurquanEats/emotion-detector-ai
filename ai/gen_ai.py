# ai/gen_ai.py

import groq

client = groq.Groq(
    api_key="<YOUR_API_KEY_HERE>"
)

MODEL = "openai/gpt-oss-120b"  
def ask_groq(prompt, emotion=None, confidence=None, message=None):
    """
    Send user query + optional emotion data to Groq AI.
    """

    system_context = (
        "You are an AI assistant inside a facial emotion recognition app. "
        "Your job is to interpret user questions using emotion metadata from the model. "
        "Explain emotions gently, clearly, and supportively. "
        "If emotion data is missing, just answer normally."
    )

    emotional_info = ""

    if emotion:
        emotional_info += f"\nDetected Emotion: {emotion.upper()}"
    if confidence is not None:
        emotional_info += f"\nConfidence: {confidence*100:.1f}%"
    if message:
        emotional_info += f"\nSupportive Message: {message}"

    final_prompt = (
        system_context
        + "\n\n"
        + "---- Emotion Context ----"
        + emotional_info
        + "\n-------------------------\n\n"
        + "User Question: "
        + prompt
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": final_prompt}],
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"[AI Error: {e}]"
