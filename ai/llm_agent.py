from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load small, fast, REAL LLM
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

def llm_agent(query):
    prompt = f"You are an AI assistant for an emotion detection project. Answer simply: {query}"

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=120)

    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return reply
