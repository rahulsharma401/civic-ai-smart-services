import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

token = os.getenv("HF_TOKEN")

if not token:
    print("ERROR: HF_TOKEN was not found in .env")
    exit()

print("Token found. Connecting to Hugging Face...")

client = InferenceClient(
    api_key=token
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {
            "role": "user",
            "content": "Say hello and tell me that the AI connection is working."
        }
    ],
    max_tokens=100
)

print("\nAI RESPONSE:")
print(response.choices[0].message.content)