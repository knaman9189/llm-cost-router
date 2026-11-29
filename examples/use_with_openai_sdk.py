"""Use the router from any existing OpenAI SDK code - only the base_url changes.

    uvicorn llm_router.server:create_app --factory --port 8000
    python examples/use_with_openai_sdk.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="auto",  # the router picks the model
    messages=[{"role": "user", "content": "Summarise this support ticket about a failed refund."}],
)
print(resp.choices[0].message.content)
print(resp.model_extra.get("x_router"))  # which tier answered, cost, baseline, attempts
