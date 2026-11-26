from openai import OpenAI

def call_luna(prompt, instructions):
    client = OpenAI()
    response = client.responses.create(
        model="gpt-6-luna",
        instructions=instructions,
        input=prompt
    )
    usage = response.usage
    if usage is not None:
        print(f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output")

    return response.output_text
