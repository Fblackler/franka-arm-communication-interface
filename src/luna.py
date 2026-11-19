from openai import OpenAI

def call_luna(prompt):
    client = OpenAI()
    response = client.responses.create(
        model="gpt-6-luna",
        instructions="Reply in one short sentence. If the command is unclear, ask one short question.",
        input=prompt
    )
    usage = response.usage
    if usage is not None:
        print(f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output")

    return response.output_text
