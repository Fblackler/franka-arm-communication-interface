from anthropic import Anthropic

def call_haiku(prompt, instructions):
    client = Anthropic()
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=256,
        system=instructions,
        messages=[{"role": "user", "content": prompt}]
    )

    usage = response.usage
    if usage is not None:
        print(f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output")

    text = ""
    for block in response.content:
        if block.type == "text":
            text += block.text
    return text
