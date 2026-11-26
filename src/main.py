"""Transcribe a spoken arm command and print the selected model's response.
Step 1: Store transcription as a string.
Step 2: Pass trancription to LLM to indentify the target objects and required tools.
Step 3: Find target objects in CV.
    -> If can't find, use searching function, and fail if can't find
Step 4: Define state of tools and objects somehow? CV? Image analysis by LLM?
Step 5: Pass transcription, object positions and object states to LLM
    for it to make a plan: a series of action functions.
    -> Step 6: Request user action if needed, if robot can't achieve the requested result. Or fail.
Step 6: Plan movement commands from functions and send to robot




"""


# Example task: "Put the blue block upright on the tray."
# 1. Whisper returns the spoken command as text.
# 2. The LLM identifies two target objects: a blue block and a tray.
# 3. Perception matches them to scene IDs blue_block_1 and tray_1.
#    If two blocks match, ask which one. If none match, search once and report
#    that the block could not be found if the search fails.
# 4. The scene reports the block on the table, the tray clear, and the gripper empty.
# 5. The LLM proposes this ordered plan from the supported actions:
#    - Positioning: pick(object_id="blue_block_1")
#    - Positioning: place(object_id="blue_block_1", target_id="tray_1",
#                         orientation="upright")
# 6. Python checks the action names, arguments, and object IDs. Isaac Sim's
#    motion planner checks whether each move is reachable and collision-free.
#    Verify the grasp before placing, then check that the block is on the tray
#    and upright. Report the outcome, or stop and report the step that failed.

import argparse
import json

from pathlib import Path
from dotenv import load_dotenv
from haiku import call_haiku
from luna import call_luna
from transcription import read_transcript

# Load instructions from json
instructions_path = Path(__file__).resolve().parent / "config/LLM_instructions.json"
with instructions_path.open(encoding="utf-8") as file:
    instructions = json.load(file)

CONTEXT = instructions["context"]
IDTF_INSTRUCTIONS = "\n".join(instructions["idtf_instructions"])
PLAN_INSTRUCTIONS = instructions["plan_instructions"]


def parse_identification(reply):
    reply = reply.strip()
    lines = reply.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ("```json", "```") and lines[-1].strip() == "```":
        reply = "\n".join(lines[1:-1])

    return json.loads(reply)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--luna", dest="call_model", action="store_const",
                        const=call_luna, help="Use GPT-6 Luna")
    models.add_argument("--haiku", dest="call_model", action="store_const",
                        const=call_haiku, help="Use Claude Haiku 5.5")
    args = parser.parse_args()

    try:
        transcript = read_transcript()
        if transcript:
            reply = args.call_model(transcript, IDTF_INSTRUCTIONS)
            result = parse_identification(reply)

            target_objects = result["target_objects"]
            required_tools = result["required_tools"]

            print("Objects:", target_objects)
            print("Tools:", required_tools)
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from None



if __name__ == "__main__":
    main()
