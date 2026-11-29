import os

from stages.stage import SCHEMAS_DIR, Stage


SYSTEM_PROMPT = """
    You are a worldbuilder for an RPG.
    Return ONLY valid JSON (RFC 8259).
    Do NOT add any text, explanation or markdown before or after the JSON.
    Use double quotes only.
    """
USER_PROMPT = """
You are in charge of creating a conflict in an RPG world. You are given a world and a list of characters and must create a conflict using them.
You may not add details to the world, you can only use those provided to you
You may not add or modify any characters, you can only use those provided to you

Rules:
    The conflict must involve exactly 2 characters
    The conflict must relate to EITHER
        - Their relationship
        - The world
    You must include as much detail as necessary to fully convey the conflict, there are fields available to include context, use them

World:
{world}

Characters:
{characters}

Return a JSON object with these fields:
- conflict: 2-3 sentences describing the conflict: what it is about,
  what caused it, and what is at stake.
- conflict_genre: one or more of drama (emotional or interpersonal),
  action (physical or violent), horror (fear, dread, or the supernatural),
  comedy (absurd or lighthearted).
- relationships: one entry containing the two characters (exact names from
  the character list) and a 2-4 sentence description of their history and
  how the conflict could escalate.
"""

# TODO: fill in prompts and parameters
class Conflict(Stage):
    name = "conflict"
    model = os.getenv("CONFLICT_MODEL", "qwen3:4b")
    system_prompt = SYSTEM_PROMPT 
    user_prompt = USER_PROMPT 
    filename = "conflict.json"
    schema_path = SCHEMAS_DIR / "conflict.schema.json"
