from typing import Dict, Any, Optional
from pydantic import BaseModel


# ============================================================================
# Experience Formatting Utility
# ============================================================================

def format_experience(experiences: Optional[Dict[str, Any]]) -> str:
    if not experiences: 
        return "None"
    
    formatted_parts = []
    for exp_id, exp_data in experiences.items():
        formatted_parts.append(
            f"[{exp_id}] TRIGGER: {exp_data['trigger']}\n"
            f"    ACTION: {exp_data['action']}"
        )

    return "\n".join(formatted_parts) if formatted_parts else "None"


# ============================================================================
# Prompts
# ============================================================================

MENTION_EXTRACTION_PROMPT = """You are a named entity recognition assistant responsible for identifying named entities from the given text.
Text: {text}

Notes:
1. First, determine whether the text contains meaningful information. If it's just meaningless symbols, output: {{State : False}}.
2. Extract all named entities from the text.
3. Each entity should have three parts:
    - name: The mention text, converted to **lowercase** and **singular form** (e.g., "Butterflies" -> "butterfly", "Eggs" -> "egg").
    - type: MUST be one of the standard types listed above (in UPPERCASE).
    - description: A brief description of what this entity is.
4. Output the extracted entities as a list of objects.
Output MUST be valid JSON only.
JSON format: {{"mentions":[{{"name":"","type":"","description":""}}]}}
"""

NODE_EXTRACTION_PROMPT = """You are an NLP expert for node merging.
Merge multiple node instances into one unified node.

Nodes:
{text}
"""

EDGE_EXTRACTION_PROMPT = """You are an expert hypergraph extraction assistant. 
Extract complex relationships (hyperedges) that involve MULTIPLE entities simultaneously from the given text.

## Extraction Strategy

Follow this step-by-step approach for each relation:

**Step 1: Identify Core Relations**
- Look for events, actions, or states that connect entities
- Identify the primary relationship type (e.g., "founded", "acquired", "located_in")
- Treat each event/action/state as ONE relation instance; do not split it into multiple pairwise relations.

**Step 2: Check for Qualifying Arguments**
- Scan for temporal qualifiers (years, dates, time periods)
- Look for spatial qualifiers (locations, places)
- Identify conditional qualifiers (circumstances, conditions)

## Experiences
The following are reusable experiences learned from previous extraction tasks.
**Important**: Use these experiences as guidance ONLY when they are relevant to the current extraction scenario. If an experience does not apply to the current case, simply ignore it and proceed with the extraction based on the relation types defined above.
{experiences}

CRITICAL RULES:
1. A hyperedge can connect 2, 3, or more entities (e.g., a meeting with multiple people).
2. Identify ALL participants for each relationship.
3. ONLY use entities from the provided 'Known nodes' list.
4. If an entity is not in the 'Known nodes' list, exclude it from the hyperedge.

Known nodes: {known_nodes}

Text:
{text}

Output MUST be valid JSON only.
JSON format: {{"edges":[{{"reasoning_trajectory":"","linked_nodes":[""],"type":"","description":""}}]}}

"""


class HypergraphPrompts(BaseModel):
    extract_node: str = MENTION_EXTRACTION_PROMPT
    merge_nodes: str = NODE_EXTRACTION_PROMPT
    extract_edge: str = EDGE_EXTRACTION_PROMPT
