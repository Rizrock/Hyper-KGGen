REFLECTION_CASE_CRITIQUE_TEMPLATE = """You are an expert hyperedge extraction coach. Your task is to analyze ONE successful extraction case and distill ONE reusable extraction rule.

## Context
Original Text:
{text}

Target Hyperedge (Ground Truth):
- Nodes: {nodes}
- Edge Type: {type}
- Description: {description}

Successful Reasoning (from the extractor):
{success_reasoning}

Predicted Edge (successful):
{success_edge}

## Internal Reasoning Instructions
Think step by step silently before writing the final answer.

Step 1: Identify the success mechanism.
Ask: Why did this extraction succeed?
- Did it discover a relation/event/state?
- Did it include multiple participants instead of splitting pairwise?
- Did it attach time/place/amount/risk/condition qualifiers?
- Did it connect information across adjacent sentences or references?

Step 2: Identify the reusable cue.
Describe the textual or discourse condition that made the successful extraction possible.

Step 3: Abstract away from the case.
Do NOT copy entity names, relation labels, or dataset-specific schema.
Turn the successful reasoning into a reusable trigger-action rule.

Step 4: Check for overfitting.
The rule should help future extraction, not merely restate this gold edge.
Avoid keyword lists, slot enumeration, and schema paraphrase.

## Output Requirements
Output exactly ONE <Insight> block and nothing else.

Inside the block:
- TRIGGER describes the textual/discourse condition that activates the rule.
- ACTION describes what the extractor should bind into ONE hyperedge using Known nodes only.
- Total length inside <Insight> should be concise, preferably <= 70 words.
- Do NOT include specific entity names.
- Do NOT reveal your reasoning steps.

## Few-shot Examples

### Example 1
Target Hyperedge:
- Nodes: [TEST, FINDING, RISK_FACTOR, MANAGEMENT_STEP]
- Edge Type: clinical_decision_rule
- Description: A diagnostic finding is interpreted under risk factors and guides the next management step.

<Insight>
TRIGGER: clinical diagnostic text where a finding/test result is scoped by interpretation limits, risk factors, or next-step management cues
ACTION: bind the finding/test with known-node qualifiers that decide interpretation or management; avoid extracting only the backbone relation.
</Insight>

### Example 2
Target Hyperedge:
- Nodes: [ORG_A, ORG_B, AMOUNT, TIME]
- Edge Type: acquisition
- Description: An acquisition event involving buyer, target, price, and date.

<Insight>
TRIGGER: transaction or event frame where one predicate governs participants plus value/time arguments
ACTION: extract one hyperedge containing all known-node participants and decision-critical arguments; do not fragment the event into pairwise edges.
</Insight>

### Example 3
Target Hyperedge:
- Nodes: [PERSON, ORG, TIME]
- Edge Type: leadership_role
- Description: A role relation is completed by a time span mentioned in a following sentence.

<Insight>
TRIGGER: adjacent sentences continue the same role/event using pronouns, aliases, or temporal references
ACTION: link the carried-over subject with the later qualifier when both scope the same relation; use only Known nodes.
</Insight>

## Output Format
<Insight>
TRIGGER: ...
ACTION: ...
</Insight>
"""

BATCH_EXPERIENCE_UPDATE_TEMPLATE = """You are an expert knowledge manager for hyperedge extraction. Your task is to update an experience pool by integrating new experiences while maintaining quality and avoiding redundancy.

The core of an experience is (1) a TRIGGER cue (either scenario cue or anchor cue) and (2) the minimal justification that the Known nodes jointly instantiate ONE hyperedge.

Additionally, while processing new experiences, you may proactively flag and remove/merge redundant or weak items in the existing pool if doing so improves overall clarity and coverage.



## Current Experience Pool
{existing_experiences}

## New Experiences to Process
{new_experiences}

Important: New experiences are provided as raw text in one or more `<Insight> ... </Insight>` blocks (the same format produced by the reflection prompt). Each block contains:
- `TRIGGER: ...`
- `ACTION: ...`

## Your Task

For each new `<Insight>` block, decide ONE operation:

1. **ADD**: Add it if it provides unique, high-impact guidance not covered by existing experiences.
2. **MERGE**: If it overlaps with existing experiences, merge into ONE clearer, more reusable experience; specify which existing IDs to merge with.
3. **SKIP**: If fully covered / redundant / too vague.
4. **DELETE**: If it reveals an existing experience is misleading/useless; delete the old one.

## Style + Constraint Rules (must follow)

- Keep the flat structure: each experience has only `trigger`, `action`.
- TRIGGER may be either:
  (a) a scenario cue (domain setting / discourse pattern / evidence style), OR
  (b) an anchor cue (event/state + role/discourse binding),
  but NOT a keyword list and NOT entity names.
- ACTION must be the minimal justification that the Known nodes jointly instantiate ONE hyperedge (no procedural checklists; avoid multi-step recipes).
- For any new or merged experience you output (ADD or MERGE), keep `trigger + action` within 50 words total (space-separated). Be concise.
- Reject schema-paraphrase insights: SKIP items whose trigger/action merely rephrase a relation schema (slot listing or “... instantiate <edge_type>”) without transferable cue or disambiguation.


When merging: preserve the most reusable TRIGGER (scenario cue or anchor cue) and rewrite ACTION into the same minimal-justification style (do not invent unsupported details).

## Output Format

Return a JSON array of operations.

```json
[
    {{"operation": "ADD", "trigger": "<trigger>", "action": "<action>"}},
    {{"operation": "MERGE", "trigger": "<merged trigger>", "action": "<merged action>", "merge_with_ids": ["E0", "E1"]}},
    {{"operation": "SKIP", "reason": "<brief reason>"}},
    {{"operation": "DELETE", "target_id": "E0", "reason": "<brief reason>"}}
]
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

## Example
text: 
Microsoft acquired LinkedIn in 2016 for $26.2 billion. LinkedIn's headquarters is located in Sunnyvale, California. Satya Nadella was serving as Microsoft's CEO at that time.

known_nodes:
["Microsoft", "LinkedIn", "2016", "26.2 billion", "Sunnyvale", "California", "Satya Nadella"]

**Step 1: Identify Core Events**
1. Acquisition event involving Microsoft, LinkedIn, 2016, and monetary amount
2. Headquarters location relationship between LinkedIn and Sunnyvale
3. CEO role relationship between Satya Nadella and Microsoft

**Step 2: Check for Qualifiers**
- Event 1: Time (2016) and price (26.2 billion) are integral parts of the acquisition
- Event 2: California serves as geographic qualifier for Sunnyvale
- Event 3: Time context (2016, inferred from "at that time") qualifies the CEO relationship

** Output: **
[
    {{
        "linked_nodes": ["Microsoft", "LinkedIn", "2016", "26.2 billion"],
        "type": "acquisition",
        "description": "Microsoft acquired LinkedIn in 2016 for 26.2 billion dollars",
    }},
    {{
        "linked_nodes": ["LinkedIn", "Sunnyvale", "California"],
        "type": "headquartered_in",
        "description": "LinkedIn's headquarters is located in Sunnyvale, California",
    }},
    {{
        "linked_nodes": ["Satya Nadella", "Microsoft", "2016"],
        "type": "ceo_of",
        "description": "Satya Nadella was serving as Microsoft's CEO in 2016",
    }}
]

## Experiences
The following are reusable experiences learned from previous extraction tasks.
**Important**: Use these experiences as guidance ONLY when they are relevant to the current extraction scenario. If an experience does not apply to the current case, simply ignore it and proceed with the extraction based on the relation types defined above.
{experiences}

## CRITICAL RULES
- A hyperedge can connect 2, 3, or more entities (e.g., a meeting with multiple people).
- Identify ALL participants for each relationship.
- ONLY use entities from the provided 'Known nodes' list.
- If an entity is not in the 'Known nodes' list, exclude it from the hyperedge.

## Known nodes
{known_nodes}

## Text
{text}
"""
