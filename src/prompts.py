HARD_CASE_CRITIQUE_TEMPLATE = """
"""
# REFLECTION_CASE_CRITIQUE_TEMPLATE = 
# """You are an expert hyperedge extraction coach. Your task is to analyze ONE successful extraction case and distill ONE reusable experience.

# This reflection should be FOCUSED and integrated: the most important thing is the ANCHOR cue in the text and the minimal reasoning that justified creating the successful hyperedge.

# ## Context

# Original Text:
# {text}

# Target Hyperedge (Ground Truth):
# - Nodes: {nodes}
# - Edge Type: {type}
# - Description: {description}

# Successful Reasoning (from the extractor):
# {success_reasoning}

# Predicted Edge (successful):
# {success_edge}

# ## Goal

# Produce exactly ONE experience in a flat format that is maximally reusable:
# - SKILL: keep it as RELATION_DISCOVERY
# - TRIGGER: the anchor cue described structurally (predicate/event/state + argument structure / binding cues), NOT a keyword list
# - ACTION: NOT a procedural checklist; instead write the minimal reasoning that links the anchor cue to choosing these nodes as ONE relation instance (why one edge, not split).

# ## What to do (think silently, then output)

# Step 1 — Identify the anchor:
# - What exact kind of cue signaled that a relation instance exists (event/action/state; roles implied by syntax/discourse)?

# Step 2 — Summarize the reasoning:
# - Why do the participating nodes belong to ONE relation instance?
# - If cross-sentence linking helped, mention the coreference/continuation cue as part of the reasoning.

# ## Output Format (MUST follow exactly)

# <Insight>
# SKILL: RELATION_DISCOVERY
# TRIGGER: one concrete structural condition that signals the anchor (no entity names)
# ACTION: the minimal reasoning that justifies forming ONE hyperedge from Known nodes 
# </Insight>

# Hard rules:
# - Output exactly ONE <Insight> block.
# - Do NOT include any extra text outside the block.
# - Do NOT include any specific entity names from this case; use role placeholders (PERSON/ORG/PLACE/TIME/AMOUNT/etc.) and the “Known nodes only” constraint.
# """

REFLECTION_CASE_CRITIQUE_TEMPLATE = """You are an expert hyperedge extraction coach. Your task is to analyze ONE successful extraction case and distill ONE reusable skill.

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

## Goal
Produce exactly ONE skill that is maximally reusable (can be scenario-specific OR general):
- SKILL must be RELATION_DISCOVERY
- TRIGGER can be either:
  (a) a scenario cue (domain setting / discourse pattern / evidence style), OR
  (b) a relation anchor cue (event/state + role binding),
  but NOT a keyword list and NOT entity names.
- ACTION is the minimal justification that the Known nodes jointly instantiate ONE hyperedge.

## Output constraints
- Output exactly ONE <Insight> block and nothing else.
- Total length inside <Insight> must be <= 50 words (space-separated).
- Avoid schema paraphrase: do NOT restate the edge type or enumerate its slots (e.g., “X,Y,Z instantiate <edge_type>”); instead state a reusable cue and minimal evidence-binding rationale.
- Do NOT include any specific entity names; use role placeholders (PERSON/ORG/PLACE/TIME/AMOUNT/etc.).

## Examples
<Insight>
SKILL: RELATION_DISCOVERY
TRIGGER: reported-attribution frame (“SOURCE says/according to SOURCE”) linking an act/state to a subject and a target
ACTION: treat SOURCE as evidence context; bind subject+target under the attributed act/state as one relation instance
</Insight>

<Insight>
SKILL: RELATION_DISCOVERY
TRIGGER: identity-change narration contrasting “formerly/previously” with “now/renamed” plus an explicit TIME marker
ACTION: bind prior-identity+new-identity+TIME as one continuous transformation event grounded by the contrast cue
</Insight>

<Insight>
SKILL: RELATION_DISCOVERY
TRIGGER: biomedical claim sentence where a TREATMENT is said to “inhibit/activate” a TARGET via a PATHWAY/protein marker
ACTION: bind TREATMENT+TARGET+MEDIATOR as one mechanistic relation when the mediator is presented as the causal link, not a separate fact
</Insight>

<Insight>
SKILL: RELATION_DISCOVERY
TRIGGER: legal/contract clause using “Party A shall/ must” with an action directed to Party B and a specified object/service
ACTION: bind PARTY_A+PARTY_B+OBJECT under the obligation predicate as one relation instance because the clause scopes them jointly
</Insight>

<Insight>
SKILL: RELATION_DISCOVERY
TRIGGER: software architecture text stating “COMPONENT A depends on/ calls/ integrates with COMPONENT B through INTERFACE/PROTOCOL”
ACTION: bind COMPONENT_A+COMPONENT_B+INTERFACE as one interaction relation when the interface names the linkage between the two components
</Insight>

## Output Format (MUST follow exactly)
<Insight>
SKILL: RELATION_DISCOVERY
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
- `SKILL: ...` (Default to RELATION_DISCOVERY)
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

# BATCH_EXPERIENCE_UPDATE_TEMPLATE = """You are an expert knowledge manager for hyperedge extraction. Your task is to update an experience pool by integrating new experiences while maintaining quality and avoiding redundancy.

# This project uses an integrated reflection style: the core of an experience is (1) a structural ANCHOR cue in the text and (2) the minimal reasoning that justified forming ONE hyperedge instance.



# ## Current Experience Pool
# {existing_experiences}

# ## New Experiences to Process
# {new_experiences}

# Important: New experiences are provided as raw text in one or more `<Insight> ... </Insight>` blocks (the same format produced by the reflection prompt). Each block contains:
# - `SKILL: ...` (may be missing; default to RELATION_DISCOVERY)
# - `TRIGGER: ...`
# - `ACTION: ...`

# ## Your Task

# For each new `<Insight>` block, decide ONE operation:

# 1. **ADD**: Add it if it provides unique, high-impact guidance not covered by existing experiences.
# 2. **MERGE**: If it overlaps with existing experiences, merge into ONE clearer, more reusable experience; specify which existing IDs to merge with.
# 3. **SKIP**: If fully covered / redundant / too vague.
# 4. **DELETE**: If it reveals an existing experience is misleading/obsolete; delete the old one (and typically ADD the improved version).

# ## Style + Constraint Rules (must follow)

# - Keep the flat structure: each experience has only `pattern`, `trigger`, `action`.
# - TRIGGER must be structural (event/action/state + argument/discourse binding). Do NOT provide keyword lists.
# - ACTION must be minimal reasoning that justifies forming ONE hyperedge instance from Known nodes (why one edge, not split). Do NOT write procedural checklists (avoid "NODE_ACTION:" / multi-step recipes).
# - Do NOT include any specific entity names; use role placeholders (PERSON/ORG/PLACE/TIME/AMOUNT/etc.).

# When merging: preserve the strongest structural TRIGGER and rewrite ACTION into the same integrated minimal-reasoning style (do not invent unsupported details).

# ## Output Format

# Return a JSON array of operations. Use **pattern** to store the selected SKILL name (one of: RELATION_DISCOVERY | EXPAND_PARTICIPANTS | ATTACH_QUALIFIERS | CROSS_SENTENCE_LINK).

# ```json
# [
#     {{"operation": "ADD", "pattern": "<SKILL>", "trigger": "<trigger>", "action": "<action>"}},
#     {{"operation": "MERGE", "pattern": "<SKILL>", "trigger": "<merged trigger>", "action": "<merged action>", "merge_with_ids": ["E0", "E1"]}},
#     {{"operation": "SKIP", "reason": "<brief reason>"}},
#     {{"operation": "DELETE", "target_id": "E0", "reason": "<brief reason>"}}
# ]
# ```

# Now analyze the new experiences and provide your operation plan:
# """

PRUNE_SKILL_TEMPLATE = """
You are an expert curator for a hyperedge-extraction experience pool. Your job is to PRUNE the current pool by merging near-duplicates and deleting low-quality or misleading entries, while keeping the pool diverse and actionable.

## Micro-skill Types
- RELATION_DISCOVERY
- EXPAND_PARTICIPANTS
- ATTACH_QUALIFIERS
- CROSS_SENTENCE_LINK

Notes:
- The current pool may contain legacy/unknown categories (e.g., GENERAL). Prefer mapping them to one of the four micro-skills when you MERGE, but you may KEEP high-quality legacy entries if they are clearly actionable and constraint-respecting.

## Current Experience Pool
{existing_experiences}

## Goal
Produce an operation plan to improve the pool quality with minimal churn:
1) MERGE overlapping entries into one clearer, more reusable experience.
2) DELETE entries that are redundant, too generic to be useful, violate constraints, or are misleading.
3) KEEP high-quality entries unchanged.

## Quality Checklist (use this to decide MERGE/DELETE/KEEP)

### A. Must be actionable
- TRIGGER must be a concrete semantic/structural condition (not a vague statement like “a verb indicates…”).
- ACTION must prescribe operational steps (anchor → scan → include nodes/qualifiers/links) and should not read like a description.

### B. Must respect extraction constraints
- Must explicitly enforce the **Known nodes** constraint (never invent nodes).
- For EXPAND_PARTICIPANTS: must explicitly say do NOT split into pairwise edges / do NOT fragment.
- For ATTACH_QUALIFIERS: qualifiers are attached ONLY when clearly bound to the same event/state.
- For CROSS_SENTENCE_LINK: must mention a coreference/continuation cue across adjacent sentences and merging into ONE hyperedge.

### C. Must be consistent with its micro-skill
- If pattern != ATTACH_QUALIFIERS, do NOT include QUALIFIER_ACTION.
- If pattern != CROSS_SENTENCE_LINK, do NOT include LINK_ACTION.
- Avoid mixing multiple skills in one entry; choose the dominant skill.

### D. Avoid overfitting & redundancy
- Delete “keyword list” triggers that merely enumerate example words without a structural condition.
- Prefer merging multiple narrow lexical variants (e.g., “written by”, “authored by”, “wrote”) into one trigger describing the shared structure.
- Keep diversity: do not over-merge across different skills.

## Operations You Can Output

1) KEEP: leave an experience unchanged
2) MERGE: merge multiple existing experiences into ONE new experience
3) DELETE: delete an existing experience

## Output Format
Return a JSON array. Only output JSON (no extra text).

```json
[
    {{"operation": "KEEP", "target_id": "E0"}},
    {{
        "operation": "MERGE",
        "pattern": "<SKILL>",
        "trigger": "<merged trigger>",
        "action": "<merged action>",
        "merge_with_ids": ["E1", "E7", "E12"],
        "notes": "<brief reason for merge>"
    }},
    {{"operation": "DELETE", "target_id": "E9", "reason": "<brief reason>"}}
]
```

## Merging Guidelines (very important)
- MERGE only entries with the same SKILL (pattern) unless one is clearly misclassified; if misclassified, treat that as a reason to DELETE the weaker one and keep the stronger.
- The merged trigger should be structural (who/what roles + syntactic/discourse cue), not a list of keywords.
- The merged action should be compact and should include:
    - NODE_ACTION: how to select/expand linked_nodes using Known nodes only
    - QUALIFIER_ACTION: only if pattern=ATTACH_QUALIFIERS
    - LINK_ACTION: only if pattern=CROSS_SENTENCE_LINK

## Deletion Guidelines
Delete an entry if any holds:
- It is fully covered by another higher-quality entry.
- It is too generic to guide decisions (e.g., “a verb indicates a relation instance…”).
- It violates constraints or mixes skills in a confusing way.

Now produce the operation plan.
"""

# REFLECTION_CASE_CRITIQUE_TEMPLATE = """You are an expert in hyperedge extraction. Your task is to analyze a successful extraction case and derive a reusable, pattern-specific insight.

# ## Context
# **Original Text:**
# {text}

# **Target Hyperedge (Ground Truth):**
# - Nodes: {nodes}
# - Edge Type: {type}
# - Description: {description}

# **Successful Reasoning:**
# {success_reasoning}

# **Predicted Edge:**
# {success_edge}

# ## Task

# ### Step 1: Identify the Relation Pattern
# Classify this groundtruth hyperedge into ONE of the following patterns:
# | Pattern | Definition | Key Characteristics |
# |---------|------------|---------------------|
# | STANDALONE_BINARY | Self-contained binary relationship | No time/place/condition dependency; universally true |
# | CONTEXT_BOUND | Relation with contextual dependency | Requires time, location, or condition nodes to be complete |
# | EVENT_FRAME | Multi-participant event | Multiple entities with distinct roles (e.g., buyer, seller, price) |
# | GROUP_SET | Symmetric group relationship | Multiple entities sharing equal membership |
# | GENERAL | Cross-pattern strategy | Insight applicable to multiple patterns |

# ### Step 2: Analyze Success Factors
# Based on the identified pattern, answer the relevant question:
# - **STANDALONE_BINARY**: What signal confirmed this is a context-free, permanent fact?
# - **CONTEXT_BOUND**: What cue indicated the need for time/place/condition nodes?
# - **EVENT_FRAME**: How were participants and their roles identified?
# - **GROUP_SET**: What indicated symmetric membership among entities?

# ### Step 3: Formulate Actionable Insight
# Create an insight with:
# - **TRIGGER**: The specific textual cue that signals this pattern
# - **ACTION**: The extraction action to take when the trigger is detected

# ## Output Format

# Wrap your insight in the following format:
# <Insight>
# PATTERN: [STANDALONE_BINARY | CONTEXT_BOUND | EVENT_FRAME | GROUP_SET | GENERAL]
# TRIGGER: [Specific textual cue or condition]
# ACTION: [Extraction action to take]
# </Insight>

# ## Examples
# <Insight>
# PATTERN: STANDALONE_BINARY
# TRIGGER: When the text uses defining verbs like "is", "was", "are" + noun phrase without temporal qualifiers (e.g., "Beijing is the capital of China")
# ACTION: Extract as a simple binary edge. Do NOT look for additional context nodes since this expresses a permanent, universal fact.
# </Insight>
# <Insight>
# PATTERN: CONTEXT_BOUND
# TRIGGER: When a role/position relationship is accompanied by temporal markers ("from X to Y", "since", "until", "during his tenure as")
# ACTION: Include the time period as a separate node. Form a 3-node hyperedge: [Person, Role/Organization, Time].
# </Insight>
# <Insight>
# PATTERN: EVENT_FRAME
# TRIGGER: When verbs like "acquired", "purchased", "merged with", "sold" appear with monetary amounts or percentage values
# ACTION: Identify all participants: (1) the actor/buyer, (2) the target, (3) the price/value. Create a single hyperedge with all three as nodes, use description to specify roles.
# </Insight>
# <Insight>
# PATTERN: GROUP_SET
# TRIGGER: When entities appear in a coordinated list with conjunctions ("A, B, and C") and share the same predicate (e.g., "co-founded", "collaborated on", "are siblings")
# ACTION: Group all listed entities into a single hyperedge with symmetric membership. Do NOT create pairwise binary edges.
# </Insight>
# <Insight>
# PATTERN: GENERAL
# TRIGGER: When multiple entity mentions appear within the same sentence or adjacent sentences
# ACTION: Check if they participate in the same event/relation before assuming they are independent. Apply the "ANCHOR & EXPAND" strategy.
# </Insight>

# Now analyze the successful case and provide your insight:
# """

# REFLECTION_CASE_CRITIQUE_TEMPLATE = """You are an expert in knowledge graph construction and relation extraction. Your task is to analyze a successful reasoning trajectory and extract abstract, reusable insights.

# ## Context

# **Original Text:**
# {text}

# **Target Hyperedge (Ground Truth):**
# - Nodes: {nodes}
# - Edge Type: {type}
# - Description: {description}

# **Successful Reasoning Trajectory:**
# {success_reasoning}

# **Predicted Edge:**
# {success_edge}

# ## Task

# Analyze WHY this reasoning trajectory successfully extracted the target hyperedge. Focus on:
# 1. What textual patterns or cues helped identify the relationship?
# 2. What inference strategy was used to connect the entities?
# 3. What aspects of the text required special attention?

# ## Output Format

# Provide ONE abstract insight that can be applied to similar future cases. The insight should be:
# - **Generalizable**: Not specific to this particular example
# - **Actionable**: Provides clear guidance for extraction
# - **Concise**: One or two sentences maximum

# Wrap your insight in the following format:
# <Insight>
# TYPE: [Choose ONE: STRUCTURE_CUE | INFERENCE_HINT | ATTENTION_TRIGGER]
# CONTENT: [Your abstract insight here]
# </Insight>

# **Type Definitions:**
# - STRUCTURE_CUE: Patterns in text structure that indicate relationships (e.g., syntactic patterns, discourse markers)
# - INFERENCE_HINT: Logical inference strategies to derive implicit relationships
# - ATTENTION_TRIGGER: Specific words, phrases, or contexts that signal important relationships

# Now analyze the successful reasoning and provide your insight:
# """

# BATCH_EXPERIENCE_UPDATE_TEMPLATE = """You are an expert knowledge manager. Your task is to update an experience pool by intelligently integrating new experiences while maintaining quality and avoiding redundancy.

# ## Relation Pattern Types
# Experiences are categorized by the relation patterns they help identify:
# - **STANDALONE_BINARY**: Insights for recognizing self-contained binary relationships
# - **CONTEXT_BOUND**: Insights for detecting relations requiring time/place/condition nodes
# - **EVENT_FRAME**: Insights for identifying multi-participant events with roles
# - **GROUP_SET**: Insights for recognizing symmetric group relationships
# - **GENERAL**: Cross-pattern strategies applicable to multiple patterns

# ## Current Experience Pool
# {existing_experiences}

# ## New Experiences to Process
# {new_experiences}

# ## Your Task

# For each new experience, decide ONE of the following operations:

# 1. **ADD**: Add the new experience if it provides unique, valuable insight not covered by existing experiences.
# 2. **MERGE**: If the new experience is similar to one or more existing experiences, merge them into a more general, abstract insight. Specify which existing experience IDs to merge with.
# 3. **SKIP**: If the new experience is redundant (already fully covered by existing experiences), skip it.
# 4. **DELETE**: If a new experience makes an existing experience obsolete or overly specific, delete the old one and add the new one.

# ## Guidelines

# - Prefer **generalization**: Merge specific experiences into broader, more reusable insights
# - Avoid **redundancy**: Skip experiences that don't add new information
# - Maintain **pattern diversity**: Ensure coverage across all relation patterns (STANDALONE_BINARY, CONTEXT_BOUND, EVENT_FRAME, GROUP_SET)
# - Prioritize **quality**: A smaller pool of high-quality, abstract experiences is better than many specific ones
# - Preserve **TRIGGER + ACTION structure**: When merging, maintain the trigger-action format

# # ## Output Format

# # Return a JSON array of operations. Each operation should have:

# # ```json
# # [
# #     {{"operation": "ADD", "pattern": "<PATTERN>", "trigger": "<trigger>", "action": "<action>"}},
# #     {{"operation": "MERGE", "pattern": "<PATTERN>", "trigger": "<merged trigger>", "action": "<merged action>", "merge_with_ids": ["E0", "E1"]}},
# #     {{"operation": "SKIP", "reason": "<brief reason>"}},
# #     {{"operation": "DELETE", "target_id": "E0", "reason": "<brief reason>"}}
# # ]
# # ```

# # Now analyze the new experiences and provide your operation plan:
# # """

# EDGE_EXTRACTION_PROMPT = """You are an NLP expert for hyperedge extraction.
# Extract all hyperedges (multi-way relationships) connecting the known nodes from the text. A relationship can be Binary(2 entities) or N-ary (3 or more entities).

# ### CORE STRATEGY: "ANCHOR & EXPAND"
# 1. **Identify the Core**: Start by finding the main Subject-Verb-Object link OR a logical grouping.
# 2. **Check Context**: Before finalizing, scan the immediate context. Does this link depend on a Time, Place, or specific Role? 
# 3. **Absorb**: If context exists, include those nodes to form an N-ary hyperedge. Do NOT leave them orphaned.

# ## Relation Patterns
# ### 1. Standalone Binary
# - Pattern: A self-contained binary relationship between two nodes.
# - Action: Connect the two nodes directly without expansion.
# - Example: linked_nodes=["Beijing", "China"], type="capital_of"
# ### 2. Context-Bound Relations
# - Pattern: A relation that depends on Time, Location, or Specific Conditions.
# - Action: MUST include context nodes (Year, Place, etc.) in linked_nodes if they exist in known_nodes.
# - Example: linked_nodes=["Steve Jobs", "Apple", "2011"], type="ceo_during"
# ### 3. Event Frames & Roles
# - Pattern: An event involving multiple participants.
# - Action: Include ALL participating nodes. Use description to specify roles.
# - Example: linked_nodes=["Microsoft", "Activision", "68.7B USD"], type="acquisition", description="Microsoft acquired Activision for 68.7B USD"
# ### 4. Groups & Sets
# - Pattern: Multiple entities sharing a symmetric relationship (Partners, Co-authors, Siblings etc.).
# - Action: Put all of them into a single linked_nodes list.
# - Example: linked_nodes=["Alice", "Bob", "Charlie"], type="co_authored"

# ## Experiences (Learned Insights)
# The following are reusable insights learned from previous extraction tasks, organized by relation pattern. 
# Each insight has a TRIGGER (when to apply) and an ACTION (what to do).

# {experiences}

# ## Constraints
# - **Strict matching**: Only use names exactly as they appear in the known_nodes list.
# - **Avoid fragmentation**: Do NOT split an N-ary relation into multiple binary edges.

# Known nodes: {known_nodes}

# Text:
# {text}
# """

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
The following are reference patterns learned from previous extraction tasks.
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

"""

# EDGE_EXTRACTION_PROMPT = """You are an expert hypergraph extraction assistant. 
# Extract complex relationships (hyperedges) that involve MULTIPLE entities simultaneously from the given text.

# ## Extraction Strategy

# Follow this step-by-step approach for each relation:

# **Step 1: Identify Core Relations**
# - Look for events, actions, or states that connect entities
# - Identify the primary relationship type (e.g., "founded", "acquired", "located_in")
# - Treat each event/action/state as ONE relation instance; do not split it into multiple pairwise relations.

# **Step 2: Check for Qualifying Arguments**
# - Scan for temporal qualifiers (years, dates, time periods)
# - Look for spatial qualifiers (locations, places)
# - Identify conditional qualifiers (circumstances, conditions)

# ## Example
# text: 
# Microsoft acquired LinkedIn in 2016 for $26.2 billion. LinkedIn's headquarters is located in Sunnyvale, California. Satya Nadella was serving as Microsoft's CEO at that time.

# known_nodes:
# ["Microsoft", "LinkedIn", "2016", "26.2 billion", "Sunnyvale", "California", "Satya Nadella"]

# ** Output: **
# [
#     {{
#         "linked_nodes": ["Microsoft", "LinkedIn", "2016", "26.2 billion"],
#         "type": "acquisition",
#         "description": "Microsoft acquired LinkedIn in 2016 for 26.2 billion dollars",
#     }},
#     {{
#         "linked_nodes": ["LinkedIn", "Sunnyvale", "California"],
#         "type": "headquartered_in",
#         "description": "LinkedIn's headquarters is located in Sunnyvale, California",
#     }},
#     {{
#         "linked_nodes": ["Satya Nadella", "Microsoft", "2016"],
#         "type": "ceo_of",
#         "description": "Satya Nadella was serving as Microsoft's CEO in 2016",
#     }}
# ]

# ## Experiences
# {experiences}

# CRITICAL RULES:
# 1. A hyperedge can connect 2, 3, or more entities (e.g., a meeting with multiple people).
# 2. Identify ALL participants for each relationship.
# 3. ONLY use entities from the provided 'Known nodes' list.
# 4. If an entity is not in the 'Known nodes' list, exclude it from the hyperedge.

# Known nodes: {known_nodes}

# Text:
# {text}

# """