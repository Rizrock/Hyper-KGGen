from pydantic import BaseModel, Field, create_model
from typing import List

class Mention(BaseModel):
    name: str = Field(..., description="The name of the mention")
    type: str = Field(..., description="The type of the mention")
    description: str = Field(..., description="The description of the mention")

class Sentence_Mention(Mention):
    sent_id: int = Field(..., description="The id number of the sentence which contains the mention")


class ChunkStorage(BaseModel):
    """Chunk storage schema for provenance / indexing."""

    id: str = Field(
        ...,
        description="Chunk id (hashed from chunk content).",
    )
    content: str = Field(
        ...,
        description="Original chunk content.",
    )

class Node(BaseModel):
    name: str = Field(..., description="Node name")
    type: str = Field(default="entity", description="Node type. For example: entity, concept, etc.")
    description: str = Field(default="", description="Description of the node.")
    source_ids: List[str] = Field(
        default_factory=list,
        description="List of source chunk ids (hashed from chunk content) where the node is found, DO NOT extract during LLM generation.",
    )


class Edge(BaseModel):
    reasoning_trajectory: str = Field(
        description=(
            "The logical inference path showing HOW the relationship was derived. "
            "Do NOT provide dry syntactic analysis or exact quotes. "
            "Instead, explain the semantic implications. "
            "Recommended Format: 'Context suggests [Situation] -> This implies [Interaction] -> Therefore [Relation]'. "
            "Focus on the meaning: why does X relate to Y in this specific way?"
        ),
        examples=[
            "The text mentions Musk created SpaceX. 'Created' in a business context implies he is the founder. -> Relation: founded"
        ]
    )
    linked_nodes: list[str] = Field(..., description="List of node names connected by this hyperedge")
    type: str = Field(default="related_to", description="Edge type.")
    description: str = Field(default="", description="Description of the edge. Must include all entities in linked_nodes, but DO NOT use the raw text directly.")
    source_ids: List[str] = Field(
        default_factory=list,
        description="List of source chunk ids (hashed from chunk content) where the edge is found",
    )


class ExtractedEdge(BaseModel):
    """LLM structured output schema for edge extraction (no provenance fields)."""

    reasoning_trajectory: str = Field(
        description=(
            "The logical inference path showing HOW the relationship was derived. "
            "Do NOT provide dry syntactic analysis or exact quotes. "
            "Instead, explain the semantic implications. "
            "Recommended Format: 'Context suggests [Situation] -> This implies [Interaction] -> Therefore [Relation]'. "
            "Focus on the meaning: why does X relate to Y in this specific way?"
        ),
        examples=[
            "The text mentions Musk created SpaceX. 'Created' in a business context implies he is the founder. -> Relation: founded"
        ],
    )
    linked_nodes: list[str] = Field(..., description="List of node names connected by this hyperedge")
    type: str = Field(default="related_to", description="Edge type.")
    description: str = Field(
        default="",
        description=(
            "Description of the edge. Must include all entities in linked_nodes, "
            "but DO NOT use the raw text directly."
        ),
    )

class HypergraphSchema(BaseModel):
    nodes: List[Node] = Field(default_factory=list, description="Hypergraph nodes/entities")
    edges: List[Edge] = Field(default_factory=list, description="Hyperedges connecting multiple entities")

def create_hypergraph_schemas(
    node_schema: BaseModel = Node,
    edge_schema: BaseModel = Edge,
):
    MentionList = create_model(
        "MentionList",
        mentions=(list[Mention], Field(default_factory=list, description="List of extracted mentions")),
    )

    Sentence_MentionList = create_model(
        "Sentence_MentionList",
        mentions=(list[Sentence_Mention], Field(default_factory=list, description="List of extracted mentions")),
    )

    NodeList = create_model(
        "NodeList",
        nodes=(list[node_schema], Field(default_factory=list, description="List of extracted nodes")),
    )

    EdgeList = create_model(
        "EdgeList",
        edges=(list[edge_schema], Field(default_factory=list, description="List of extracted hyperedges")),
    )

    return MentionList, Sentence_MentionList, NodeList, EdgeList