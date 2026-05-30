from pydantic import BaseModel, Field, model_validator

class Edge(BaseModel):
    """超图超边模型"""

    reasoning_trajectory: str = Field(
        # description=(
        #     "Explain WHY this relation holds between the linked nodes, at a semantic level. "
        #     "Avoid dry syntactic parsing or copying exact quotes; focus on the implication chain. "
        #     "Suggested format: 'Context suggests [Situation] -> This implies [Interaction] -> Therefore [Relation]'."
        # ),
        description=(
            "Explain WHY this relationship holds between the linked nodes, at a semantic level. "
            "Avoid dry syntactic parsing or copying exact quotes; focus on the implication chain. "
            "Suggested format: 'TRIGGER: <semantic cue> | NODE_SELECTION: <why these linked nodes form one relation instance> | TYPE: type=<relation label>'. "
            "Prefer mentioning key participants in linked_nodes (especially qualifiers like time/place/amount/count) in NODE_SELECTION."
        ),
        examples=[
            "TRIGGER: a role/position is stated together with an explicit time span | NODE_SELECTION: include Vladimir Mitrofanovich Orlov + Soviet Naval Forces + July 1931 + July 1937 because the position is defined as time-bounded and the dates are essential qualifiers | TYPE: type=command_position"
            # "The text mentions Musk created SpaceX. 'Created' in a business context implies he is the founder. -> Relation: founded"
        ]
    )
    linked_nodes: list[str] = Field(
        ...,
        min_length=2,
        description=(
            "Participants of this hyperedge as node names (must exactly match `Node.name` elsewhere in the output). "
            "Order has no semantics. Do not repeat the same node name."
        ),
        examples=[["Elon Musk", "SpaceX"]],
    )
    type: str = Field(
        ...,
        description=(
            "Relation/predicate label for this hyperedge (e.g., 'founded', 'located_in'). "
            "Field name is kept as `type` for compatibility."
        ),
        examples=["founded"],
    )
    description: str = Field(
        default="",
        description=(
            "Natural-language summary of this relation instance. "
            "Prefer mentioning all entities in `linked_nodes`, but do not paste raw text spans verbatim."
        ),
    )

    @model_validator(mode="after")
    def _validate_and_normalize_linked_nodes(self):
        nodes = [n.strip() for n in self.linked_nodes]
        if len(nodes) < 2:
            raise ValueError("linked_nodes must contain at least 2 node names")
        if any(not n for n in nodes):
            raise ValueError("linked_nodes cannot contain empty node names")
        if len(set(nodes)) != len(nodes):
            raise ValueError("linked_nodes cannot contain duplicate node names")
        self.linked_nodes = nodes
        return self

class EdgeList(BaseModel):
    edges: list[Edge] = Field(..., description="List of extracted hyperedges")