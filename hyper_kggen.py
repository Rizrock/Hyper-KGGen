import os
import hashlib
from typing import TypedDict, Dict, List, Optional, Any
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field
from collections import defaultdict
import json

from ontomem.merger import CustomRuleMerger
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .schema import create_hypergraph_schemas, Edge, Node, HypergraphSchema, ExtractedEdge, ChunkStorage
from .prompts import HypergraphPrompts, format_experience

load_dotenv(find_dotenv())

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0

MentionList, Sentence_MentionList, NodeList, ExtractedEdgeList = create_hypergraph_schemas(
    edge_schema=ExtractedEdge
)

NODE_MERGE_RULE = """You are an intelligent data merging assistant.
You will receive a list of objects representing the same Entity.

Your task is to merge them into a SINGLE object exactly matching the schema.

Merge strategy:
1. **name**: Keep the name unchanged. Do NOT invent, paraphrase, normalize, translate, or expand the name.
2. **type**: Keep the most frequent or precise value.
3. **description**: Synthesize a single, comprehensive description containing all unique details from the input descriptions. Write it in the third person. Resolve any contradictions coherently.
"""

EDGE_MERGE_RULE = """You are an intelligent data merging assistant.
You will receive a list of objects representing the same Hyperedge (Relationship/Event).

Your task is to merge them into a SINGLE object exactly matching the schema.

Merge strategy:
1. **linked_nodes**: Keep the list (they should be identical for the same hyperedge key).
2. **type**: Keep the most frequent or precise value.
3. **description**: Synthesize a single, comprehensive description covering the relationship dynamics from all inputs. Write it in the third person.
4. **reasoning_trajectory**: Combine the reasoning trajectories from all inputs, synthesizing the key insights.
"""


def _merge_items_with_keys(merger: CustomRuleMerger, items: list[BaseModel]):
    groups = merger._group_by_key(items)  # type: ignore[attr-defined]
    merged = merger._cross_key_tournament_merge(groups)  # type: ignore[attr-defined]
    return list(zip(groups.keys(), merged))

# ============================================================================
# Agent State
# ============================================================================

class AgentState(TypedDict):
    # Input
    text_chunk_list: List[str]
    chunk_ids: List[str]
    chunk_id_to_text: Dict[str, str]
    chunks: List[ChunkStorage]
    # Stage 1: Mention Extraction
    extracted_mentions: Optional[List[Any]]
    # Stage 2: Hyperedge Extraction
    extracted_relations: Optional[List[Any]]
    hypergraph: Optional[HypergraphSchema]

class KnowledgeHypergraphAgent:
    def __init__(
        self, 
        llm_client: ChatOpenAI,
        prompts: HypergraphPrompts | None = None,
        mention_schema: BaseModel | None = None,
        node_schema: BaseModel | None = None,
        edge_schema: BaseModel | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        threshold: float = 0.8,
        max_concurrency: int = 10,
        max_retries: int = 5,
        experiences: dict | None = None,
    ):
        self.llm_client = llm_client
        prompts = prompts or HypergraphPrompts()
        self.node_schema = node_schema or Node
        self.edge_schema = edge_schema or Edge
        self.max_concurrency = max_concurrency
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = max_retries
        
        # Format and store experiences for injection into prompts
        self.experiences = experiences
        self.formatted_experiences = format_experience(experiences) if experiences else "None"

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " ", ""],
        )

        self.node_merger = CustomRuleMerger(
            key_extractor=lambda x: x.name.lower(),
            llm_client=self.llm_client,
            item_schema=self.node_schema,
            rule=NODE_MERGE_RULE,
        )
        self.edge_merger = CustomRuleMerger(
            key_extractor=lambda x: tuple(sorted(x.linked_nodes)),  # 转换为可哈希的 tuple
            llm_client=self.llm_client,
            item_schema=self.edge_schema,
            rule=EDGE_MERGE_RULE,
        )

        self.mention_extractor = self._build_custom_llm(prompts.extract_node, MentionList)
        
        # Inject experiences into the edge extraction prompt
        edge_prompt_with_exp = prompts.extract_edge.replace(
            "{experiences}", self.formatted_experiences
        ) if "{experiences}" in prompts.extract_edge else prompts.extract_edge
        self.edge_extractor = self._build_custom_llm(edge_prompt_with_exp, ExtractedEdgeList)

        self.graph = self._build_graph()

    async def _ainvoke_with_retry(self, state: AgentState) -> dict:
        """Retry wrapper around langgraph invocation.

        Policy: retry up to `max_retries` times; if still failing, return an empty-but-compatible
        structure so batch pipelines can continue.
        """
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self.graph.ainvoke(state)
            except Exception as e:
                last_err = e
                if attempt >= self.max_retries:
                    break

        # Best-effort empty fallback: keep chunk metadata so downstream can still persist chunks.
        chunks = state.get("chunks") or []
        return {
            "text_chunk_list": state.get("text_chunk_list") or [],
            "chunk_ids": state.get("chunk_ids") or [],
            "chunk_id_to_text": state.get("chunk_id_to_text") or {},
            "chunks": chunks,
            "extracted_mentions": [],
            "extracted_relations": [],
            "hypergraph": HypergraphSchema(nodes=[], edges=[]),
            "error": f"{type(last_err).__name__}: {last_err}" if last_err is not None else "Unknown error",
        }

    def _build_custom_llm(self, prompt: str, schema: BaseModel):
        custom_prompt = ChatPromptTemplate.from_template(prompt)
        return custom_prompt | self.llm_client.with_structured_output(schema)

    def _build_graph(self):
        """构建 LangGraph 图"""
        graph = StateGraph(AgentState)
        
        # 添加节点（绑定 self 的方法）
        graph.add_node("mention_extraction", self.mention_extraction_node)
        graph.add_node("relation_extraction", self.relation_extraction_node)
        graph.add_node("merge", self.merge_node)
        
        # 添加边
        graph.add_edge(START, "mention_extraction")
        graph.add_edge("mention_extraction", "relation_extraction")
        graph.add_edge("relation_extraction", "merge")
        graph.add_edge("merge", END)
        
        return graph.compile()

    async def mention_extraction_node(self, state: AgentState):
        mention_results = await self.mention_extractor.abatch(
            [{"text": chunk} for chunk in state["text_chunk_list"]], 
            config={"max_concurrency": self.max_concurrency}
        )
        return {"extracted_mentions": mention_results}

    async def relation_extraction_node(self, state: AgentState):
        inputs = []
        for chunk, mention_list in zip(state["text_chunk_list"], state["extracted_mentions"]):
            chunk_node_names = [mention.name for mention in mention_list.mentions]
            node_context = "Known Nodes:\n" + "\n".join(chunk_node_names)
            inputs.append({"text": chunk, "known_nodes": node_context})
        
        relation_results = await self.edge_extractor.abatch(
            inputs, 
            config={"max_concurrency": self.max_concurrency}
        )
        return {"extracted_relations": relation_results}

    def _prune_edge(self, hypergraph: HypergraphSchema) -> HypergraphSchema:
        valid_nodes = hypergraph.nodes
        valid_node_keys = {n.name.lower() for n in valid_nodes}

        refined_edges = []
        dropped_count = 0

        for edge in hypergraph.edges:
            participant_keys = [pk.lower() for pk in edge.linked_nodes]

            is_valid = all(pk in valid_node_keys for pk in participant_keys)

            if is_valid and len(participant_keys) > 0:
                refined_edges.append(edge)
            else:
                dropped_count += 1

        if dropped_count > 0:
            print(f"[Info] Pruned {dropped_count} dangling hyperedges to ensure consistency.")

        return HypergraphSchema(nodes=valid_nodes, edges=refined_edges)
    
    def merge_node(self, state: AgentState):
        chunk_ids = state["chunk_ids"]
        extracted_mentions = state["extracted_mentions"] or []
        extracted_relations = state["extracted_relations"] or []

        node_key_sources: dict[str, set[str]] = defaultdict(set)
        edge_key_sources: dict[tuple[str, ...], set[str]] = defaultdict(set)

        all_nodes: list[Node] = []
        all_edges: list[Edge] = []

        for chunk_id, mention_list in zip(chunk_ids, extracted_mentions):
            for mention in mention_list.mentions:
                node_key_sources[mention.name.lower()].add(chunk_id)
                all_nodes.append(
                    Node(
                        name=mention.name,
                        type=mention.type,
                        description=mention.description,
                    )
                )

        for chunk_id, edge_list in zip(chunk_ids, extracted_relations):
            for edge in edge_list.edges:
                normalized_linked_nodes = [n.lower() for n in edge.linked_nodes]
                edge_key_sources[tuple(sorted(normalized_linked_nodes))].add(chunk_id)
                all_edges.append(
                    Edge(
                        reasoning_trajectory=edge.reasoning_trajectory,
                        linked_nodes=normalized_linked_nodes,
                        type=edge.type,
                        description=edge.description,
                    )
                )

        merged_nodes: list[Node] = []
        if all_nodes:
            for key, merged in _merge_items_with_keys(self.node_merger, all_nodes):
                merged.name = str(key)
                merged.source_ids = sorted(node_key_sources.get(str(key), set()))
                merged_nodes.append(merged)

        merged_edges: list[Edge] = []
        if all_edges:
            merged_edges = self.edge_merger.merge(all_edges)
            for e in merged_edges:
                e.linked_nodes = [n.lower() for n in e.linked_nodes]
                merge_key = tuple(sorted(e.linked_nodes))
                e.source_ids = sorted(edge_key_sources.get(merge_key, set()))

        return {
            "hypergraph": self._prune_edge(HypergraphSchema(nodes=merged_nodes, edges=merged_edges))
        }

    async def ainvoke(self, text: str):
        if len(text) <= self.chunk_size:
            chunk_text = [text]
        else:
            chunk_text = self.text_splitter.split_text(text)

        chunk_ids = [
            hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:16]
            for chunk in chunk_text
        ]
        chunk_id_to_text = dict(zip(chunk_ids, chunk_text))
        chunks = [ChunkStorage(id=cid, content=ct) for cid, ct in zip(chunk_ids, chunk_text)]

        state = {
            "text_chunk_list": chunk_text,
            "chunk_ids": chunk_ids,
            "chunk_id_to_text": chunk_id_to_text,
            "chunks": chunks,
            "extracted_mentions": None,
            "extracted_relations": None,
            "hypergraph": None,
        }
        return await self._ainvoke_with_retry(state)
    

if __name__ == "__main__":
    import asyncio
    
    async def run_test():
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            temperature=DEFAULT_TEMPERATURE,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        
        agent = KnowledgeHypergraphAgent(llm_client=llm, max_concurrency=8)
        
        input_file = "xxx"
        if os.path.exists(input_file):
            with open(input_file, "r") as f:
                test_text = f.read()
        else:
            print(f"Warning: File {input_file} not found. Using default text.")
            test_text = """Elon Musk founded SpaceX in 2002. SpaceX is headquartered in Hawthorne, California. The company launched Falcon 1 in 2008. NASA awarded SpaceX a contract for cargo delivery to the International Space Station. Elon Musk is also the CEO of Tesla."""
        
        print("=" * 60)
        print("Testing KnowledgeHypergraphAgent")
        print("=" * 60)
        print(f"Input text length: {len(test_text)} characters")
        print()
        
        result = await agent.ainvoke(test_text)
        
        print("\n" + "=" * 60)
        print("=== Extracted Mentions (per chunk) ===")
        print("=" * 60)
        extracted_mentions = result.get("extracted_mentions")
        if extracted_mentions:
            for i, mention_list in enumerate(extracted_mentions):
                print(f"\n  Chunk {i + 1}:")
                if mention_list.mentions:
                    for m in mention_list.mentions:
                        print(f"    - {m.name} ({m.type}): {m.description}")
                else:
                    print("    No mentions in this chunk")
        else:
            print("  No mentions extracted")
        
        print("\n" + "=" * 60)
        print("=== Extracted Edges (per chunk) ===")
        print("=" * 60)
        extracted_relations = result.get("extracted_relations")
        if extracted_relations:
            for i, edge_list in enumerate(extracted_relations):
                print(f"\n  Chunk {i + 1}:")
                if edge_list.edges:
                    for edge in edge_list.edges:
                        print(f"    - {edge.linked_nodes} [{edge.type}]: {edge.description}")
                else:
                    print("    No edges in this chunk")
        else:
            print("  No edges extracted")
        
        print("\n" + "=" * 60)
        print("=== Final Merged Hypergraph ===")
        print("=" * 60)
        hypergraph = result.get("hypergraph")
        if hypergraph:
            print("\n  Nodes:")
            if hypergraph.nodes:
                for node in hypergraph.nodes:
                    print(f"    - {node.name} ({node.type}): {node.description}")
                    print(f"      source_ids: {node.source_ids}")
            else:
                print("    No nodes")
            
            print("\n  Edges:")
            if hypergraph.edges:
                for edge in hypergraph.edges:
                    print(f"    - {edge.linked_nodes} [{edge.type}]: {edge.description}")
                    print(f"      source_ids: {edge.source_ids}")
            else:
                print("    No edges")
        else:
            print("  No hypergraph generated")
        
        print("\n" + "=" * 60)
        print("=== Chunk ID to Text Mapping ===")
        print("=" * 60)
        chunk_id_to_text = result.get("chunk_id_to_text")
        if chunk_id_to_text:
            for chunk_id, chunk_text in chunk_id_to_text.items():
                print(f"\n  Chunk ID: {chunk_id}")
                print(f"  Text (first 100 chars): {chunk_text[:100]}...")
        else:
            print("  No chunk mapping available")

        chunks = result.get("chunks")
        if chunks:
            print("\n" + "=" * 60)
            print("=== Chunks (Structured) ===")
            print("=" * 60)
            for ch in chunks:
                print(f"\n  Chunk ID: {ch.id}")
                print(f"  Content (first 100 chars): {ch.content[:100]}...")
        
        print("\n" + "=" * 60)
        print("Test completed!")
        print("=" * 60)
        
        return result
    
    asyncio.run(run_test())