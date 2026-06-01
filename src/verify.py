import os
import logging
import json
import numpy as np
from typing import List, Dict, Any, Tuple, Set, Literal
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv, find_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from scipy.optimize import linear_sum_assignment

from utils import SimpleCache

load_dotenv(find_dotenv())

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingModelWrapper:
    """Unified wrapper for different embedding models (local SentenceTransformer or API-based)."""
    
    def __init__(
        self, 
        embedding_type: Literal["local", "api"] = "api",
        local_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        api_model_name: str = "text-embedding-3-small"
    ):
        """
        Initialize embedding model wrapper.
        
        Args:
            embedding_type: 'local' for SentenceTransformer, 'api' for OpenAI API
            local_model_name: Model name for SentenceTransformer (default: all-MiniLM-L6-v2)
            api_model_name: Model name for OpenAI API (default: text-embedding-3-small)
        """
        self.embedding_type = embedding_type
        
        if embedding_type == "local":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required when embedding_type='local'. "
                    "Install it with `uv add sentence-transformers` or use "
                    "`--embedding_type api`."
                ) from exc

            logger.info(f"Loading local embedding model: {local_model_name}")
            self._model = SentenceTransformer(local_model_name)
        elif embedding_type == "api":
            logger.info(f"Using API embedding model: {api_model_name}")
            self._model = OpenAIEmbeddings(
                model=api_model_name,
                base_url=os.getenv("OPENAI_BASE_URL")
            )
        else:
            raise ValueError(f"embedding_type must be 'local' or 'api', got {embedding_type}")
    
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query text."""
        if self.embedding_type == "local":
            return self._model.encode([text])[0]
        else:
            return np.array(self._model.embed_query(text))
    
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed multiple documents."""
        if self.embedding_type == "local":
            return self._model.encode(texts)
        else:
            return np.array(self._model.embed_documents(texts))


class KnowledgeGraphEvaluator:
    def __init__(
        self,
        similarity_threshold: float = 0.75,
        cache_size: int = 1000,
        verify_only_semantic: bool = True,
        embedding_type: Literal["local", "api"] = "api"
    ):
        """
        Initialize the evaluator.
        
        Args:
            similarity_threshold: Threshold for semantic similarity matching (0-1)
            cache_size: Cache size for performance optimization
            verify_only_semantic: Whether to use only semantic matching
            embedding_type: 'local' for SentenceTransformer, 'api' for OpenAI API
        """
        if not (0 <= similarity_threshold <= 1):
            raise ValueError(
                f"Similarity threshold must be between 0 and 1, got {similarity_threshold}"
            )

        self.similarity_threshold = similarity_threshold
        self.verify_only_semantic = verify_only_semantic
        self.embedding_type = embedding_type

        # Initialize performance optimization tools
        self.cache = SimpleCache(max_size=cache_size)

        # Initialize LLM (reserved for future use)
        self.llm = ChatOpenAI(
            model_name="gpt-4o-mini", 
            temperature=0.5, 
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        
        # Initialize embedding model with unified wrapper
        self.embedding_model = EmbeddingModelWrapper(embedding_type=embedding_type)
        
        logger.info(
            f"Evaluator initialized with similarity_threshold={similarity_threshold}, "
            f"cache_size={cache_size}, embedding_type={embedding_type}"
        )

    def clear_cache(self) -> None:
        """Clear the internal cache."""
        self.cache.clear()
        logger.info("Cache cleared")

    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {"cache_size": self.cache.size(), "max_cache_size": self.cache.max_size}

    def is_entity_match(self, entity1: str, entity2: str, use_semantic: bool = False) -> bool:
        """Check if two entity names match.
        
        Args:
            entity1: First entity name
            entity2: Second entity name
            use_semantic: Whether to use semantic similarity matching
        """
        if not entity1 or not entity2:
            return False

        # Rule-based matching for exact/substring matches
        entity1_clean = entity1.lower().strip()
        entity2_clean = entity2.lower().strip()

        exact_match = (
            entity1_clean == entity2_clean
            or entity1_clean in entity2_clean
            or entity2_clean in entity1_clean
        )
        
        if exact_match:
            return True
            
        # Semantic matching if requested and exact match fails
        if use_semantic:
            return self.check_semantic_similarity(entity1, [entity2]) > 0
            
        return False

    def is_entity_match_by_description(self, gold_entity, extracted_entity_name: str) -> bool:
        """Check if extracted entity matches gold entity using description-based semantic matching.
        
        Args:
            gold_entity: Gold standard entity object with name and description
            extracted_entity_name: Name of extracted entity
        """
        if not gold_entity or not extracted_entity_name:
            return False
            
        # First try name matching (both exact and semantic)
        if self.is_entity_match(gold_entity.name, extracted_entity_name, use_semantic=True):
            return True
            
        # If name doesn't match, try description-based matching
        if hasattr(gold_entity, 'description') and gold_entity.description:
            # Create a search context combining entity name and description
            entity_context = f"{gold_entity.name}: {gold_entity.description}"
            return self.check_semantic_similarity(entity_context, [extracted_entity_name]) > 0
            
        return False

    def check_semantic_similarity(
        self, target_text: str, candidate_texts: List[str]
    ) -> bool:
        """Check semantic similarity using global embedding model."""
        if not target_text or not candidate_texts or not self.embedding_model:
            return False

        try:
            target_embedding = np.array(self.embedding_model.embed_query(target_text)).reshape(1, -1)
            candidate_embeddings = np.array(self.embedding_model.embed_documents(candidate_texts))

            similarities = cosine_similarity(target_embedding, candidate_embeddings)[0]
            return np.max(similarities) >= self.similarity_threshold

        except Exception as e:
            logger.warning(f"Semantic similarity calculation failed: {e}")
            return False

    def check_semantic_similarities(
        self, target_texts: List[str], candidate_texts: List[str]
    ) -> List[bool]:
        """Check semantic similarities for multiple target texts using global embedding model."""
        if not target_texts or not candidate_texts or not self.embedding_model:
            return [False] * len(target_texts)

        try:
            target_embeddings = np.array(self.embedding_model.embed_documents(target_texts))
            candidate_embeddings = np.array(self.embedding_model.embed_documents(candidate_texts))

            similarities = cosine_similarity(target_embeddings, candidate_embeddings)
            max_similarities = np.max(similarities, axis=1)
            return (max_similarities >= self.similarity_threshold).tolist()

        except Exception as e:
            logger.warning(f"Semantic similarity calculation failed: {e}")
            return [False] * len(target_texts)

    def verify_func(self, sample: Dict, gold_knowledge: List[Dict], llm_as_judger: bool = False) -> float:
        if not gold_knowledge:
            return 0.0
        
        pred_knowledge = sample["predicted_edges"]
        
        if not pred_knowledge:
            return 0.0
        
        from collections import defaultdict

        if self.verify_only_semantic:
            gold_relation_descriptions = []
            for gold_rel in gold_knowledge:
                gold_relation_descriptions.append(
                    gold_rel.get("description", "").strip()
                    or f"{gold_rel.get('nodes', '')} {gold_rel.get('type', '')}"
                )
            pred_relation_descriptions = []
            for pred_rel in pred_knowledge:
                pred_relation_descriptions.append(
                    pred_rel.get("description", "").strip()
                    or f"{pred_rel.get('nodes', '')} {pred_rel.get('type', '')}"
                )

            try:
                pred_embeddings = np.array(self.embedding_model.embed_documents(
                    pred_relation_descriptions
                ))
                gold_embeddings = np.array(self.embedding_model.embed_documents(
                    gold_relation_descriptions
                ))
                
                similarity_matrix = cosine_similarity(pred_embeddings, gold_embeddings)
                
            except Exception as e:
                logger.error(f"Failed to compute embeddings for semantic matching: {e}")
                return 0.0
            
            true_positives = 0
            used_gold_indices = set()
            match_info_list = []
            
            row_ind, col_ind = linear_sum_assignment(similarity_matrix, maximize=True)

            matched_scores = similarity_matrix[row_ind, col_ind]
            valid_mask = matched_scores >= self.similarity_threshold
            true_positives = int(valid_mask.sum())

            match_info_list = []
            for i, (pred_idx, gold_idx) in enumerate(zip(row_ind, col_ind)):
                match_info_list.append({
                    'pred_idx': int(pred_idx),
                    'pred_text': pred_relation_descriptions[pred_idx],
                    'best_gold_idx': int(gold_idx),
                    'best_gold_text': gold_relation_descriptions[gold_idx],
                    'similarity': float(matched_scores[i]),
                    'matched': bool(valid_mask[i])
                })

            used_gold_indices = set(col_ind[valid_mask])
            unmatched_gold = set(range(len(gold_knowledge))) - used_gold_indices

            match_details = {
                "matched_info": match_info_list,
                "unmatched_info": [
                    {
                        "idx": gold_idx, 
                        "text": gold_relation_descriptions[gold_idx]
                    } 
                    for gold_idx in sorted(unmatched_gold)
                ],
                "threshold": self.similarity_threshold, 
            }

            num_predictions = len(pred_knowledge)
            num_gold = len(gold_knowledge)
            
            precision = true_positives / num_predictions if num_predictions > 0 else 0.0
            recall = true_positives / num_gold if num_gold > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            logger.debug(
                f"[SEMANTIC] TP: {true_positives}, Pred: {num_predictions}, "
                f"Gold: {num_gold}, P: {precision:.3f}, R: {recall:.3f}, F1: {f1:.3f}"
            )
            print(f"[SEMANTIC] precision: {precision:.3f}, recall: {recall:.3f}, f1: {f1:.3f}")
            
            sample["match_details"] = match_details
            sample["precision"] = float(precision)
            sample["recall"] = float(recall)
            sample["f1"] = float(f1)
            sample["tp"] = true_positives
            sample["fp"] = num_predictions - true_positives
            sample["fn"] = num_gold - true_positives
            
            return {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tp": true_positives,
                "fp": num_predictions - true_positives,
                "fn": num_gold - true_positives,
                "match_details": match_details,
            }
            
        else:
            raise NotImplementedError("only semantic matching is supported now")
