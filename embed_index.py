"""
Embedding and Indexing Module
Computes embeddings for chunks and stores in FAISS with metadata.
"""

import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import pickle


def create_embeddings_and_index(
    chunks_data_path: str,
    output_dir: str = "processed",
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32
) -> Dict[str, Any]:
    """
    Generate embeddings for chunks and create FAISS index.
    
    Args:
        chunks_data_path: Path to chunks_data.json
        output_dir: Directory for output files
        model_name: Sentence transformer model name
        batch_size: Batch size for embedding generation
    
    Returns:
        Dictionary with index path and metadata
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Loading chunks from {chunks_data_path}...")
    with open(chunks_data_path, 'r') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Load embedding model
    print(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    embedding_dim = model.get_sentence_embedding_dimension()
    print(f"Embedding dimension: {embedding_dim}")
    
    # Extract texts
    texts = [chunk['text'] for chunk in chunks]
    
    # Generate embeddings in batches
    print("Generating embeddings...")
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = model.encode(batch_texts, show_progress_bar=True, convert_to_numpy=True)
        embeddings.append(batch_embeddings)
        print(f"Processed {min(i+batch_size, len(texts))}/{len(texts)} chunks")
    
    # Concatenate all embeddings
    embeddings_array = np.vstack(embeddings).astype('float32')
    print(f"Generated embeddings shape: {embeddings_array.shape}")
    
    # Create FAISS index
    print("Creating FAISS index...")
    index = faiss.IndexFlatL2(embedding_dim)
    index.add(embeddings_array)
    print(f"Index created with {index.ntotal} vectors")
    
    # Save FAISS index
    index_path = output_path / "faiss_index.bin"
    faiss.write_index(index, str(index_path))
    print(f"Saved FAISS index to {index_path}")
    
    # Save embeddings as backup (optional, for large datasets might skip)
    embeddings_path = output_path / "embeddings.npy"
    np.save(embeddings_path, embeddings_array)
    print(f"Saved embeddings backup to {embeddings_path}")
    
    # Save metadata mapping (chunk_id -> metadata)
    # Also save index_to_chunk_id mapping for FAISS retrieval
    metadata_map = {chunk['chunk_id']: chunk['metadata'] for chunk in chunks}
    index_to_chunk_id = {i: chunk['chunk_id'] for i, chunk in enumerate(chunks)}
    
    metadata_map_path = output_path / "metadata_map.pkl"
    with open(metadata_map_path, 'wb') as f:
        pickle.dump(metadata_map, f)
    print(f"Saved metadata map to {metadata_map_path}")
    
    # Save index to chunk_id mapping
    index_mapping_path = output_path / "index_to_chunk_id.pkl"
    with open(index_mapping_path, 'wb') as f:
        pickle.dump(index_to_chunk_id, f)
    print(f"Saved index mapping to {index_mapping_path}")
    
    # Save chunks data with embeddings reference
    chunks_with_embeddings_path = output_path / "chunks_with_embeddings.json"
    chunks_with_refs = [
        {
            'chunk_id': chunk['chunk_id'],
            'text': chunk['text'],
            'metadata': chunk['metadata'],
            'embedding_idx': i
        }
        for i, chunk in enumerate(chunks)
    ]
    with open(chunks_with_embeddings_path, 'w') as f:
        json.dump(chunks_with_refs, f, indent=2)
    print(f"Saved chunks with embedding references to {chunks_with_embeddings_path}")
    
    return {
        'index_path': str(index_path),
        'embeddings_path': str(embeddings_path),
        'metadata_map_path': str(metadata_map_path),
        'index_mapping_path': str(index_mapping_path),
        'chunks_with_embeddings_path': str(chunks_with_embeddings_path),
        'embedding_dim': embedding_dim,
        'num_vectors': index.ntotal,
        'model_name': model_name
    }


def load_index(index_path: str, metadata_map_path: str) -> tuple:
    """Load FAISS index and metadata map."""
    index = faiss.read_index(index_path)
    with open(metadata_map_path, 'rb') as f:
        metadata_map = pickle.load(f)
    return index, metadata_map


if __name__ == "__main__":
    import sys
    
    chunks_file = sys.argv[1] if len(sys.argv) > 1 else "processed/chunks_data.json"
    model_name = sys.argv[2] if len(sys.argv) > 2 else "all-MiniLM-L6-v2"
    
    result = create_embeddings_and_index(chunks_file, model_name=model_name)
    print(f"\nIndexing complete! Index saved to {result['index_path']}")

