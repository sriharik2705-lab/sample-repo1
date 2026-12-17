import os
import json
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_groq import ChatGroq


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. "
        "Please add it to your .env file."
    )


# Paths
DOCUMENT_DIR = Path("data/documents")
CHROMA_DIR = "chroma_db"

EVALUATION_DATASET = "evaluation_dataset.json"


# Chroma collection
COLLECTION_NAME = "rag_ragas_collection"


# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Groq model
GROQ_MODEL = "openai/gpt-oss-20b"


# Retrieval
TOP_K = 3


# ============================================================
# 1. LOAD DOCUMENTS
# ============================================================

def load_documents() -> List[Document]:

    documents = []

    print("\nLoading documents...")

    for file_path in DOCUMENT_DIR.glob("*.txt"):

        print(f"Loading: {file_path}")

        text = file_path.read_text(
            encoding="utf-8"
        )

        document = Document(
            page_content=text,
            metadata={
                "source": str(file_path),
                "file_name": file_path.name
            }
        )

        documents.append(document)

    print(
        f"Loaded {len(documents)} document(s)."
    )

    return documents


# ============================================================
# 2. CHUNK DOCUMENTS
# ============================================================

def split_documents(
    documents: List[Document]
) -> List[Document]:

    print("\nSplitting documents...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(
        documents
    )

    print(
        f"Created {len(chunks)} chunks."
    )

    for i, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = i

    return chunks


# ============================================================
# 3. CREATE EMBEDDING MODEL
# ============================================================

def create_embeddings():

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return embeddings


# ============================================================
# 4. CREATE CHROMA VECTOR STORE
# ============================================================

def create_vector_store(
    chunks: List[Document],
    embeddings
):

    print("\nCreating Chroma vector store...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    print("Chroma vector store created.")

    return vector_store


# ============================================================
# 5. CREATE RETRIEVER
# ============================================================

def create_retriever(vector_store):

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": TOP_K
        }
    )

    return retriever


# ============================================================
# 6. CREATE GROQ LLM
# ============================================================

def create_llm():

    print("\nCreating Groq LLM...")

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=1024,
        api_key=GROQ_API_KEY
    )

    return llm


# ============================================================
# 7. RAG PROMPT
# ============================================================

RAG_PROMPT = ChatPromptTemplate.from_template(
    """
You are a helpful RAG assistant.

Answer the question using ONLY the provided context.

If the answer cannot be found in the context,
say that the information is not available.

Do not invent information.

Context:
{context}

Question:
{question}

Answer:
"""
)


# ============================================================
# 8. FORMAT CONTEXT
# ============================================================

def format_context(
    documents: List[Document]
) -> str:

    return "\n\n".join(
        document.page_content
        for document in documents
    )


# ============================================================
# 9. RUN RAG FOR ONE QUESTION
# ============================================================

def run_rag(
    question: str,
    retriever,
    llm
):

    # Retrieve documents
    documents = retriever.invoke(
        question
    )

    # Format retrieved context
    context = format_context(
        documents
    )

    # Create prompt
    prompt = RAG_PROMPT.format(
        context=context,
        question=question
    )

    # Generate answer
    response = llm.invoke(
        prompt
    )

    answer = response.content

    return {
        "question": question,
        "answer": answer,
        "contexts": [
            document.page_content
            for document in documents
        ],
        "documents": documents
    }


# ============================================================
# 10. LOAD EVALUATION DATASET
# ============================================================

def load_evaluation_dataset():

    print(
        "\nLoading evaluation dataset..."
    )

    with open(
        EVALUATION_DATASET,
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    print(
        f"Loaded {len(dataset)} evaluation questions."
    )

    return dataset


# ============================================================
# 11. RUN RAG ON ENTIRE DATASET
# ============================================================

def generate_rag_results(
    evaluation_dataset,
    retriever,
    llm
):

    results = []

    print("\n")
    print("=" * 70)
    print("RUNNING RAG")
    print("=" * 70)

    for index, item in enumerate(
        evaluation_dataset,
        start=1
    ):

        question = item["question"]

        ground_truth = item["ground_truth"]

        print(
            f"\nQuestion {index}: {question}"
        )

        result = run_rag(
            question=question,
            retriever=retriever,
            llm=llm
        )

        result["ground_truth"] = ground_truth

        results.append(result)

        print(
            f"Answer: {result['answer']}"
        )

        print(
            f"Retrieved chunks: "
            f"{len(result['contexts'])}"
        )

    return results


# ============================================================
# 12. PREPARE DATA FOR RAGAS
# ============================================================

def prepare_ragas_dataset(
    rag_results
):

    data = {
        "user_input": [],
        "retrieved_contexts": [],
        "response": [],
        "reference": []
    }

    for result in rag_results:

        data["user_input"].append(
            result["question"]
        )

        data["retrieved_contexts"].append(
            result["contexts"]
        )

        data["response"].append(
            result["answer"]
        )

        data["reference"].append(
            result["ground_truth"]
        )

    return data


# ============================================================
# 13. RAGAS EVALUATION
# ============================================================

def run_ragas_evaluation(
    ragas_dataset
):

    print("\n")
    print("=" * 70)
    print("RUNNING RAGAS EVALUATION")
    print("=" * 70)

    # RAGAS imports
    from ragas import evaluate

    from ragas.metrics import (
        Faithfulness,
        ContextPrecision,
        ContextRecall,
        AnswerRelevancy
    )

    from datasets import Dataset

    # Create Hugging Face Dataset
    dataset = Dataset.from_dict(
        ragas_dataset
    )

    # Create metrics
    metrics = [
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        AnswerRelevancy()
    ]

    # Run evaluation
    result = evaluate(
        dataset=dataset,
        metrics=metrics
    )

    return result


# ============================================================
# 14. PRINT RAGAS RESULTS
# ============================================================

def print_ragas_results(result):

    print("\n")
    print("=" * 70)
    print("RAGAS RESULTS")
    print("=" * 70)

    print(result)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

def save_results(
    rag_results,
    ragas_result
):

    output = {
        "rag_results": []
    }

    for result in rag_results:

        output["rag_results"].append(
            {
                "question":
                    result["question"],

                "ground_truth":
                    result["ground_truth"],

                "generated_answer":
                    result["answer"],

                "retrieved_contexts":
                    result["contexts"]
            }
        )

    # Convert RAGAS result to dictionary
    try:

        output["ragas_results"] = (
            ragas_result.to_pandas()
            .to_dict(orient="records")
        )

    except Exception:

        output["ragas_results"] = str(
            ragas_result
        )

    with open(
        "ragas_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(
        "\nResults saved to ragas_results.json"
    )


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("RAG + RAGAS EVALUATION")
    print("=" * 70)

    # ------------------------------------------
    # Load documents
    # ------------------------------------------

    documents = load_documents()

    if not documents:

        raise ValueError(
            "No documents found in data/documents/"
        )

    # ------------------------------------------
    # Chunk documents
    # ------------------------------------------

    chunks = split_documents(
        documents
    )

    # ------------------------------------------
    # Embeddings
    # ------------------------------------------

    embeddings = create_embeddings()

    # ------------------------------------------
    # Chroma
    # ------------------------------------------

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    # ------------------------------------------
    # Retriever
    # ------------------------------------------

    retriever = create_retriever(
        vector_store
    )

    # ------------------------------------------
    # Groq
    # ------------------------------------------

    llm = create_llm()

    # ------------------------------------------
    # Evaluation dataset
    # ------------------------------------------

    evaluation_dataset = (
        load_evaluation_dataset()
    )

    # ------------------------------------------
    # Run RAG
    # ------------------------------------------

    rag_results = generate_rag_results(
        evaluation_dataset,
        retriever,
        llm
    )

    # ------------------------------------------
    # Prepare RAGAS dataset
    # ------------------------------------------

    ragas_dataset = prepare_ragas_dataset(
        rag_results
    )

    # ------------------------------------------
    # Run RAGAS
    # ------------------------------------------

    ragas_result = run_ragas_evaluation(
        ragas_dataset
    )

    # ------------------------------------------
    # Print results
    # ------------------------------------------

    print_ragas_results(
        ragas_result
    )

    # ------------------------------------------
    # Save results
    # ------------------------------------------

    save_results(
        rag_results,
        ragas_result
    )

    print("\n")
    print("=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()