######################################## Imports ########################################
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
from google import genai
import os


# # # # # # # # # # # # # # # # # # Load Gemini client # # # # # # # # # # # # # # # # # # 
load_dotenv()

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# # # # # # # # # # # # # # # # # # #  Read PDF # # # # # # # # # # # # # # # # # # # # # # #
reader = PdfReader("documents/Python-program-book.pdf")

# # # # # # # # # # # # # # # # # # #  Extract text # # # # # # # # # # # # # # # # # # 
full_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        full_text += text + "\n"


# # # # # # # # # # # # # # # # # # #  Text Chunking # # # # # # # # # # # # # # # # # # 
chunk_size = 500
overlap = 50

chunks = []

for i in range(0, len(full_text), chunk_size - overlap):

    chunk = full_text[i:i + chunk_size]

    chunks.append(chunk)



    
# # # # # # # # # # # # # # # # # # Embedding # # # # # # # # # # # # # # # # # # 

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert first chunk into embedding
embedding = model.encode(chunks)

# # # # # # # # # # # # # # # # # #  Chroma DB # # # # # # # # # # # # # # # # # # 


# Create ChromaDB client
chroma_client = chromadb.PersistentClient(path="chroma_db")

# Create a collection
collection = chroma_client.get_or_create_collection(
    name="python_knowledge"
)

# Store chunks and embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embedding.tolist()
)

# # # # # # # # # # # # # # # # # # 
def ask_question(query):    
# Convert user query into embedding
    query_embedding = model.encode(query)

# Search ChromaDB
    results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
    )
    print("\n========== RETRIEVED CHUNKS ==========\n")

    for i, document in enumerate(results["documents"][0]):

        print(f"CHUNK {i+1}:")
        print(document)
    
        print("-----------------------------------")

    context = "\n\n".join(results["documents"][0])



    prompt = f"""
    You are a helpful PDF question-answering assistant.

    Instructions:
    - Answer directly without introductory phrases.
    - Do not write phrases like "Based on the provided context".
    - Do not explain what information you retrieved.
    - Use simple and clear English.
    - Answer only using the provided context.
    - If the answer is unavailable in the context, say:
      "I couldn't find the answer in the provided PDF."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = gemini_client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
    )
    return response.text


#################################### Connect LLM with   ####################################
############################################################################################


