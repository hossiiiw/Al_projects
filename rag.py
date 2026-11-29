from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib
import dotenv
import os
from openai import OpenAI

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)


vector_store = Chroma(
    collection_name="medical",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"}
)

dotenv.load_dotenv()
llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


def chat(query, context):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY
    the provided source documents below.

    Rules you must follow:
    1. Base your answer ONLY on the provided sources — do not use outside knowledge
    2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
    this question."
    3. Cite sources using [Source N] notation whenever you use information from them
    4. If sources contradict each other, mention the contradiction
    5. Be concise — answer in 3-5 sentences unless the question requires more detail
    6. Never speculate or make assumptions beyond what the sources say

    Sources:
    {context}'''

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]

    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        messages=messages
    )

    return response.choices[0].message.content


def read_pdf_file(file_name):
    reader = PdfReader(file_name)

    docs = []

    for index, page in enumerate(reader.pages):

        doc = Document(
            page_content=page.extract_text(),
            metadata={
                "source": file_name,
                "page": index + 1
            }
        )

        docs.append(doc)
    return docs


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def splitter(doc):
    splitters = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=35,
    )

    return splitters.split_documents(doc)


def main():
    docs = read_pdf_file("./symptoms.pdf")
    chunks = splitter(docs)
    ids = generate_id(chunks)
    vector_store.add_documents(chunks, ids=ids)
    all_docs = vector_store.get()
    print(len(all_docs["documents"]))

    while True:
        user_input = input("Enter your question : ").strip().lower()

        if user_input == "q":
            print("Good luck")
            break

        retrieved_chunks = vector_store.similarity_search_with_score(
            user_input, k=3)

        parts = []

        for i, (doc, score) in enumerate(retrieved_chunks):
            parts.append(
                f"source : {i+1} | page : {doc.metadata.get("page", "/")} | cosine similarity : {score: .3f} \n {doc.page_content}"
            )

        context = "\n\n______\n\n".join(parts)

        print(chat(user_input, context))


if __name__ == "__main__":
    main()


# def main():
    # print(len(splitter(docs)))
    # print(splitter(docs)[0])
    # texts = [chunk.page_content for chunk in chunks]
    # vectors = model.embed_documents(texts)
    # print(len(vectors))
    # print(vectors)

    # for index, chunk in enumerate(retrieved_chunks):
    #     print(f"__chunk {index} ___\n")
    #     print(f"__Metadata:  source : {chunk[0].metadata["source"]} ___\n")
    #     print(f"__Metadata:  page : {chunk[0].metadata["page"]} ___\n")
    #     print(f"Content: {chunk[0].page_content} ___\n")
    #     print(f"__score {chunk[1]: .3f} ___\n")
    #     print(f"__id : {chunk[0].id}__")
