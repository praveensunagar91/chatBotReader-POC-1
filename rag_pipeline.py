from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from dotenv import load_dotenv

load_dotenv()

def load_gemini_modals():

    chat_modal = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    doc_embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return chat_modal,doc_embeddings

def load_pdf(doc):
    docs = PyPDFLoader(doc)
    documents = docs.load()
    return documents

def load_text_splitter(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    splitted_text = text_splitter.split_documents(docs)
    return splitted_text

def load_embeddings(splittd_docs,embedding):
     vector_store = Chroma.from_documents(
         documents=splittd_docs,
         embedding=embedding,
         persist_directory="./chroma_db",
        collection_name="pdf_collection"
    )
     return vector_store

def load_prompt_rag_chain(llm):

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful PDF question answering assistant.

            Answer the question using the provided PDF context
            and relevant conversation history.

            If the answer is not available in the PDF context,
            say that you could not find the answer in the PDF.

            Context:
            {context}
            """
        ),

        MessagesPlaceholder(
            variable_name="chat_history"
        ),

        ("human", "{question}")


    ])

    rag_chain = (
        prompt | llm | StrOutputParser()
    )

    return rag_chain

def format_doc(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def contextual_question(question, chat_history, llm):

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            Given the previous conversation and the latest
            user question, rewrite the latest question into
            a standalone question.

            Do not answer the question.

            If the question is already standalone,
            return it without changing its meaning.
            """
        ),
        MessagesPlaceholder(
            variable_name="chat_history"
        ),
        (
            "human", "{question}"
        )
    ])

    contextual_chain = prompt | llm

    standalone_question = contextual_chain.invoke({
        "chat_history": chat_history,
        "question": question
    })

    content = standalone_question.content

    if isinstance(content, list):
        content = " ".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and "text" in item
        )

    return content.strip()





