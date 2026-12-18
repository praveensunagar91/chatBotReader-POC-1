import streamlit as st
from rag_pipeline import load_gemini_modals,load_pdf,load_text_splitter,load_embeddings,load_prompt_rag_chain,format_doc,contextual_question
import tempfile
import os
from langchain_core.messages import HumanMessage,AIMessage

st.set_page_config(
    page_title="PDF CHATBOT READER",
    layout="centered",
    page_icon="📚"
)

st.title("📚 PDF Question Answering Chatbot")

st.write("upload PDF and ask questions based on content")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:
    with st.spinner("Processing PDF..."):
        #initialize the modals
        llm,embedings = load_gemini_modals()

        #save uploadedFile temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            prefix=".pdf"
        ) as temp_file :
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:

            #load documents
            loaded_doc = load_pdf(temp_path)

            #load text_splitter
            loaded_text_chunks = load_text_splitter(loaded_doc)

            #load embeddings
            loaded_embeddings = load_embeddings(loaded_text_chunks,embedings)

            #load retrivers
            loaded_retrivers = loaded_embeddings.as_retriever(
                search_type = "similarity",
                search_kwargs = {"k":3}
            )

            #loaad rag_chain
            loaded_rag =load_prompt_rag_chain(llm)

        finally:
            os.path.exists(temp_path)
            os.remove(temp_path)


#take the question
question = st.chat_input("Ask a question about your PDF...")

if question:


    with st.chat_message("user"):
        st.markdown(question)

    #load the question and retrive the docs

    with st.spinner("Searching Pdf"):

        standalone_question = contextual_question(question,st.session_state.chat_history,llm)

        related_docs = loaded_retrivers.invoke(standalone_question)

        #format the recived docs

        context = format_doc(related_docs)

        recived_answer = loaded_rag.invoke({
        "context" : context,
        "question" : question,
        "chat_history":st.session_state.chat_history
        })

    #display AI answer
    with st.chat_message("assistent"):
        st.markdown(recived_answer)


    #load the messages in chat_history

    st.session_state.chat_history.append(HumanMessage(content=question))

    st.session_state.chat_history.append(AIMessage(content=recived_answer))




