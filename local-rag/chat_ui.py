
import streamlit as st
from rag import ask_question

st.set_page_config(
    page_title="My Local RAG Assistant",
    page_icon="🤖"
)

st.title("🤖 My Local RAG Assistant")
st.caption("Ask questions about your uploaded documents.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask something about your documents..."):

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            try:
                answer = ask_question(prompt)
            except Exception as e:
                answer = f"An error occurred: {e}"

        st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
