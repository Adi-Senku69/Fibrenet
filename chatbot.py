import streamlit as st
import time


def main():
    st.set_page_config(page_title="Chatbot", layout="wide")

    st.title("Chatbot")

    # Sidebar for additional options
    with st.sidebar:
        st.header("Settings")
        uploaded_files = st.file_uploader(
            "Upload files for reference.", accept_multiple_files=True
        )

    # Chat area
    st.subheader("Upload files or ask a question to get started!")
    chat_container = st.container()

    # Store messages in session state
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Display chat history
    with chat_container:
        for message in st.session_state["messages"]:
            role, text = message
            with st.chat_message(role):
                st.markdown(text)

    # User input
    user_input = st.chat_input("Ask me anything!")
    if user_input:
        # Display user message
        st.session_state["messages"].append(("user", user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        # Placeholder for chatbot response (replace with actual model call)
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            time.sleep(1)  # Simulate processing time
            bot_response = "This is a sample response related to electrospinning."
            response_placeholder.markdown(bot_response)

        st.session_state["messages"].append(("assistant", bot_response))


if __name__ == "__main__":
    main()
