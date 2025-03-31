import streamlit as st
from langgraph_sdk import get_sync_client, get_client


class ChatBot:
    def __init__(self, client):
        self.client = client
        self.thread = self.client.threads.create()
        self.output = None

    def reply_to_user(self, user_input):
        print(self.output)
        self.output = self.client.runs.wait(self.thread['thread_id'], "nano-ai", input={'prompt': [user_input], 'max_analysts': 3, 'topic': [user_input], 'messages': [("human", user_input)]}, multitask_strategy="interrupt")
        # while self.output is None:
        #     self.output = self.client.runs.join(self.thread['thread_id'], run['thread_id'])

        print(self.output)


    def view(self):
        to_display = self.output['to_display']
        self.output = None
        return to_display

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

    if "client" not in st.session_state:
        st.session_state["client"] = get_sync_client(url="http://localhost:8123")
        obj = ChatBot(st.session_state["client"])
        st.session_state["obj"] = obj

    obj = st.session_state["obj"]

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
            with st.spinner("Waiting for a response..."):
                obj.reply_to_user(user_input)
                bot_response = obj.view()
            response_placeholder.markdown(bot_response)

        st.session_state["messages"].append(("assistant", bot_response))


if __name__ == "__main__":
    main()
