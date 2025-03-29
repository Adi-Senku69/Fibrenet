from prompts_llm import *
from states_ds import *
from langchain_community.tools import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.document_loaders import WikipediaLoader
from langgraph.graph import END, StateGraph, START
import qdrant_db_llm

tavily_search = TavilySearchResults(max_results=3)

def get_last_human_message(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content

def search_web_bot(state: ChatbotInput):
    """Retrieve docs from web search"""

    structured_llm = llm.with_structured_output(SearchQuery)
    runnable_structured = search_all_prompt | structured_llm
    search_query = runnable_structured.invoke({'messages': state['messages'], 'prompt': state['prompt']})

    search_docs = tavily_search.invoke(search_query.search_query)

    formatted_search_docs = "\n\n--\n\n".join([
        f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
        for doc in search_docs
    ])
    return {'context': [formatted_search_docs]}


def search_wikipedia_bot(state: ChatbotInput):
    """Node to retrieve docs from wikipedia"""
    structured_llm = llm.with_structured_output(SearchQuery)
    runnable_structured = search_all_prompt | structured_llm
    search_query = runnable_structured.invoke({'messages': state['messages'], 'prompt': state['prompt']})

    search_docs = WikipediaLoader(search_query.search_query, load_max_docs=2).load()
    formatted_search_docs = "\n\n--\n\n".join([
        f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content}\n</Document>'
        for doc in search_docs
    ])

    return {'context': [formatted_search_docs]}

def retrieve_context(state: ChatbotInput):
    qdrant_db_llm.update_retriever()
    retriever = qdrant_db_llm.get_retriever()
    last_human_message = state['topic']
    llm_structured = llm.with_structured_output(RetrieveQuery)
    runnable_query_structured = retrieve_query_prompt | llm_structured
    result = runnable_query_structured.invoke({'prompt': last_human_message})
    query = result.retrieve_query
    docs = retriever.invoke(query)
    context = ""
    subject_written = False
    for doc in docs:
        content = doc.metadata["subject"]
        if content and not subject_written:
            context = context + " " + content
            subject_written = True
        content = doc.page_content
        if content:
            context = context + " " + content

    state['context'] = [context]
    return state

def generate(state: ChatbotInput):
    last_human_message = state['prompt']
    runnable = generate_prompt | llm
    result = runnable.invoke({'history': state['messages'], 'context': state['context'], 'input': last_human_message})
    state['output'] = result.content
    return state

builder_chat = StateGraph(ChatbotInput, output=ChatbotOutput)

# Creating Nodes
builder_chat.add_node("retriever", retrieve_context)
builder_chat.add_node("search web", search_web_bot)
builder_chat.add_node("search wikipedia", search_wikipedia_bot)
builder_chat.add_node("answer", generate)

# Creating Edges
builder_chat.add_edge(START, "retriever")
builder_chat.add_edge(START, "search web")
builder_chat.add_edge(START, "search wikipedia")
builder_chat.add_edge(["retriever", "search web", "search wikipedia"], "answer")
builder_chat.add_edge("answer", END)


graph_chatbot = builder_chat.compile()