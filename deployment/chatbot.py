from prompts_llm import *
from states_ds import *
from langchain_community.tools import TavilySearchResults
from langchain_core.messages import HumanMessage
from langchain_community.document_loaders import WikipediaLoader
from langgraph.graph import END, StateGraph, START
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

tavily_search = TavilySearchResults(max_results=3)
QDRANT_COLLECTION = "pdf-store"
QDRANT_URL = "http://qdrant:6333"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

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
    try:
        retriever = QdrantVectorStore.from_existing_collection(
            collection_name=QDRANT_COLLECTION,
            embedding=embeddings,
            url=QDRANT_URL
        ).as_retriever(search_type="mmr")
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

        return {'context': [context]}
    except:
        return {'context': []}

def generate(state: ChatbotInput):
    last_human_message = state['prompt']
    runnable = generate_prompt | llm
    result = runnable.invoke({'history': state['messages'], 'context': state['context'], 'input': last_human_message})
    state['output'] = result.content
    state['messages'] = [("ai", result.content)]
    return state

def route_ai(state: ChatbotInput):
    prompt = state['prompt']
    route_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        Understand the prompt. If the prompt is generic like 'hi' or something similar then return 'skip'. If the prompt is a question
        then return 'continue'.
        """),
        ("human", "{input}")
    ])
    runnable = route_prompt | llm
    output = runnable.invoke({"input": prompt}).content
    if "skip" in output.lower():
        return "skip"
    else:
        return "continue"

def dummy_node(state: ChatbotInput):
    pass

builder_chat = StateGraph(ChatbotInput, output=ChatbotOutput)

# Creating Nodes
builder_chat.add_node("retriever", retrieve_context)
builder_chat.add_node("search web", search_web_bot)
builder_chat.add_node("search wikipedia", search_wikipedia_bot)
builder_chat.add_node("answer", generate)
builder_chat.add_node("dummy node", dummy_node)

# Creating Edges
builder_chat.add_conditional_edges(START, route_ai, {"skip": "answer", "continue": "dummy node"})
builder_chat.add_edge("dummy node", "retriever")
builder_chat.add_edge("dummy node", "search web")
builder_chat.add_edge("dummy node", "search wikipedia")
builder_chat.add_edge(["retriever", "search web", "search wikipedia"], "answer")
builder_chat.add_edge("answer", END)


graph_chatbot = builder_chat.compile()
