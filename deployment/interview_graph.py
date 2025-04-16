import os
from langgraph.graph import END, StateGraph, START
from langgraph.constants import Send
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.tools import TavilySearchResults
from langchain_community.document_loaders import WikipediaLoader
from langchain_core.messages import get_buffer_string
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from states_ds import *
from prompts_llm import *


QDRANT_COLLECTION = "pdf-store"
QDRANT_URL = "http://qdrant:6333"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

tavily_search = TavilySearchResults(max_results=3)

def create_analysts(state: GenerateAnalystState):
    """Create analysts"""
    topic = state["topic"]
    max_analysts = state["max_analysts"]
    human_analyst_feedback = state.get("human_analyst_feedback")
    llm_structured = llm.with_structured_output(Perspectives)
    runnable_structured = create_analyst_prompt | llm_structured
    response = runnable_structured.invoke({'topic': topic, 'max_analysts': max_analysts, 'human_analyst_feedback': human_analyst_feedback})
    return {'analysts': response.analysts}

def initiate_all_interviews(state: ResearchGraphState):
    """ This is the "map" step where we run each interview sub-graph using Send API """

    # Check if human feedback
    human_analyst_feedback=state.get('human_analyst_feedback')
    if human_analyst_feedback:
        # Return to create_analysts
        return "create_analysts"

    # Otherwise kick off interviews in parallel via Send() API
    else:
        topic = state["topic"]
        return [Send("conduct_interview", {"analyst": Analyst.model_validate(analyst),
                                           "messages": [HumanMessage(
                                               content=f"So you said you were writing an article on {topic}?"
                                           )
                                                       ], "topic": topic}) for analyst in state["analysts"]]

report_writer_instructions = """You are a technical writer creating a report on this overall topic:

{topic}

You have a team of analysts. Each analyst has done two things:

1. They conducted an interview with an expert on a specific sub-topic.
2. They write up their finding into a memo.

Your task:

1. You will be given a collection of memos from your analysts.
2. Think carefully about the insights from each memo.
3. Consolidate these into a crisp overall summary that ties together the central ideas from all of the memos.
4. Summarize the central points in each memo into a cohesive single narrative.

To format your report:

1. Use markdown formatting.
2. Include no pre-amble for the report.
3. Use no sub-heading.
4. Start your report with a single title header: ## Insights
5. Do not mention any analyst names in your report.
6. Preserve any citations in the memos, which will be annotated in brackets, for example [1] or [2].
7. Create a final, consolidated list of sources and add to a Sources section with the `## Sources` header.
8. List your sources in order and do not repeat.

[1] Source 1
[2] Source 2

Here are the memos from your analysts to build your report from:

{context}"""

def human_feedback_node(state: GenerateAnalystState):
    """No-op node, that should be interrupted on"""
    pass

def should_continue(state: GenerateAnalystState):
    """Return to the next node to continue"""
    human_feedback = state.get("human_analyst_feedback", "")
    if human_feedback:
        return "create_analysts"

    return END

def write_report(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(topic=topic, context=formatted_str_sections)
    report = llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Write a report based upon these memos.")])
    return {"content": report.content}

intro_conclusion_instructions = """You are a technical writer finishing a report on {topic}

You will be given all of the sections of the report.

You job is to write a crisp and compelling introduction or conclusion section.

The user will instruct you whether to write the introduction or conclusion.

Include no pre-amble for either section.

Target around 100 words, crisply previewing (for introduction) or recapping (for conclusion) all of the sections of the report.

Use markdown formatting.

For your introduction, create a compelling title and use the # header for the title.

For your introduction, use ## Introduction as the section header.

For your conclusion, use ## Conclusion as the section header.

Here are the sections to reflect on for writing: {formatted_str_sections}"""

def write_introduction(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)
    intro = llm.invoke([instructions]+[HumanMessage(content=f"Write the report introduction")])
    return {"introduction": intro.content}

def write_conclusion(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)
    conclusion = llm.invoke([instructions]+[HumanMessage(content=f"Write the report conclusion")])
    return {"conclusion": conclusion.content}

def finalize_report(state: ResearchGraphState):
    """ The is the "reduce" step where we gather all the sections, combine them, and reflect on them to write the intro/conclusion """
    # Save full final report
    content = state["content"]
    if content.startswith("## Insights"):
        content = content.strip("## Insights")
    if "## Sources" in content:
        try:
            content, sources = content.split("\n## Sources\n")
        except:
            sources = None
    else:
        sources = None

    final_report = state["introduction"] + "\n\n---\n\n" + content + "\n\n---\n\n" + state["conclusion"]
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources
    return {"final_report": final_report}

def generate_questions(state: InterviewState):
    """ Node to generate questions """
    analyst = state["analyst"]
    messages = state["messages"]
    # if isinstance(messages, dict):
    #     print("dict")
    question = llm.invoke([SystemMessage(content=question_instructions.format(persona=analyst.persona))] + messages)

    return {'messages': [question]}


def search_web(state: InterviewState):
    """Retrieve docs from web search"""

    structured_llm = llm.with_structured_output(SearchQuery)
    runnable_structured = search_prompt | structured_llm
    search_query = runnable_structured.invoke({'messages': state['messages']})

    search_docs = tavily_search.invoke(search_query.search_query)

    formatted_search_docs = "\n\n--\n\n".join([
        f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
        for doc in search_docs
    ])
    return {'context': [formatted_search_docs]}

def search_wikipedia(state: InterviewState):
    """Node to retrieve docs from wikipedia"""
    structured_llm = llm.with_structured_output(SearchQuery)
    runnable_structured = search_prompt | structured_llm
    search_query = runnable_structured.invoke({'messages': state['messages']})

    search_docs = WikipediaLoader(search_query.search_query, load_max_docs=2).load()
    formatted_search_docs = "\n\n--\n\n".join([
        f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content}\n</Document>'
        for doc in search_docs
    ])

    return {'context': [formatted_search_docs]}

def search_documents(state: InterviewState):
    context = []
    docs_check = os.listdir("./docs")
    if docs_check:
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

        context = [context]
    return {"context": context}

def generate_answer(state: InterviewState):
    """Node to answer the questions from the analyst"""
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    # runnable = generate_question_prompt | llm
    # answer = runnable.inovke({'goals': analyst.persona, 'context': context, 'messages': messages})
    answer = llm.invoke([SystemMessage(content=answer_instructions.format(goals=analyst.persona, context=context))] + messages)

    answer.name = "expert"

    return {"messages": [answer]}

def save_interview(state: InterviewState):
    """Save interviews"""

    messages = state['messages']

    interview = get_buffer_string(messages)

    return {'interview': interview}

def route_messages(state: InterviewState, name:str = 'expert'):
    """To route messages between question and answer"""
    # This router is used after each question-answer pair
    # This checks if the number of responses exceed the number of turns
    messages = state['messages']
    max_num_turns = state.get("max_turns", 2)

    max_responses = len(
        [m for m in messages if isinstance(m, AIMessage) and m.name == name]
    )

    if max_responses >= max_num_turns:
        return 'save_interview'


    # Get the last question answer pair to check if this signals the end of discussion
    last_question = messages[-2]

    if "Thank you so much for your help" in last_question.content:
        return "save_interview"

    return "ask_question"

def write_section(state: InterviewState):
    """Node to write sections"""

    interview = state["interview"]
    context = state["context"]
    # analyst = state["analyst"]
    runnable = write_prompt | llm
    section = runnable.invoke({'interview': interview, 'context': context }) # 'context': analyst.description

    return {'sections': [section.content]}

interview_builder = StateGraph(InterviewState, output=InterviewStateOutput)

# Creating Nodes
interview_builder.add_node("ask_question", generate_questions)
interview_builder.add_node("save_interview", save_interview)
interview_builder.add_node("search_web", search_web)
interview_builder.add_node("search_wikipedia", search_wikipedia)
interview_builder.add_node("search_documents", search_documents)
interview_builder.add_node("answer_question", generate_answer)
interview_builder.add_node("write_section", write_section)

# Creating edges
interview_builder.add_edge(START, "ask_question")
interview_builder.add_edge("ask_question", "search_wikipedia")
interview_builder.add_edge("ask_question", "search_web")
interview_builder.add_edge("ask_question", "search_documents")
interview_builder.add_edge("search_wikipedia", "answer_question")
interview_builder.add_edge("search_web", "answer_question")
interview_builder.add_edge("search_documents", "answer_question")
interview_builder.add_conditional_edges("answer_question", route_messages, ['save_interview', 'ask_question'])
interview_builder.add_edge("save_interview", "write_section")
interview_builder.add_edge("write_section", END)


builder = StateGraph(ResearchGraphState)
builder.add_node("create_analysts", create_analysts)
builder.add_node("human_feedback", human_feedback_node)
builder.add_node("conduct_interview", interview_builder.compile())
builder.add_node("write_report",write_report)
builder.add_node("write_introduction",write_introduction)
builder.add_node("write_conclusion",write_conclusion)
builder.add_node("finalize_report",finalize_report)

# Logic
builder.add_edge(START, "create_analysts")
builder.add_edge("create_analysts", "human_feedback")
builder.add_conditional_edges("human_feedback", initiate_all_interviews, ["create_analysts", "conduct_interview"])
builder.add_edge("conduct_interview", "write_report")
builder.add_edge("conduct_interview", "write_introduction")
builder.add_edge("conduct_interview", "write_conclusion")
builder.add_edge(["write_conclusion", "write_report", "write_introduction"], "finalize_report")
builder.add_edge("finalize_report", END)

graph_interview = builder.compile(interrupt_before=['human_feedback'])