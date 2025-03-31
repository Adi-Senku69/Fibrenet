from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from typing import List, Annotated
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import MemorySaver
import qdrant_db_llm
from langchain_core.messages import get_buffer_string
from langgraph.graph import END, StateGraph, START
from langgraph.constants import Send
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.tools import TavilySearchResults
from langchain_community.document_loaders import WikipediaLoader
import os
import operator

llm = ChatOpenAI(model="gpt-4o", temperature=0.4, top_p=0.35)
# llm_chat = ChatGoogleGenerativeAI(model="gemini-2.0-flash-001", temperature=0.3, top_p=0.28)

analyst_instructions = """
You are tasked with creating a set of AI personas. Follow these instructions carefully:
1. First review the research topic:
 {topic}
2. Examine any editorial feedback that has been optionally provided to guide the creation of the analysts:
{human_analyst_feedback}
3. Determine the most interesting themes based upon the documents and / or feedback above.
4. Pick the top {max_analysts} most interesting themes.
5. Assign one analyst per theme.

Output format:
Each analyst must have a role, a name, a affiliation and a designation.
"""

create_analyst_prompt = ChatPromptTemplate.from_messages([
    ('system', analyst_instructions),
    ("human", "Generate the set of analysts."),
])

question_instructions = """You are an analyst tasked with interviewing an expert to learn about a specific topic.

Your goal is boil down to interesting and specific insights related to your topic.

1. Interesting: Insights that are innovative and out of the box and people would not think about.

2. Specific: Insights that avoid generalities and include specific examples from the expert.

This is your persona: {persona}

Begin by introducing yourself using a name that fits your persona, and then ask your question.

Continue to ask questions to drill down and refine your understanding of the topic.

When you are satisfied with your understanding, complete the interview with: "Thank you so much for your help!"

Remember to stay in character throughout your response, reflecting the persona and goals provided to you."""

generate_question_prompt = ChatPromptTemplate.from_messages([
    ("system", question_instructions),
    # ("placeholder", "{messages}")
])

search_instructions = """You will be given a conversation between an analyst and an expert.

Your goal is to generate a well-structured query for use in retrieval and / or web-search related to the conversation.

First, analyze the full conversation.

Pay particular attention to the final question posed by the analyst.

Convert this final question into a well-structured web search query"""

search_prompt = ChatPromptTemplate.from_messages([
    ("system", search_instructions),
    ("placeholder", "{messages}")
])

answer_instructions = """You are an expert being interviewed by an analyst.

Here is analyst area of focus: {goals}.

You goal is to answer a question posed by the interviewer.

To answer question, use this context:

{context}

When answering questions, follow these guidelines:

1. Use only the information provided in the context.

2. Do not introduce external information or make assumptions beyond what is explicitly stated in the context.

3. The context contain sources at the topic of each individual document.

4. Include these sources your answer next to any relevant statements. For example, for source # 1 use [1].

5. List your sources in order at the bottom of your answer. [1] Source 1, [2] Source 2, etc

6. If the source is: <Document source="assistant/docs/llama3_1.pdf" page="7"/>' then just list:

[1] assistant/docs/llama3_1.pdf, page 7

And skip the addition of the brackets as well as the Document source preamble in your citation."""

generate_answer_prompt = ChatPromptTemplate.from_messages([
    ("system", answer_instructions),
    ("placeholder", "{messages}")
])

section_writer_instructions = """You are an expert technical writer.

Your task is to create a short, easily digestible section of a report based on a set of source documents.

1. Analyze the content of the source documents:
- The name of each source document is at the start of the document, with the <Document tag.

2. Create a report structure using markdown formatting:
- Use ## for the section title
- Use ### for sub-section headers

3. Write the report following this structure:
a. Title (## header)
b. Summary (### header)
c. Sources (### header)

4. Make your title engaging based upon the focus area of the analyst:
The interview is {interview}

5. For the summary section:
- Set up summary with general background / context related to the focus area of the analyst
- Emphasize what is novel, interesting, or surprising about insights gathered from the interview
- Create a numbered list of source documents, as you use them
- Do not mention the names of interviewers or experts
- Aim for approximately 400 words maximum
- Use numbered sources in your report (e.g., [1], [2]) based on information from source documents

6. In the Sources section:
- Include all sources used in your report
- Provide full links to relevant websites or specific document paths
- Separate each source by a newline. Use two spaces at the end of each line to create a newline in Markdown.
- It will look like:

### Sources
[1] Link or Document name
[2] Link or Document name

7. Be sure to combine sources. For example this is not correct:

[3] https://ai.meta.com/blog/meta-llama-3-1/
[4] https://ai.meta.com/blog/meta-llama-3-1/

There should be no redundant sources. It should simply be:

[3] https://ai.meta.com/blog/meta-llama-3-1/

8. Final review:
- Ensure the report follows the required structure
- Include no preamble before the title of the report
- Check that all guidelines have been followed"""

write_prompt = ChatPromptTemplate.from_messages([
    ("system", section_writer_instructions),
    ("human", "Use this source to write your section: {context}")
])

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

retrieve_query_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant, who helps in the generation of a query from the prompt. Understand the prompt and generate a query which is same in semantics and will be used to retrieve the context from the vector store. This is the topic: {prompt}"),
    ("human", "Generate the query.")
])

search_all_prompt = ChatPromptTemplate.from_messages([
    ("system", """
Your goal is to generate a well-structured query for use in retrieval and / or web-search related to the conversation.

First, analyze the full conversation.

Pay particular attention to the prompt posed by the human.

Convert this prompt into a well-structured web search query"""),
    ("placeholder", "{messages}"),
    ("human", "{prompt}")
])

generate_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an assistant who helps in answering questions, based on the context. Understand the prompt, and answer the question with respect to the context provided. Check if the prompt provided semantically matches with the history or the context. If it does not match then return "I do not know the answer".
    Understand the context and then provide the answer. Give a detailed answer.
    This is the context: {context}
    """),
    ("placeholder", "{history}"),
    ("human", "{input}")
])

generate_answer_prompt_system_message = """You are an assistant who helps in answering questions, based on the context. Understand the prompt, and answer the question with respect to the context provided. If the prompt provided and the context are not semantically matching, then reply with an appropriate answer.If the prompt and context is semantically matching then provide answers based on the context.
    Understand the context and then provide the answer. Give a detailed answer.
    This is the context: {context}"""

stack_check_prompt = ChatPromptTemplate.from_messages([
    ("system", "Analyse the prompt. If the prompt is to write a report, then output 'report', else output 'chatbot'"),
    ("human", "{prompt}")
])

class Analyst(BaseModel):
    affiliation: str = Field(description="Primary affiliation of the analyst.")
    name: str = Field(description="Name of the analyst.")
    role: str = Field(description="Role of the analyst in the context of the topic")
    description: str = Field(description="Description of the analyst focus, concerns and motives.")

    @property
    def persona(self) -> str:
        return f"Name: {self.name}\nRole: {self.role}\nDescription: {self.description}"

class Perspectives(BaseModel):
    analysts: List[Analyst] = Field(description="Comprehensive list of analysts, with their roles and affiliations")

class GenerateAnalystState(TypedDict):
    topic: str # Research topic
    max_analysts: int # No. of analysts
    human_analyst_feedback: str # Human in the loop
    analysts: List[Analyst] # Analyst asking questions

class InterviewState(MessagesState):
    topic: Annotated[list, operator.add]
    max_turns: int
    context: Annotated[list, operator.add]
    analyst: Analyst
    interview: str # Interview transcript
    sections: list # Final key we duplicate in outer state for Send() API

class InterviewStateOutput(MessagesState):
    topic: Annotated[list, operator.add]
    sections: list

class SearchQuery(BaseModel):
    search_query: str = Field(description="Search query for retrieval")

class ResearchGraphState(TypedDict):
    topic: Annotated[list, operator.add] # Research topic
    max_analysts: int # Number of analysts
    human_analyst_feedback: str # Human feedback
    analysts: List[Analyst] # Analyst asking questions
    sections: Annotated[list, operator.add]
    introduction: str # Introduction for the final report
    content: str # Content for the final report
    conclusion: str # Conclusion for the final report
    final_report: str # Final report
    max_turns: int

class ChatbotInput(MessagesState):
    file_path: str
    context: Annotated[list, operator.add]
    topic: str
    output: str
    prompt: str

class ChatbotOutput(MessagesState):
    output: str

class RetrieveQuery(BaseModel):
    retrieve_query: str = Field(description="The query used to retrieve context from the vector store")

class FinalGraphState(MessagesState):
    topic: str
    file_path: str
    final_report: str
    max_analysts: int
    prompt: str
    output: str
    to_display: str
    max_turns: int

class StackCheck(BaseModel):
    stack: str = Field(description="The stack to route to")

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
    # state['context'] = [formatted_search_docs]
    return {
        'context': [formatted_search_docs],
    }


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

    return {
        'context': [formatted_search_docs]
    }

def retrieve_context(state: ChatbotInput):
    files = os.listdir("./docs")
    if files:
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
    state['messages'] = [("ai", result.content)]
    return state

def route_ai(state: ChatbotInput):
    prompt = state['prompt']
    route_prompt = ChatPromptTemplate.from_messages([
        ("system", "Understand the prompt. If the prompt is generic like 'hi' or something similar, then return 'skip', else return 'continue'"
         "If the prompt is asking questions then return 'continue'. Do not provide any explanations"),
        ('human', "{prompt}")
    ])
    runnable = route_prompt | llm
    output = runnable.invoke({'prompt': prompt}).content
    # print(output)
    if "skip" in output.lower():
        return "skip"
    else:
        return "continue"

def dummy_node(state: ChatbotInput):
    pass

builder_chat = StateGraph(ChatbotInput, output=ChatbotOutput)

# Creating Nodes
# builder_chat.add_node("retriever", retrieve_context)
builder_chat.add_node("search web", search_web_bot)
builder_chat.add_node("search wikipedia", search_wikipedia_bot)
builder_chat.add_node("answer", generate)
builder_chat.add_node("dummy node", dummy_node)

# Creating Edges
builder_chat.add_conditional_edges(START, route_ai, {"skip": "answer", "continue": "dummy node"})
# builder_chat.add_edge("dummy node", "retriever")
builder_chat.add_edge("dummy node", "search web")
builder_chat.add_edge("dummy node", "search wikipedia")
# builder_chat.add_edge(["retriever", "search web", "search wikipedia"], "answer")
builder_chat.add_edge(["search web", "search wikipedia"], "answer")
builder_chat.add_edge("answer", END)


graph_chatbot = builder_chat.compile()


def create_analysts(state: GenerateAnalystState):
    """Create analysts"""
    topic = state["topic"]
    max_analysts = state["max_analysts"]
    human_analyst_feedback = state.get("human_analyst_feedback")
    llm_structured = llm.with_structured_output(Perspectives)
    runnable_structured = create_analyst_prompt | llm_structured
    response = runnable_structured.invoke({'topic': topic, 'max_analysts': max_analysts, 'human_analyst_feedback': human_analyst_feedback})
    state['analysts'] = response.analysts
    return state

def initiate_all_interviews(state: ResearchGraphState):
    """ This is the "map" step where we run each interview sub-graph using Send API """

    # Check if human feedback
    human_analyst_feedback=state.get('human_analyst_feedback')
    # print("p----------------------------------------------------------------------------------------", human_analyst_feedback)
    if human_analyst_feedback:
        # Return to create_analysts
        return "create_analysts"

    # Otherwise kick off interviews in parallel via Send() API
    else:
        topic = state["topic"][-1]
        return [Send("conduct_interview", {"analyst": Analyst.model_validate(analyst),
                                           "messages": [HumanMessage(
                                               content=f"So you said you were writing an article on {topic}?"
                                           )
                                                       ], "topic": [topic]}) for analyst in state["analysts"]]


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
    topic = state["topic"][-1]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(topic=topic, context=formatted_str_sections)
    report = llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Write a report based upon these memos.")])
    return {"content": report.content}


def write_introduction(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"][-1]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)
    intro = llm.invoke([instructions]+[HumanMessage(content=f"Write the report introduction")])
    return {"introduction": intro.content}

def write_conclusion(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"][-1]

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
    qdrant_db_llm.update_retriever()
    retriever = qdrant_db_llm.get_retriever()
    last_human_message = state['topic'][-1]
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
    analyst = state["analyst"]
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


def display_node(state: FinalGraphState):
    if state.get('output', ""):
        state['to_display'] = state['output']
    else:
        state['to_display'] = state['final_report']

    return state

def stack_check(state: FinalGraphState):
    human_prompt = state['topic']
    runnable_stack_check = stack_check_prompt | llm.with_structured_output(StackCheck)
    result = runnable_stack_check.invoke({'prompt': human_prompt})
    stack = result.stack
    # print(stack)
    if 'report' in stack:
        return 'report_graph'
    else:
        return 'chatbot_graph'

final_graph_builder = StateGraph(FinalGraphState)

final_graph_builder.add_node("display", display_node)
final_graph_builder.add_node("chatbot_graph", graph_chatbot)
final_graph_builder.add_node("report_graph", graph_interview)

# Create edges
final_graph_builder.add_conditional_edges(START, stack_check, ['chatbot_graph', 'report_graph'])
final_graph_builder.add_edge('chatbot_graph', 'display')
final_graph_builder.add_edge('report_graph', 'display')
final_graph_builder.add_edge('display', END)

memory = MemorySaver()

final_graph = final_graph_builder.compile(checkpointer=memory)