from states_ds import FinalGraphState, StackCheck
from prompts_llm import stack_check_prompt, llm
from chatbot import graph_chatbot
from interview_graph import graph_interview
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver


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