from langgraph.graph import MessagesState
from typing import List, Annotated
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import operator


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

class ResearchGraphState(MessagesState):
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