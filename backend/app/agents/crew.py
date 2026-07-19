"""
The Agentic RAG crew.

Three agents collaborate per user turn:
  1. Retriever  - turns the user question into an effective search query,
                  calls the knowledge-base search tool, filters noise.
  2. Synthesizer - drafts an answer strictly grounded in retrieved chunks.
  3. Verifier    - fact-checks the draft against the chunks, strips
                  unsupported claims, and attaches final citations.

All agent backstories/task prompts are pulled from Phoenix's Prompt Hub via
app.prompts.registry, so they can be edited without redeploying code.
"""
from crewai import Agent, Crew, Process, Task
from llama_index.llms.ollama import Ollama as LIOllama

from app.agents.tools import SearchKnowledgeBaseTool
from app.core.config import settings
from app.prompts.registry import get_prompt
from app.rag.memory import format_history_for_prompt


def _build_llm():
    # CrewAI (built on LangChain-style LLM interface) talks to Ollama directly.
    from crewai import LLM

    return LLM(
        model=f"ollama/{settings.OLLAMA_LLM_MODEL}",
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.1,
    )


def build_crew(question: str, history: list[dict]) -> Crew:
    llm = _build_llm()
    search_tool = SearchKnowledgeBaseTool()

    retriever_agent = Agent(
        role="Knowledge Base Retriever",
        goal="Find the most relevant document chunks to answer the user's question",
        backstory=get_prompt("retriever_agent_backstory"),
        tools=[search_tool],
        llm=llm,
        verbose=True,
    )

    synthesizer_agent = Agent(
        role="Answer Synthesizer",
        goal="Draft a grounded, well-organized answer from retrieved context",
        backstory=get_prompt("synthesizer_agent_backstory"),
        llm=llm,
        verbose=True,
    )

    verifier_agent = Agent(
        role="Fact Verifier",
        goal="Ensure every claim in the answer is supported by cited source chunks",
        backstory=get_prompt("verifier_agent_backstory"),
        llm=llm,
        verbose=True,
    )

    retrieve_task = Task(
        description=(
            f"User question: {question}\n\n"
            "Formulate the best search query, call search_knowledge_base, "
            "and return only the chunks genuinely relevant to answering the question, "
            "each tagged with its citation."
        ),
        expected_output="A list of relevant chunks with citations, or a note that nothing relevant was found.",
        agent=retriever_agent,
    )

    synthesize_task = Task(
        description=get_prompt("synthesizer_task_template").format(
            history=format_history_for_prompt(history),
            question=question,
            context="{{retrieve_task.output}}",
        ),
        expected_output="A clear draft answer citing [filename, page] for each claim.",
        agent=synthesizer_agent,
        context=[retrieve_task],
    )

    verify_task = Task(
        description=(
            "Review the draft answer against the retrieved chunks. Remove or "
            "flag any claim not directly supported. Return the final answer "
            "with a 'Sources' section listing filename + page for each citation used."
        ),
        expected_output="The final, verified, cited answer.",
        agent=verifier_agent,
        context=[retrieve_task, synthesize_task],
    )

    return Crew(
        agents=[retriever_agent, synthesizer_agent, verifier_agent],
        tasks=[retrieve_task, synthesize_task, verify_task],
        process=Process.sequential,
        verbose=True,
    )


def run_agentic_rag(question: str, history: list[dict]) -> str:
    crew = build_crew(question, history)
    result = crew.kickoff()
    return str(result)
