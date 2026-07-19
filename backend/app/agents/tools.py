"""
CrewAI Tool wrapper around the LlamaIndex/PGVector retrieval workflow, so the
Retriever agent can call it as a normal tool-use action.
"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from app.rag.retriever import retrieve


class SearchKnowledgeBaseInput(BaseModel):
    query: str = Field(..., description="The search query to run against the document knowledge base")


class SearchKnowledgeBaseTool(BaseTool):
    name: str = "search_knowledge_base"
    description: str = (
        "Search the ingested document knowledge base for chunks relevant to a "
        "query. Returns the top relevant chunks with filename/page citations."
    )
    args_schema: type[BaseModel] = SearchKnowledgeBaseInput

    def _run(self, query: str) -> str:
        chunks = retrieve(query)
        if not chunks:
            return "No relevant chunks found."
        formatted = []
        for c in chunks:
            cite = f"[{c.filename}" + (f", p.{c.page_label}" if c.page_label else "") + f", chunk={c.node_id}]"
            formatted.append(f"{cite}\n{c.text}")
        return "\n\n---\n\n".join(formatted)
