import os
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from parser_engine import scan_directory
from vector_store import index_code_chunks, query_relevant_code

load_dotenv()

app = typer.Typer(help="CodeGraph-RAG: AST-Aware Codebase QA CLI")
console = Console()

# Initialize free Groq LLM
llm = ChatGroq(
    temperature=0.2,
    model_name="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

@app.command()
def index(path: str = typer.Argument(".", help="Path to codebase directory")):
    """Scan a directory, parse AST nodes, and index into ChromaDB."""
    console.print(f"[bold yellow]🔍 Scanning codebase at:[/] {path}")
    chunks = scan_directory(path)
    
    if not chunks:
        console.print("[bold red]❌ No valid Python AST chunks found.[/]")
        return
    
    console.print(f"[bold blue]📦 Found {len(chunks)} AST code nodes. Indexing into ChromaDB...[/]")
    count = index_code_chunks(chunks)
    console.print(f"[bold green]✅ Successfully indexed {count} code chunks![/]")

@app.command()
def ask(query: str = typer.Argument(..., help="Your question about the codebase")):
    """Query the indexed codebase using AST semantic search + Groq Llama 3.3."""
    console.print("[bold yellow]🔎 Searching vector DB for relevant code...[/]")
    results = query_relevant_code(query, top_k=3)
    
    if not results:
        console.print("[bold red]❌ No relevant code found. Did you run `python main.py index .` first?[/]")
        return

    # Build context from retrieved AST snippets
    context_blocks = []
    for item in results:
        meta = item['metadata']
        snippet = (
            f"File: {meta['file_path']} (Lines {meta['start_line']}-{meta['end_line']}) "
            f"| Type: {meta['type']} | Node: {meta['name']}\n"
            f"```python\n{item['code']}\n```"
        )
        context_blocks.append(snippet)
    
    context_str = "\n\n".join(context_blocks)

    prompt_template = """You are an expert AI software developer analyzing a codebase.
Use the following retrieved AST code snippets to answer the user's question precisely.

### Context Code Snippets:
{context}

### Question:
{question}

Answer concisely with explanations referencing specific files, class/function names, and line numbers where appropriate.
"""
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm

    console.print("[bold cyan]🤖 Synthesizing answer with Groq (Llama 3.3 70B)...[/]\n")
    
    response = chain.invoke({
        "context": context_str,
        "question": query
    })

    console.print(Panel(Markdown(response.content), title="[bold green]CodeGraph Analysis[/]", border_style="green"))

if __name__ == "__main__":
    app()