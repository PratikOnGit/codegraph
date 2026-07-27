import ast
import os
from pathlib import Path

def parse_file_ast(file_path: str) -> list[dict]:
    """Parses a Python file and extracts AST nodes for classes and functions."""
    with open(file_path, "r", encoding="utf-8") as f:
        code = f.read()

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines()
    chunks = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start_line = node.lineno - 1
            end_line = node.end_lineno
            snippet = "\n".join(lines[start_line:end_line])

            chunks.append({
                "id": f"{file_path}:{node.name}:{node.lineno}",
                "name": node.name,
                "type": type(node).__name__,
                "code": snippet,
                "file_path": file_path,
                "start_line": node.lineno,
                "end_line": node.end_lineno
            })

    return chunks

def scan_directory(dir_path: str) -> list[dict]:
    """Recursively scans a directory for Python files and parses AST chunks."""
    all_chunks = []
    ignore_dirs = {".git", "venv", "__pycache__", ".venv", "node_modules"}

    for root, dirs, files in os.walk(dir_path):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for file in files:
            if file.endswith(".py"):
                full_path = os.path.join(root, file)
                chunks = parse_file_ast(full_path)
                all_chunks.extend(chunks)

    return all_chunks

if __name__ == "__main__":
    # Quick self-test
    chunks = scan_directory(".")
    print(f"✅ Extracted {len(chunks)} AST code chunks from current directory.")